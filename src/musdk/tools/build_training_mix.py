"""Build a deterministic deduplicated training mix from decision-example JSONL files.

Writes generic decision-example rows (same schema as the input) and prints a JSON report with
counts by category, kind and request. Default category weights are equal across the four labelled
categories, so every category gets the same number of requests (downsampling larger categories).
Near-duplicate request text is removed with difflib after normalizing case, whitespace and
punctuation. It never reads heldout files.

Chain a Laya export with the existing exporter:

    python -m musdk.tools.build_training_mix data/train/decision_examples_v3.jsonl \
        --out data/train/mix_balanced_v3.jsonl --seed 0
    python -m musdk.tools.build_training_mix data/train/decision_examples_v3.jsonl \
        --out data/train/mix_hard_v3.jsonl --seed 0 \
        --oversample-impossible 2 --oversample-hard 2
    python -m musdk.tools.export_laya_training --input data/train/mix_balanced_v3.jsonl \
        --out-dir data/train/laya_stage1 --val-fraction 0.1
    python -m musdk.tools.export_laya_training --input data/train/mix_hard_v3.jsonl \
        --out-dir data/train/laya_stage2 --val-fraction 0.1
"""

from __future__ import annotations

import argparse
import difflib
import hashlib
import json
import re
import sys
import unicodedata
from collections import Counter
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path

from musdk.eval.folds import ensure_not_heldout
from musdk.eval.training_data import load_examples, write_examples

CATEGORIES = ("complete_single", "multi_step", "missing_value", "impossible")
KINDS = ("choice", "noul")
_PRONOUN = re.compile(
    r"\b(it|its|it's|they|them|their|theirs|that|this|these|those)\b", re.IGNORECASE
)
_PUNCTUATION = re.compile(r"[^\w\s]+")
_NUMBER = re.compile(r"\d+")
DROP_WARNING_FRACTION = 0.5


@dataclass(frozen=True)
class MixConfig:
    category_weights: Mapping[str, float] = field(
        default_factory=lambda: {category: 1.0 for category in CATEGORIES}
    )
    category_caps: Mapping[str, int] = field(default_factory=dict)
    max_per_request: int = 16
    near_dup_threshold: float = 0.9
    seed: int = 0
    oversample_impossible: float = 1.0
    oversample_hard: float = 1.0


@dataclass
class RequestGroup:
    request_id: str
    category: str
    request_text: str
    examples: list[dict[str, object]]
    first_index: int
    seen_row_keys: set[str] = field(default_factory=set)


@dataclass(frozen=True)
class MixResult:
    rows: list[dict[str, object]]
    report: dict[str, object]
    warnings: list[str] = field(default_factory=list)


def canonical_request_text(text: str) -> str:
    return " ".join(unicodedata.normalize("NFKC", text).casefold().split())


def normalized_request_text(text: str) -> str:
    return " ".join(_PUNCTUATION.sub(" ", canonical_request_text(text)).split())


def is_hard_request(group: RequestGroup) -> bool:
    return group.category == "multi_step" or bool(_PRONOUN.search(group.request_text))


def _stable_rank(seed: int, *parts: str) -> str:
    payload = ":".join([str(seed), *parts])
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _unit_interval(seed: int, *parts: str) -> float:
    return int(_stable_rank(seed, *parts)[:16], 16) / float(1 << 64)


def _repeat_count(factor: float, seed: int, key: str) -> int:
    if factor <= 1.0:
        return 1
    whole = int(factor)
    fraction = factor - whole
    extra = 1 if fraction > 0 and _unit_interval(seed, "repeat", key) < fraction else 0
    return whole + extra


def _validate_example(example: object, where: str) -> dict[str, object]:
    if not isinstance(example, dict):
        raise TypeError(f"{where}: example must be an object")
    request_id = example.get("request_id")
    if not isinstance(request_id, str) or not request_id:
        raise ValueError(f"{where}: request_id must be a non-empty string")
    if example.get("category") not in CATEGORIES:
        raise ValueError(f"{where}: unknown category {example.get('category')!r}")
    state = example.get("state")
    if not isinstance(state, dict):
        raise TypeError(f"{where}: state must be an object")
    request = state.get("request")
    if not isinstance(request, str) or not request.strip():
        raise ValueError(f"{where}: state.request must be a non-empty string")
    if example.get("kind") not in KINDS:
        raise ValueError(f"{where}: unknown kind {example.get('kind')!r}")
    return example


def _row_key(example: Mapping[str, object]) -> str:
    return json.dumps(
        [example["state"], example["question"], example["options"], example["kind"], example["label"]],
        sort_keys=True,
        ensure_ascii=False,
        separators=(",", ":"),
    )


def _deduplicate_requests(
    examples: Iterable[object], near_dup_threshold: float
) -> tuple[list[RequestGroup], Counter[str]]:
    groups_by_canonical: dict[str, RequestGroup] = {}
    duplicate_request_keys: set[tuple[str, str]] = set()
    counts: Counter[str] = Counter()
    for index, raw in enumerate(examples):
        example = _validate_example(raw, f"example {index}")
        request_id = str(example["request_id"])
        state = example["state"]
        assert isinstance(state, dict)
        request_text = str(state["request"])
        canonical = canonical_request_text(request_text)
        group = groups_by_canonical.get(canonical)
        if group is None:
            group = RequestGroup(
                request_id=request_id,
                category=str(example["category"]),
                request_text=request_text,
                examples=[],
                first_index=index,
            )
            groups_by_canonical[canonical] = group
        elif request_id != group.request_id:
            key = (canonical, request_id)
            if key not in duplicate_request_keys:
                duplicate_request_keys.add(key)
                counts["duplicate_requests"] += 1
            continue
        row_key = _row_key(example)
        if row_key in group.seen_row_keys:
            counts["duplicate_rows"] += 1
            continue
        group.seen_row_keys.add(row_key)
        group.examples.append(example)

    kept: list[RequestGroup] = []
    normalized_kept: list[str] = []
    for group in groups_by_canonical.values():
        normalized = normalized_request_text(group.request_text)
        if _is_near_duplicate(normalized, normalized_kept, near_dup_threshold):
            counts["near_duplicate_requests"] += 1
            continue
        kept.append(group)
        normalized_kept.append(normalized)
    return kept, counts


def _is_near_duplicate(text: str, kept: Sequence[str], threshold: float) -> bool:
    for other in kept:
        if text == other:
            return True
        if _NUMBER.findall(text) != _NUMBER.findall(other):
            continue
        longest = max(len(text), len(other))
        if longest == 0 or min(len(text), len(other)) / longest < threshold:
            continue
        matcher = difflib.SequenceMatcher(None, text, other)
        if matcher.quick_ratio() >= threshold and matcher.ratio() >= threshold:
            return True
    return False


def _category_targets(
    available_by_category: Mapping[str, int],
    weights: Mapping[str, float],
    caps: Mapping[str, int],
) -> dict[str, int]:
    active = [
        category for category in CATEGORIES
        if weights.get(category, 0.0) > 0 and available_by_category.get(category, 0) > 0
    ]
    if not active:
        return {}
    base = max(
        1,
        int(min(available_by_category[category] / weights[category] for category in active)),
    )
    targets: dict[str, int] = {}
    for category in active:
        target = min(available_by_category[category], max(1, int(base * weights[category])))
        if category in caps:
            target = min(target, caps[category])
        targets[category] = target
    return targets


def _cap_request_rows(
    rows: Sequence[dict[str, object]], max_per_request: int, seed: int, request_id: str
) -> list[dict[str, object]]:
    if len(rows) <= max_per_request:
        return list(rows)
    ranked = sorted(
        range(len(rows)), key=lambda index: _stable_rank(seed, "row", request_id, str(index))
    )
    return [rows[index] for index in sorted(ranked[:max_per_request])]


def _request_repeats(group: RequestGroup, config: MixConfig) -> int:
    factor = 1.0
    if group.category == "impossible":
        factor *= config.oversample_impossible
    if is_hard_request(group):
        factor *= config.oversample_hard
    return _repeat_count(factor, config.seed, f"{group.request_id}\0{group.request_text}")


def _mix_warnings(
    available: Mapping[str, int], selected: Sequence[RequestGroup], config: MixConfig
) -> list[str]:
    kept = Counter(group.category for group in selected)
    warnings: list[str] = []
    for category in CATEGORIES:
        if config.category_weights.get(category, 0.0) <= 0:
            continue
        if available.get(category, 0) == 0:
            warnings.append(f"category {category} has no requests in the input")
            continue
        dropped = available[category] - kept.get(category, 0)
        if dropped / available[category] > DROP_WARNING_FRACTION:
            warnings.append(
                f"category {category}: dropped {dropped} of {available[category]} requests"
            )
    return warnings


def build_mix(examples: Iterable[object], config: MixConfig) -> MixResult:
    raw_examples = list(examples)
    if not raw_examples:
        raise ValueError("input has no examples")
    request_ids = {
        example.get("request_id")
        for example in raw_examples
        if isinstance(example, dict) and isinstance(example.get("request_id"), str)
    }
    groups, dedupe_counts = _deduplicate_requests(raw_examples, config.near_dup_threshold)
    available = Counter(group.category for group in groups)
    targets = _category_targets(available, config.category_weights, config.category_caps)

    selected: list[RequestGroup] = []
    for category in CATEGORIES:
        target = targets.get(category, 0)
        if target <= 0:
            continue
        in_category = [group for group in groups if group.category == category]
        ranked = sorted(
            in_category,
            key=lambda group: _stable_rank(
                config.seed, "request", category, group.request_id, group.request_text
            ),
        )
        selected.extend(ranked[:target])
    selected.sort(key=lambda group: group.first_index)
    if not selected:
        raise ValueError("mix selected no examples; check category weights and caps")

    output_rows: list[dict[str, object]] = []
    counts_by_request: Counter[str] = Counter()
    for group in selected:
        rows = _cap_request_rows(
            group.examples, config.max_per_request, config.seed, group.request_id
        )
        repeats = _request_repeats(group, config)
        for _ in range(repeats):
            output_rows.extend(rows)
            counts_by_request[group.request_id] += len(rows)

    report: dict[str, object] = {
        "input_rows": len(raw_examples),
        "input_requests": len(request_ids),
        "deduplicated_requests": len(groups),
        "duplicates_removed": {
            "requests": dedupe_counts["duplicate_requests"],
            "near_duplicate_requests": dedupe_counts["near_duplicate_requests"],
            "rows": dedupe_counts["duplicate_rows"],
        },
        "selected_requests": len(selected),
        "selected_requests_by_category": dict(
            sorted(Counter(group.category for group in selected).items())
        ),
        "output_rows": len(output_rows),
        "counts_by_category": dict(sorted(Counter(str(row["category"]) for row in output_rows).items())),
        "counts_by_kind": dict(sorted(Counter(str(row["kind"]) for row in output_rows).items())),
        "counts_by_request": dict(sorted(counts_by_request.items())),
        "oversampling": {
            "impossible": config.oversample_impossible,
            "hard": config.oversample_hard,
        },
    }
    return MixResult(output_rows, report, _mix_warnings(available, selected, config))


def _parse_assignments(
    raw_values: Sequence[str], flag: str, value_type: type[float | int], parser: argparse.ArgumentParser
) -> dict[str, object]:
    parsed: dict[str, object] = {}
    for raw in raw_values:
        name, separator, value = raw.partition("=")
        if not separator:
            parser.error(f"{flag} expects CATEGORY=VALUE, got {raw!r}")
        if name not in CATEGORIES:
            parser.error(f"{flag}: unknown category {name!r}")
        try:
            parsed[name] = value_type(value)
        except ValueError:
            parser.error(f"{flag}: invalid value {value!r} for {name}")
    return parsed


def _reject_heldout_paths(paths: Sequence[Path], parser: argparse.ArgumentParser) -> None:
    for path in paths:
        try:
            ensure_not_heldout(path)
        except ValueError as error:
            parser.error(str(error))


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build a deterministic deduplicated training mix.")
    parser.add_argument("inputs", nargs="+", type=Path, help="decision-example JSONL files")
    parser.add_argument("--out", type=Path, required=True, help="output generic JSONL path")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--near-dup-threshold", type=float, default=0.9)
    parser.add_argument("--max-per-request", type=int, default=16)
    parser.add_argument("--category-weight", action="append", default=[], metavar="CATEGORY=WEIGHT")
    parser.add_argument("--category-cap", action="append", default=[], metavar="CATEGORY=COUNT")
    parser.add_argument("--oversample-impossible", type=float, default=1.0)
    parser.add_argument("--oversample-hard", type=float, default=1.0)
    args = parser.parse_args(argv)

    _reject_heldout_paths([*args.inputs, args.out], parser)
    if not 0.0 < args.near_dup_threshold <= 1.0:
        parser.error("--near-dup-threshold must be in (0, 1]")
    if args.max_per_request < 1:
        parser.error("--max-per-request must be at least 1")
    if args.oversample_impossible < 1.0 or args.oversample_hard < 1.0:
        parser.error("--oversample factors must be at least 1")
    weights = {category: 1.0 for category in CATEGORIES}
    weights.update(_parse_assignments(args.category_weight, "--category-weight", float, parser))
    if any(weight < 0 for weight in weights.values()):
        parser.error("--category-weight must be non-negative")
    caps = _parse_assignments(args.category_cap, "--category-cap", int, parser)
    if any(cap < 0 for cap in caps.values()):
        parser.error("--category-cap must be non-negative")
    args.category_weights = weights
    args.category_caps = caps
    return args


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    config = MixConfig(
        category_weights=args.category_weights,
        category_caps=args.category_caps,
        max_per_request=args.max_per_request,
        near_dup_threshold=args.near_dup_threshold,
        seed=args.seed,
        oversample_impossible=args.oversample_impossible,
        oversample_hard=args.oversample_hard,
    )
    try:
        examples: list[dict[str, object]] = []
        for path in args.inputs:
            examples.extend(load_examples(path))
        result = build_mix(examples, config)
        write_examples(args.out, result.rows)
    except (OSError, json.JSONDecodeError, ValueError, TypeError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 1
    for warning in result.warnings:
        print(f"warning: {warning}", file=sys.stderr)
    print(json.dumps(result.report, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
