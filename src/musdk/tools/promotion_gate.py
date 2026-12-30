"""Compare champion and candidate eval reports against the promotion gates.

A report either contains a records list (with id, task_success, wrong_actions and outcome) or a
splits object mapping split names to such reports. --split names a top-level records report when it
has no split field. Strict mode requires an accuracy win; compression mode allows a configured
accuracy drop when a disk, latency or memory metric improves (musdk eval writes latency stats;
add disk or memory metrics to both reports when gating on size or RAM). A dev split is reported
but never blocks the gate when a validation or stress split is present. Exits non-zero and prints
FAIL reasons when any gate fails.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path

from musdk.eval.folds import ensure_not_heldout

CALIBRATION_METRICS = ("ece", "brier")
LATENCY_METRICS = ("question_latency_ms", "request_latency_ms", "latency_ms", "mean_latency_ms",
                   "latency_mean_ms", "latency_median_ms", "mean_latency_s", "latency_s", "latency")
LATENCY_SUMMARY_KEYS = ("mean_ms", "p95_ms")
DISK_METRICS = ("disk_mb", "disk_size_mb", "disk_bytes", "disk", "rss_mb")
MEMORY_METRICS = ("peak_rss_mb", "memory_mb", "peak_memory_mb", "ram_mb")
CALIBRATION_TOLERANCE = 0.01
LATENCY_BUDGET_FACTOR = 1.2
ACCURACY_DROP_LIMIT = 1
COMPRESSION_ACCURACY_DROP_LIMIT = 2
WIN_MARGIN = 0.02
GATE_MODES = ("strict", "compression")
_SINGLE_SPLIT_DEFAULT = "validation"


@dataclass(frozen=True)
class GateResult:
    passed: bool
    failures: tuple[str, ...]
    details: tuple[str, ...]


def load_report(path: Path | str) -> dict[str, object]:
    source = ensure_not_heldout(path)
    with source.open(encoding="utf-8") as file:
        report = json.load(file)
    if not isinstance(report, Mapping):
        raise ValueError(f"{source}: report must be a JSON object")  # noqa: TRY004
    return dict(report)


def _extract_splits(report: Mapping[str, object], default_split: str) -> dict[str, Mapping[str, object]]:
    raw_splits = report.get("splits")
    if raw_splits is not None:
        if not isinstance(raw_splits, Mapping) or not raw_splits:
            raise ValueError("splits must be a non-empty object")
        splits: dict[str, Mapping[str, object]] = {}
        for name, split in raw_splits.items():
            if not isinstance(name, str) or not name:
                raise ValueError("split names must be non-empty strings")
            if not isinstance(split, Mapping):
                raise ValueError(f"split {name!r} must be an object")  # noqa: TRY004
            splits[name] = split
        return splits
    if "records" not in report:
        raise ValueError("report needs a records list or a splits object")
    name = report.get("split", default_split)
    if not isinstance(name, str) or not name:
        raise ValueError("split must be a non-empty string")
    return {name: report}


def _split_kind(name: str) -> str:
    key = name.casefold().replace("-", "_").replace(" ", "_")
    if key in ("validation", "wide_validation", "wide_dev_validation", "wide_dev_val"):
        return "validation"
    if key == "stress":
        return "stress"
    if key in ("old_dev", "legacy_dev", "dev"):
        return "old_dev"
    return key


def _validated_records(split_report: Mapping[str, object], split_name: str) -> dict[str, dict[str, object]]:
    raw_records = split_report.get("records")
    if not isinstance(raw_records, list):
        raise ValueError(f"split {split_name!r}: missing records list")  # noqa: TRY004
    records: dict[str, dict[str, object]] = {}
    for index, raw in enumerate(raw_records):
        if not isinstance(raw, Mapping):
            raise ValueError(f"split {split_name!r}: record {index} must be an object")  # noqa: TRY004
        missing = [field for field in ("id", "task_success", "wrong_actions", "outcome")
                   if field not in raw]
        if missing:
            raise ValueError(
                f"split {split_name!r}: record {index} missing field(s) {', '.join(missing)}"
            )
        request_id = raw["id"]
        if not isinstance(request_id, str) or not request_id:
            raise ValueError(f"split {split_name!r}: record {index} id must be a non-empty string")
        if request_id in records:
            raise ValueError(f"split {split_name!r}: duplicate record id {request_id!r}")
        task_success = raw["task_success"]
        wrong_actions = raw["wrong_actions"]
        outcome = raw["outcome"]
        if not isinstance(task_success, bool):
            raise ValueError(  # noqa: TRY004
                f"split {split_name!r} record {request_id}: task_success must be a boolean")
        if not isinstance(wrong_actions, int) or isinstance(wrong_actions, bool) or wrong_actions < 0:
            raise ValueError(f"split {split_name!r} record {request_id}: wrong_actions must be >= 0")
        if not isinstance(outcome, str):
            raise ValueError(  # noqa: TRY004
                f"split {split_name!r} record {request_id}: outcome must be a string")
        category = raw.get("category")
        if category is not None and not isinstance(category, str):
            raise ValueError(
                f"split {split_name!r} record {request_id}: category must be a string")
        records[request_id] = {
            "id": request_id,
            "task_success": task_success,
            "wrong_actions": wrong_actions,
            "outcome": outcome,
            "category": category,
        }
    return records


def _metric(split_report: Mapping[str, object], top_report: Mapping[str, object],
            key: str) -> object | None:
    if key in split_report:
        return split_report[key]
    return top_report.get(key)


def _number(value: object, where: str) -> float:
    if not isinstance(value, (int, float)) or isinstance(value, bool) or not math.isfinite(value):
        raise ValueError(f"{where} must be a finite number")
    return float(value)


def _compare_metric(split_name: str, key: str, champion_value: object | None,
                    candidate_value: object | None, *, tolerance: float,
                    budget_factor: float | None, require_not_increase: bool,
                    failures: list[str], details: list[str],
                    improvements: list[str] | None = None) -> None:
    if champion_value is None and candidate_value is None:
        return
    if champion_value is None or candidate_value is None:
        side = "candidate" if candidate_value is None else "champion"
        failures.append(f"split {split_name!r}: {side} is missing metric {key!r}")
        return
    try:
        champion_number = _number(champion_value, f"champion {key}")
        candidate_number = _number(candidate_value, f"candidate {key}")
    except ValueError as error:
        failures.append(f"split {split_name!r}: {error}")
        return
    if champion_number < 0 or candidate_number < 0:
        failures.append(f"split {split_name!r}: metric {key!r} must be non-negative")
        return
    if improvements is not None and candidate_number < champion_number - 1e-12:
        improvements.append(
            f"split {split_name!r}: {key} {candidate_number:g} below champion {champion_number:g}"
        )
    if budget_factor is not None:
        limit = champion_number * budget_factor
        if candidate_number > limit + 1e-12:
            failures.append(
                f"split {split_name!r}: {key} {candidate_number:g} exceeds champion "
                f"{champion_number:g} by more than {budget_factor:.0%}"
            )
        else:
            details.append(f"split {split_name!r}: {key} {candidate_number:g} vs {champion_number:g}")
        return
    limit = champion_number + tolerance
    if require_not_increase:
        limit = champion_number
    if candidate_number > limit + 1e-12:
        failures.append(
            f"split {split_name!r}: {key} {candidate_number:g} is worse than champion "
            f"{champion_number:g}"
        )
        return
    details.append(f"split {split_name!r}: {key} {candidate_number:g} vs {champion_number:g}")


def _compare_latency_metric(split_name: str, key: str, champion_value: object | None,
                            candidate_value: object | None, *, failures: list[str],
                            details: list[str], improvements: list[str]) -> None:
    if isinstance(champion_value, Mapping) or isinstance(candidate_value, Mapping):
        if champion_value is None or candidate_value is None:
            side = "candidate" if candidate_value is None else "champion"
            failures.append(f"split {split_name!r}: {side} is missing metric {key!r}")
            return
        if not (isinstance(champion_value, Mapping) and isinstance(candidate_value, Mapping)):
            failures.append(f"split {split_name!r}: metric {key!r} must have the same shape on both sides")
            return
        if champion_value.get("decisions") == 0 or candidate_value.get("decisions") == 0:
            details.append(f"split {split_name!r}: {key} skipped (0 timed decisions)")
            return
        present = [subkey for subkey in LATENCY_SUMMARY_KEYS
                   if subkey in champion_value or subkey in candidate_value]
        if not present:
            failures.append(
                f"split {split_name!r}: metric {key!r} mapping must contain at least one of "
                f"{', '.join(LATENCY_SUMMARY_KEYS)}"
            )
            return
        for subkey in present:
            _compare_metric(
                split_name, f"{key}.{subkey}", champion_value.get(subkey),
                candidate_value.get(subkey), tolerance=0.0,
                budget_factor=LATENCY_BUDGET_FACTOR, require_not_increase=False,
                failures=failures, details=details, improvements=improvements)
        return
    _compare_metric(
        split_name, key, champion_value, candidate_value, tolerance=0.0,
        budget_factor=LATENCY_BUDGET_FACTOR, require_not_increase=False,
        failures=failures, details=details, improvements=improvements)


def _category_rate(records: Mapping[str, Mapping[str, object]], category: str) -> float | None:
    group = [record for record in records.values() if record["category"] == category]
    if not group:
        return None
    if category == "impossible":
        hits = sum(record["outcome"] == "decline" for record in group)
    elif category == "missing_value":
        hits = sum(record["outcome"] == "ask" for record in group)
    else:
        hits = sum(bool(record["task_success"]) for record in group)
    return hits / len(group)


def _compare_split(split_name: str, kind: str, champion_split: Mapping[str, object],
                   candidate_split: Mapping[str, object], champion_top: Mapping[str, object],
                   candidate_top: Mapping[str, object], failures: list[str],
                   details: list[str], wins: list[str], *, accuracy_drop_limit: int,
                   improvements: list[str], compression: bool = False) -> bool:
    """Compare one split; return False when the record ids differ and nothing could be compared."""
    champion_records = _validated_records(champion_split, split_name)
    candidate_records = _validated_records(candidate_split, f"candidate:{split_name}")
    if set(champion_records) != set(candidate_records):
        missing = sorted(set(champion_records) - set(candidate_records))
        extra = sorted(set(candidate_records) - set(champion_records))
        failures.append(
            f"split {split_name!r}: record ids differ (candidate missing {missing[:5]}, extra {extra[:5]})"
        )
        return False
    champion_successes = sum(bool(record["task_success"]) for record in champion_records.values())
    candidate_successes = sum(bool(record["task_success"]) for record in candidate_records.values())
    total = len(champion_records)
    champion_rate = champion_successes / total if total else 0.0
    candidate_rate = candidate_successes / total if total else 0.0
    details.append(
        f"split {split_name!r}: task success {candidate_successes}/{total} ({candidate_rate:.1%}) "
        f"vs champion {champion_successes}/{total} ({champion_rate:.1%})"
    )
    if kind in ("validation", "stress") and champion_successes - candidate_successes > accuracy_drop_limit:
        failures.append(
            f"split {split_name!r}: accuracy dropped by {champion_successes - candidate_successes} requests "
            f"(limit {accuracy_drop_limit})"
        )
    if kind in ("validation", "stress") and candidate_rate - champion_rate >= WIN_MARGIN - 1e-12:
        wins.append(f"{split_name} +{100 * (candidate_rate - champion_rate):.1f} points")

    champion_wrong = sum(int(record["wrong_actions"]) for record in champion_records.values())
    candidate_wrong = sum(int(record["wrong_actions"]) for record in candidate_records.values())
    if candidate_wrong > champion_wrong:
        failures.append(
            f"split {split_name!r}: wrong actions increased from {champion_wrong} to {candidate_wrong}"
        )
    else:
        details.append(f"split {split_name!r}: wrong actions {candidate_wrong} vs {champion_wrong}")

    for category in ("impossible", "missing_value", "complete_single"):
        champion_floor = _category_rate(champion_records, category)
        candidate_floor = _category_rate(candidate_records, category)
        if champion_floor is None and candidate_floor is None:
            continue
        if champion_floor is None or candidate_floor is None:
            failures.append(f"split {split_name!r}: category {category!r} missing on one side")
            continue
        group_size = sum(record["category"] == category for record in champion_records.values())
        # compression mode spends its bounded accuracy drop on complete_single task success only;
        # decline and ask floors are safety floors and never move
        allowed = accuracy_drop_limit / group_size if compression and category == "complete_single" else 0.0
        if candidate_floor + allowed + 1e-12 < champion_floor:
            failures.append(
                f"split {split_name!r}: category {category!r} floor dropped from "
                f"{champion_floor:.1%} to {candidate_floor:.1%}"
            )

    for key in CALIBRATION_METRICS:
        _compare_metric(
            split_name, key, _metric(champion_split, champion_top, key),
            _metric(candidate_split, candidate_top, key), tolerance=CALIBRATION_TOLERANCE,
            budget_factor=None, require_not_increase=False, failures=failures, details=details)
    for key in LATENCY_METRICS:
        _compare_latency_metric(
            split_name, key, _metric(champion_split, champion_top, key),
            _metric(candidate_split, candidate_top, key),
            failures=failures, details=details, improvements=improvements)
    for key in DISK_METRICS:
        _compare_metric(
            split_name, key, _metric(champion_split, champion_top, key),
            _metric(candidate_split, candidate_top, key), tolerance=0.0,
            budget_factor=None, require_not_increase=True, failures=failures, details=details,
            improvements=improvements)
    for key in MEMORY_METRICS:
        _compare_metric(
            split_name, key, _metric(champion_split, champion_top, key),
            _metric(candidate_split, candidate_top, key), tolerance=0.0,
            budget_factor=None, require_not_increase=True, failures=failures, details=details,
            improvements=improvements)
    return True


def evaluate_gate(champion: Mapping[str, object], candidate: Mapping[str, object],
                  default_split: str = _SINGLE_SPLIT_DEFAULT, *, mode: str | None = None,
                  max_accuracy_drop: int | None = None) -> GateResult:
    if mode is None:
        resolved_mode = "compression" if max_accuracy_drop is not None else "strict"
    else:
        resolved_mode = mode
    if resolved_mode not in GATE_MODES:
        raise ValueError(f"unknown mode {resolved_mode!r}; choose from {', '.join(GATE_MODES)}")
    if max_accuracy_drop is not None and (
            not isinstance(max_accuracy_drop, int) or isinstance(max_accuracy_drop, bool)
            or max_accuracy_drop < 0):
        raise ValueError("max_accuracy_drop must be a non-negative integer")
    if resolved_mode == "compression":
        drop_limit = COMPRESSION_ACCURACY_DROP_LIMIT if max_accuracy_drop is None else max_accuracy_drop
    else:
        drop_limit = ACCURACY_DROP_LIMIT if max_accuracy_drop is None else max_accuracy_drop
    failures: list[str] = []
    details: list[str] = []
    wins: list[str] = []
    improvements: list[str] = []
    try:
        champion_splits = _extract_splits(champion, default_split)
        candidate_splits = _extract_splits(candidate, default_split)
    except ValueError as error:
        return GateResult(False, (f"invalid report: {error}",), ())

    for name in sorted(set(champion_splits) - set(candidate_splits)):
        failures.append(f"split {name!r} is missing from candidate")
    for name in sorted(set(candidate_splits) - set(champion_splits)):
        failures.append(f"split {name!r} is missing from champion")

    if "splits" not in candidate and "split" not in candidate and "records" in candidate:
        details.append(f"candidate report has no split field, counted as {default_split!r}")
    details.append(f"mode: {resolved_mode} (task success drop limit {drop_limit} per primary split)")
    common_names = sorted(set(champion_splits) & set(candidate_splits))
    primary_names = [name for name in common_names if _split_kind(name) in ("validation", "stress")]
    evaluated_primary = False
    for name in common_names:
        kind = _split_kind(name)
        gated = kind != "old_dev" or not primary_names
        split_failures: list[str] = []
        try:
            compared = _compare_split(
                name, kind, champion_splits[name], candidate_splits[name], champion, candidate,
                split_failures, details, wins, accuracy_drop_limit=drop_limit,
                improvements=improvements, compression=resolved_mode == "compression")
        except ValueError as error:
            split_failures.append(str(error))
            compared = False
        if gated:
            failures.extend(split_failures)
        else:
            details.extend(f"dev split reported, not gated: {reason}" for reason in split_failures)
        if compared and kind in ("validation", "stress"):
            evaluated_primary = True

    if not evaluated_primary:
        if not primary_names:
            failures.append("no primary split (validation or stress) present in both reports")
    else:
        if resolved_mode == "strict" and not wins:
            failures.append(
                f"no primary split improves by at least {100 * WIN_MARGIN:.0f} percentage points"
            )
        if resolved_mode == "compression":
            unique_improvements = list(dict.fromkeys(improvements))
            if not unique_improvements:
                failures.append(
                    "compression mode requires a real improvement in a disk, latency or memory "
                    "metric (for example disk_mb, latency_ms or peak_rss_mb) present in both "
                    "reports; musdk eval reports do not carry them, so add them to both reports"
                )
            else:
                details.append("compression improvement: " + ", ".join(unique_improvements))
    if wins:
        details.append("claimed win: " + ", ".join(wins))

    return GateResult(not failures, tuple(failures), tuple(details))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--champion", required=True, type=Path, help="champion report JSON path")
    parser.add_argument("--candidate", required=True, type=Path, help="candidate report JSON path")
    parser.add_argument("--split", default=_SINGLE_SPLIT_DEFAULT,
                        help="split name for a top-level records report (default: validation)")
    parser.add_argument("--mode", choices=GATE_MODES, default=None,
                        help="strict (default) requires an accuracy win; compression allows a "
                             "configured drop with a size, latency or memory improvement")
    parser.add_argument("--max-accuracy-drop", type=int, default=None,
                        help="max task success drop per validation/stress split in requests "
                             "(implies compression mode unless --mode is set)")
    args = parser.parse_args(argv)
    try:
        champion = load_report(args.champion)
        candidate = load_report(args.candidate)
        result = evaluate_gate(champion, candidate, args.split, mode=args.mode,
                               max_accuracy_drop=args.max_accuracy_drop)
    except (OSError, ValueError) as error:
        print("FAIL")
        print(f"- {error}")
        return 1
    print("PASS" if result.passed else "FAIL")
    for reason in result.failures:
        print(f"- {reason}")
    for detail in result.details:
        print(f"- {detail}")
    return 0 if result.passed else 1


if __name__ == "__main__":
    sys.exit(main())
