"""Convert exported decision examples into Crivo training rows and a deterministic request split.

Rows follow Crivo's train/train.py format. Choice criteria map each option label to itself, and noul
criteria use empty false/true strings so option_texts renders the default "No." / "Yes." options,
matching CrivoBackend and Crivo.answer, which pass no criteria for noul questions.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path

from musdk.eval.folds import ensure_not_heldout

NOUL_CRITERIA = {"false": "", "true": ""}


def load_examples(path: Path | str) -> list[dict[str, object]]:
    with ensure_not_heldout(path).open(encoding="utf-8") as file:
        return [json.loads(line) for line in file if line.strip()]


def to_crivo_row(example: dict[str, object]) -> dict[str, object]:
    kind = example["kind"]
    options = example["options"]
    label = example["label"]
    label_index = example["label_index"]
    if not isinstance(options, list) or not isinstance(label_index, int):
        raise TypeError(f"{example['request_id']}: malformed options or label_index")
    if kind == "choice":
        if len(set(options)) != len(options):
            raise ValueError(f"{example['request_id']}: duplicate choice options")
        if not 0 <= label_index < len(options) or options[label_index] != label:
            raise ValueError(f"{example['request_id']}: label does not match options[label_index]")
        criteria: dict[str, str] = {option: option for option in options}
        target = [1.0 if index == label_index else 0.0 for index in range(len(options))]
    elif kind == "noul":
        if options != ["no", "yes"] or label not in options or label_index != options.index(label):
            raise ValueError(f"{example['request_id']}: unexpected noul options or label")
        criteria = dict(NOUL_CRITERIA)
        target = [1.0, 0.0] if label == "no" else [0.0, 1.0]
    else:
        raise ValueError(f"{example['request_id']}: unknown kind {kind!r}")
    return {
        "type": kind,
        "state": example["state"],
        "instructions": example["question"],
        "criteria": criteria,
        "target": target,
        "src": f"app/{example['category']}",
    }


def validation_request_ids(request_ids: set[str], val_fraction: float) -> set[str]:
    ordered = sorted(request_ids, key=lambda rid: hashlib.sha256(rid.encode("utf-8")).hexdigest())
    # Keep at least one request in train: a single request goes to train, val stays empty.
    count = min(max(1, round(len(ordered) * val_fraction)), len(ordered) - 1) if ordered else 0
    return set(ordered[:count])


def write_jsonl(path: Path, rows: list[dict[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as file:
        for row in rows:
            file.write(json.dumps(row, ensure_ascii=False) + "\n")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Convert decision examples to Crivo training JSONL.")
    parser.add_argument("--input", type=Path, default=Path("data/train/decision_examples.jsonl"))
    parser.add_argument("--out-dir", type=Path, default=Path("data/train/crivo"))
    parser.add_argument("--val-fraction", type=float, default=0.1)
    args = parser.parse_args(argv)
    if not 0.0 < args.val_fraction < 1.0:
        parser.error("--val-fraction must be between 0 and 1")
    try:
        ensure_not_heldout(args.input)
        ensure_not_heldout(args.out_dir)
    except ValueError as error:
        parser.error(str(error))

    examples = load_examples(args.input)
    if not examples:
        parser.error("input has no examples")
    request_ids = {str(example["request_id"]) for example in examples}
    val_ids = validation_request_ids(request_ids, args.val_fraction)
    train_rows: list[dict[str, object]] = []
    val_rows: list[dict[str, object]] = []
    for example in examples:
        row = to_crivo_row(example)
        (val_rows if str(example["request_id"]) in val_ids else train_rows).append(row)

    write_jsonl(args.out_dir / "train.jsonl", train_rows)
    write_jsonl(args.out_dir / "val.jsonl", val_rows)
    for name, rows in (("train", train_rows), ("val", val_rows)):
        kinds = Counter(str(row["type"]) for row in rows)
        print(f"{name}: {len(rows)} rows ({dict(sorted(kinds.items()))})")
    print(f"requests: {len(request_ids) - len(val_ids)} train / {len(val_ids)} val")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
