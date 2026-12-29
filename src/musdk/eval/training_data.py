"""Export decision-question training examples by replaying labelled request datasets.

Each request is replayed with the OracleBackend on the app's starting state at the dataset
reference_date. A recording backend captures every closed question the agent asks. Only
trajectories that match the expected task success (same rules as eval) contribute examples. It
never reads dev or heldout files.
"""

from __future__ import annotations

import argparse
import copy
import json
import sys
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from datetime import date
from pathlib import Path

from musdk.contract.registry import APP_NAMES, AppSpec, resolve_app
from musdk.eval import OracleBackend, RequestRecord, evaluate_record, validate_dataset
from musdk.runtime.decision import Decision, Kind, State


@dataclass(frozen=True)
class RecordedChoice:
    state: State
    question: str
    options: list[str]
    kind: Kind
    chosen_index: int
    chosen_option: str
    probs: list[float]


class RecordingBackend(OracleBackend):
    """OracleBackend that records each decision it answers."""

    name = "recording"

    def __init__(self, record: RequestRecord | Mapping[str, object],
                 app: AppSpec | str = "todo"):
        super().__init__(record, app)
        self.recordings: list[RecordedChoice] = []

    def _choice(self, state: State, question: str, options: list[str], kind: Kind) -> Decision:
        decision = super()._choice(state, question, options, kind)
        self.recordings.append(RecordedChoice(
            state=copy.deepcopy(state),
            question=question,
            options=list(options),
            kind=kind,
            chosen_index=decision.index,
            chosen_option=decision.choice,
            probs=list(decision.probs),
        ))
        return decision


@dataclass
class ExportResult:
    examples: list[dict[str, object]]
    record_count: int
    skipped_ids: list[str]
    duplicates_removed: int


def _example(record: RequestRecord, choice: RecordedChoice) -> dict[str, object]:
    return {
        "request_id": record.id,
        "category": record.category,
        "state": choice.state,
        "question": choice.question,
        "options": choice.options,
        "kind": choice.kind,
        "label": choice.chosen_option,
        "label_index": choice.chosen_index,
    }


def _example_key(example: Mapping[str, object]) -> str:
    return json.dumps(
        [example["state"], example["question"], example["options"], example["kind"]],
        sort_keys=True,
        ensure_ascii=False,
        separators=(",", ":"),
    )


def export_record(record: RequestRecord, today: date,
                  app: AppSpec | str = "todo") -> tuple[list[dict[str, object]], bool]:
    spec = resolve_app(app)
    backend = RecordingBackend(record, spec)
    report = evaluate_record(record, backend, today, app=spec)
    if not report["task_success"]:
        return [], False
    return [_example(record, choice) for choice in backend.recordings], True


def export_datasets(datasets: Iterable[object],
                    app: AppSpec | str = "todo") -> ExportResult:
    spec = resolve_app(app)
    examples: list[dict[str, object]] = []
    seen: set[str] = set()
    skipped_ids: list[str] = []
    duplicates_removed = 0
    record_count = 0
    for dataset in datasets:
        today, records = validate_dataset(dataset, app=spec)
        for record in records:
            record_count += 1
            record_examples, succeeded = export_record(record, today, app=spec)
            if not succeeded:
                skipped_ids.append(record.id)
                continue
            for example in record_examples:
                key = _example_key(example)
                if key in seen:
                    duplicates_removed += 1
                    continue
                seen.add(key)
                examples.append(example)
    return ExportResult(examples, record_count, skipped_ids, duplicates_removed)


def export_dataset(dataset: object, app: AppSpec | str = "todo") -> ExportResult:
    return export_datasets([dataset], app=app)


def write_examples(path: Path | str, examples: Iterable[Mapping[str, object]]) -> None:
    output_path = Path(path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as file:
        for example in examples:
            file.write(json.dumps(example, ensure_ascii=False) + "\n")


def load_examples(path: Path | str) -> list[dict[str, object]]:
    with Path(path).open(encoding="utf-8") as file:
        return [json.loads(line) for line in file if line.strip()]


def _load_dataset(path: Path) -> object:
    with path.open(encoding="utf-8") as file:
        return json.load(file)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Export decision-question training examples from labelled request datasets."
    )
    parser.add_argument("--app", choices=APP_NAMES, default="todo", help="app to export examples for")
    parser.add_argument("--file", required=True, action="append", type=Path, dest="files",
                        help="labelled dataset JSON path; repeat for several datasets")
    parser.add_argument("--out", required=True, type=Path, help="output JSONL path")
    parser.add_argument("--summary", action="store_true", help="print export counts and skipped ids")
    args = parser.parse_args(argv)
    try:
        datasets = [_load_dataset(path) for path in args.files]
        result = export_datasets(datasets, args.app)
    except (OSError, json.JSONDecodeError, ValueError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 1
    write_examples(args.out, result.examples)
    if args.summary:
        kept = result.record_count - len(result.skipped_ids)
        print(f"Wrote {len(result.examples)} examples from {kept}/{result.record_count} requests to {args.out}")
        print(f"Removed {result.duplicates_removed} duplicate examples")
        if result.skipped_ids:
            print(f"Skipped failed trajectories: {', '.join(result.skipped_ids)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
