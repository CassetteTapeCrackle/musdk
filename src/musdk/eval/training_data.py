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
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import date
from pathlib import Path

from musdk.contract import registry
from musdk.contract.registry import AppSpec, resolve_app
from musdk.eval import OracleBackend, RequestRecord, evaluate_record, validate_dataset
from musdk.eval.folds import ensure_not_heldout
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
    skipped_reasons: dict[str, str] = field(default_factory=dict)
    label_conflicts: list[str] = field(default_factory=list)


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


def _failure_reason(report: Mapping[str, object]) -> str:
    text = f"outcome {report['outcome']} (expected {report['expected_outcome']})"
    if report["reason"]:
        text += f", reason: {report['reason']}"
    if report["ask_for"]:
        text += f", ask_for: {', '.join(map(str, report['ask_for']))}"
    return text


def _replay_record(record: RequestRecord, today: date,
                   spec: AppSpec) -> tuple[list[dict[str, object]], str | None]:
    """Examples of a successful replay, or ([], why it failed)."""
    backend = RecordingBackend(record, spec)
    report = evaluate_record(record, backend, today, app=spec)
    if not report["task_success"]:
        return [], _failure_reason(report)
    return [_example(record, choice) for choice in backend.recordings], None


def export_record(record: RequestRecord, today: date,
                  app: AppSpec | str = "todo") -> tuple[list[dict[str, object]], bool]:
    examples, failure = _replay_record(record, today, resolve_app(app))
    return examples, failure is None


def export_datasets(datasets: Iterable[object], app: AppSpec | str = "todo",
                    sources: Sequence[str] | None = None) -> ExportResult:
    """Replay every dataset. Request ids must be unique across datasets; sources names them in errors."""
    spec = resolve_app(app)
    examples: list[dict[str, object]] = []
    first_by_key: dict[str, dict[str, object]] = {}
    id_source: dict[str, str] = {}
    skipped_ids: list[str] = []
    skipped_reasons: dict[str, str] = {}
    label_conflicts: list[str] = []
    duplicates_removed = 0
    record_count = 0
    for position, dataset in enumerate(datasets):
        source = sources[position] if sources is not None else f"dataset {position + 1}"
        today, records = validate_dataset(dataset, app=spec)
        for record in records:
            if record.id in id_source:
                raise ValueError(
                    f"duplicate request id {record.id!r} in {id_source[record.id]} and {source}")
            id_source[record.id] = source
            record_count += 1
            record_examples, failure = _replay_record(record, today, spec)
            if failure is not None:
                skipped_ids.append(record.id)
                skipped_reasons[record.id] = failure
                continue
            for example in record_examples:
                key = _example_key(example)
                first = first_by_key.get(key)
                if first is not None:
                    duplicates_removed += 1
                    if first["label"] != example["label"]:
                        label_conflicts.append(
                            f"{example['question']!r}: {first['request_id']} labels {first['label']!r}, "
                            f"{example['request_id']} labels {example['label']!r}")
                    continue
                first_by_key[key] = example
                examples.append(example)
    return ExportResult(examples, record_count, skipped_ids, duplicates_removed,
                        skipped_reasons, label_conflicts)


def export_dataset(dataset: object, app: AppSpec | str = "todo") -> ExportResult:
    return export_datasets([dataset], app=app)


def write_examples(path: Path | str, examples: Iterable[Mapping[str, object]]) -> None:
    output_path = ensure_not_heldout(path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as file:
        for example in examples:
            file.write(json.dumps(example, ensure_ascii=False) + "\n")


def load_examples(path: Path | str) -> list[dict[str, object]]:
    with ensure_not_heldout(path).open(encoding="utf-8") as file:
        return [json.loads(line) for line in file if line.strip()]


def _load_dataset(path: Path) -> object:
    with ensure_not_heldout(path).open(encoding="utf-8") as file:
        return json.load(file)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Export decision-question training examples from labelled request datasets."
    )
    parser.add_argument("--app", choices=registry.APP_NAMES, default="todo", help="app to export examples for")
    parser.add_argument("--file", required=True, action="append", type=Path, dest="files",
                        help="labelled dataset JSON path; repeat for several datasets")
    parser.add_argument("--out", required=True, type=Path, help="output JSONL path")
    parser.add_argument("--summary", action="store_true", help="print export counts and skipped ids")
    args = parser.parse_args(argv)
    try:
        ensure_not_heldout(args.out)
        datasets = [_load_dataset(path) for path in args.files]
        result = export_datasets(datasets, args.app, [str(path) for path in args.files])
    except (OSError, ValueError, KeyError, TypeError) as error:
        print(f"error: {type(error).__name__}: {error}", file=sys.stderr)
        return 1
    for request_id, reason in result.skipped_reasons.items():
        print(f"skipped {request_id}: {reason}", file=sys.stderr)
    for conflict in result.label_conflicts:
        print(f"warning: conflicting labels for identical question, kept the first: {conflict}",
              file=sys.stderr)
    if result.record_count and not result.examples:
        print(f"error: none of {result.record_count} trajectories succeeded, nothing written to {args.out}",
              file=sys.stderr)
        return 1
    write_examples(args.out, result.examples)
    if args.summary:
        kept = result.record_count - len(result.skipped_ids)
        print(f"Wrote {len(result.examples)} examples from {kept}/{result.record_count} requests to {args.out}")
        print(f"Removed {result.duplicates_removed} duplicate examples")
        if result.label_conflicts:
            print(f"Conflicting labels: {len(result.label_conflicts)}")
        if result.skipped_ids:
            print(f"Skipped failed trajectories: {', '.join(result.skipped_ids)}")
    return 0


def __getattr__(name: str) -> object:
    if name == "APP_NAMES":
        return registry.APP_NAMES
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


if __name__ == "__main__":
    raise SystemExit(main())
