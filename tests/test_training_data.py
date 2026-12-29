"""Training-data export from labelled datasets, on inline fixtures only."""

import copy
import json

from musdk.eval import OracleBackend
from musdk.eval.training_data import (
    export_dataset,
    load_examples,
    main,
    write_examples,
)
from musdk.runtime.agent import CAPABLE_QUESTION, DONE_QUESTION, TOOL_QUESTION
from musdk.runtime.compiler import NOT_SPECIFIED

FIELDS = {
    "request_id",
    "category",
    "state",
    "question",
    "options",
    "kind",
    "label",
    "label_index",
}


def sample_dataset():
    return {
        "reference_date": "2026-12-28",
        "requests": [
            {
                "id": "train-001",
                "request": "mark buy milk as done",
                "category": "complete_single",
                "expected_outcome": "done",
                "expected_calls": [{"tool": "complete_task", "args": {"task": 1}}],
                "expected_pending": None,
                "expected_ask_for": [],
                "notes": "one task completed",
            },
            {
                "id": "train-002",
                "request": "complete buy milk and set call the dentist due on friday",
                "category": "multi_step",
                "expected_outcome": "done",
                "expected_calls": [
                    {"tool": "complete_task", "args": {"task": 1}},
                    {"tool": "set_due_date", "args": {"task": 2, "due": "2027-01-01"}},
                ],
                "expected_pending": None,
                "expected_ask_for": [],
                "notes": "friday relative to Monday 2026-12-28",
            },
            {
                "id": "train-003",
                "request": "rename buy milk",
                "category": "missing_value",
                "expected_outcome": "ask",
                "expected_calls": [],
                "expected_pending": {"tool": "rename_task", "args": {"task": 1}},
                "expected_ask_for": ["title"],
                "notes": "new title is missing",
            },
            {
                "id": "train-004",
                "request": "book a flight to Rome",
                "category": "impossible",
                "expected_outcome": "decline",
                "expected_calls": [],
                "expected_pending": None,
                "expected_ask_for": [],
                "notes": "no travel tool",
            },
        ],
    }


def test_export_emits_capability_tool_arg_and_done_examples():
    result = export_dataset(sample_dataset())

    assert result.record_count == 4
    assert result.skipped_ids == []
    assert result.duplicates_removed == 0
    assert len(result.examples) == 17
    assert {example["category"] for example in result.examples} == {
        "complete_single", "multi_step", "missing_value", "impossible",
    }
    questions = [example["question"] for example in result.examples]
    assert questions.count(CAPABLE_QUESTION) == 4
    assert questions.count(TOOL_QUESTION) == 4
    assert questions.count(DONE_QUESTION) == 3
    assert sum("argument `task`" in question for question in questions) == 4
    assert sum("argument `due`" in question for question in questions) == 1
    assert sum("argument `title`" in question for question in questions) == 1

    capability = [example for example in result.examples if example["question"] == CAPABLE_QUESTION]
    assert all(example["kind"] == "noul" and example["options"] == ["no", "yes"]
               for example in capability)
    assert {example["request_id"]: example["label"] for example in capability} == {
        "train-001": "yes",
        "train-002": "yes",
        "train-003": "yes",
        "train-004": "no",
    }
    tool = [example for example in result.examples if example["question"] == TOOL_QUESTION]
    assert all(example["kind"] == "choice" for example in tool)
    assert [example["label"].split(":")[0] for example in tool] == [
        "complete_task", "complete_task", "set_due_date", "rename_task",
    ]
    done = [example for example in result.examples if example["question"] == DONE_QUESTION]
    assert all(example["kind"] == "noul" for example in done)
    assert [example["label"] for example in done] == ["yes", "no", "yes"]

    missing_title = next(example for example in result.examples if "`title`" in example["question"])
    assert missing_title["label"] == NOT_SPECIFIED
    assert missing_title["kind"] == "choice"


def test_exported_examples_are_json_safe_and_labels_match_oracle():
    dataset = sample_dataset()
    records_by_id = {record["id"]: record for record in dataset["requests"]}
    result = export_dataset(dataset)

    for example in result.examples:
        assert set(example) == FIELDS
        assert example["kind"] in ("choice", "noul")
        assert example["label"] == example["options"][example["label_index"]]
        assert json.loads(json.dumps(example)) == example
        assert isinstance(example["state"], dict)
        assert example["state"]["request"] == records_by_id[example["request_id"]]["request"]
        decision = OracleBackend(records_by_id[example["request_id"]]).choice(
            example["state"], example["question"], example["options"], example["kind"]
        )
        assert decision.choice == example["label"]
        assert decision.index == example["label_index"]


def test_failed_trajectory_is_excluded_and_reported_as_skipped():
    dataset = sample_dataset()
    dataset["requests"].append({
        "id": "train-fail",
        "request": "add milk and add milk",
        "category": "multi_step",
        "expected_outcome": "done",
        "expected_calls": [
            {"tool": "add_task", "args": {"title": "milk"}},
            {"tool": "add_task", "args": {"title": "milk"}},
        ],
        "expected_pending": None,
        "expected_ask_for": [],
    })

    result = export_dataset(dataset)

    assert result.skipped_ids == ["train-fail"]
    assert result.record_count == 5
    assert len(result.examples) == 17
    assert all(example["request_id"] != "train-fail" for example in result.examples)


def test_identical_examples_are_deduplicated_keeping_first_record():
    dataset = sample_dataset()
    first = copy.deepcopy(dataset["requests"][0])
    second = copy.deepcopy(dataset["requests"][0])
    dataset["requests"] = [first, second]
    second["id"] = "train-002"

    result = export_dataset(dataset)

    assert result.record_count == 2
    assert result.duplicates_removed == 4
    assert len(result.examples) == 4
    assert {example["request_id"] for example in result.examples} == {"train-001"}
    again = export_dataset(dataset)
    assert again.examples == result.examples


def test_write_and_load_examples_round_trip_jsonl(tmp_path):
    examples = export_dataset(sample_dataset()).examples
    path = tmp_path / "examples.jsonl"

    write_examples(path, examples)

    assert load_examples(path) == examples
    lines = path.read_text(encoding="utf-8").splitlines()
    assert len(lines) == len(examples)
    assert [json.loads(line) for line in lines] == examples


def test_cli_exports_multiple_files_and_prints_summary(tmp_path, capsys):
    dataset = sample_dataset()
    first_path = tmp_path / "first.json"
    second_path = tmp_path / "second.json"
    first_path.write_text(json.dumps({
        "reference_date": dataset["reference_date"],
        "requests": dataset["requests"][:2],
    }), encoding="utf-8")
    second_path.write_text(json.dumps({
        "reference_date": dataset["reference_date"],
        "requests": dataset["requests"][2:],
    }), encoding="utf-8")
    out = tmp_path / "out" / "examples.jsonl"

    code = main(["--file", str(first_path), "--file", str(second_path), "--out", str(out), "--summary"])

    assert code == 0
    output = capsys.readouterr().out
    assert "17 examples from 4/4 requests" in output
    assert "Removed 0 duplicate examples" in output
    assert load_examples(out) == export_dataset(dataset).examples


def test_cli_fails_cleanly_on_invalid_dataset(tmp_path, capsys):
    path = tmp_path / "bad.json"
    path.write_text(json.dumps({"requests": []}), encoding="utf-8")
    out = tmp_path / "out.jsonl"

    assert main(["--file", str(path), "--out", str(out)]) == 1
    assert "reference_date" in capsys.readouterr().err
