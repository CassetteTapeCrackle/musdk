"""Training-data export from labelled datasets, on inline fixtures only."""

import copy
import json

import pytest

from musdk.eval import OracleBackend, training_data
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


def _write_dataset(path, requests):
    path.write_text(json.dumps({"reference_date": "2026-12-28", "requests": requests}),
                    encoding="utf-8")


def _failing_request(request_id="train-fail"):
    return {
        "id": request_id,
        "request": "add milk and add milk",
        "category": "multi_step",
        "expected_outcome": "done",
        "expected_calls": [
            {"tool": "add_task", "args": {"title": "milk"}},
            {"tool": "add_task", "args": {"title": "milk"}},
        ],
        "expected_pending": None,
        "expected_ask_for": [],
    }


def test_failed_trajectories_carry_the_outcome_in_skipped_reasons():
    dataset = sample_dataset()
    dataset["requests"].append(_failing_request())

    result = export_dataset(dataset)

    assert "outcome" in result.skipped_reasons["train-fail"]
    assert set(result.skipped_reasons) == set(result.skipped_ids)


def test_cli_prints_skip_reasons_to_stderr(tmp_path, capsys):
    path = tmp_path / "data.json"
    dataset = sample_dataset()
    _write_dataset(path, dataset["requests"] + [_failing_request()])

    assert main(["--file", str(path), "--out", str(tmp_path / "out.jsonl")]) == 0

    assert "skipped train-fail: outcome" in capsys.readouterr().err


def test_cli_exits_non_zero_when_every_trajectory_fails(tmp_path, capsys):
    path = tmp_path / "data.json"
    _write_dataset(path, [_failing_request()])
    out = tmp_path / "out.jsonl"

    assert main(["--file", str(path), "--out", str(out)]) == 1

    err = capsys.readouterr().err
    assert "skipped train-fail" in err and "none of 1 trajectories succeeded" in err
    assert not out.exists()


def test_conflicting_labels_for_the_same_question_are_reported(monkeypatch):
    def fake_replay(record, today, spec):
        label = "yes" if record.id == "train-001" else "no"
        return [{"request_id": record.id, "category": record.category, "state": {},
                 "question": "q?", "options": ["no", "yes"], "kind": "noul",
                 "label": label, "label_index": 0}], None

    monkeypatch.setattr(training_data, "_replay_record", fake_replay)

    result = export_dataset(sample_dataset())

    assert len(result.examples) == 1 and result.examples[0]["request_id"] == "train-001"
    assert result.duplicates_removed == 3
    assert len(result.label_conflicts) == 3
    assert "train-001 labels 'yes'" in result.label_conflicts[0]


def test_cli_reports_custom_state_loader_failures_cleanly(tmp_path, capsys, monkeypatch):
    def broken(*_args, **_kwargs):
        raise KeyError("tasks")

    monkeypatch.setattr(training_data, "export_datasets", broken)
    path = tmp_path / "data.json"
    _write_dataset(path, sample_dataset()["requests"])

    assert main(["--file", str(path), "--out", str(tmp_path / "out.jsonl")]) == 1
    assert "KeyError" in capsys.readouterr().err


def test_duplicate_request_ids_across_files_are_rejected_naming_both(tmp_path, capsys):
    first = tmp_path / "first.json"
    second = tmp_path / "second.json"
    request = sample_dataset()["requests"][0]
    _write_dataset(first, [request])
    _write_dataset(second, [request])

    assert main(["--file", str(first), "--file", str(second), "--out", str(tmp_path / "o.jsonl")]) == 1

    err = capsys.readouterr().err
    assert "train-001" in err and "first.json" in err and "second.json" in err


def test_heldout_paths_are_refused_for_input_output_and_loaders(tmp_path, capsys):
    heldout = tmp_path / "heldout"
    heldout.mkdir()
    _write_dataset(heldout / "data.json", sample_dataset()["requests"])
    ok = tmp_path / "ok.json"
    _write_dataset(ok, sample_dataset()["requests"])

    assert main(["--file", str(heldout / "data.json"), "--out", str(tmp_path / "o.jsonl")]) == 1
    assert "heldout" in capsys.readouterr().err
    assert main(["--file", str(ok), "--out", str(heldout / "o.jsonl")]) == 1
    assert "heldout" in capsys.readouterr().err
    assert not (heldout / "o.jsonl").exists()
    with pytest.raises(ValueError, match="heldout"):
        write_examples(heldout / "o.jsonl", [])
    with pytest.raises(ValueError, match="heldout"):
        load_examples(heldout / "o.jsonl")


def test_cli_accepts_apps_registered_after_import(tmp_path, capsys, monkeypatch):
    from dataclasses import replace

    from musdk.contract import registry

    monkeypatch.setattr(registry, "APPS_BY_NAME", dict(registry.APPS_BY_NAME))
    monkeypatch.setattr(registry, "APP_NAMES", registry.APP_NAMES)
    registry.register_app(replace(registry.get_app("todo"), name="late-todo"))
    path = tmp_path / "data.json"
    _write_dataset(path, sample_dataset()["requests"])

    assert main(["--app", "late-todo", "--file", str(path), "--out", str(tmp_path / "o.jsonl")]) == 0
