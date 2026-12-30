"""Laya training row conversion, on inline fixtures only."""

import json

import pytest

from musdk.tools import export_laya_training as laya_export


def choice_example(**overrides):
    example = {
        "request_id": "r1",
        "category": "complete_single",
        "state": {"request": "mark buy milk as done"},
        "question": "Which tool should be called next for this request?",
        "options": ["complete_task: Mark done", "add_task: Add a task"],
        "kind": "choice",
        "label": "complete_task: Mark done",
        "label_index": 0,
    }
    example.update(overrides)
    return example


def noul_example(**overrides):
    example = {
        "request_id": "r2",
        "category": "impossible",
        "state": {"request": "book a flight"},
        "question": "Can this app do what the request asks?",
        "options": ["no", "yes"],
        "kind": "noul",
        "label": "no",
        "label_index": 0,
    }
    example.update(overrides)
    return example


def test_choice_row_matches_laya_backend_question_and_one_hot_gold():
    row = laya_export.to_laya_row(choice_example())

    assert row["state"] == {"request": "mark buy milk as done"}
    assert row["questions"] == {"q": {
        "type": "choice",
        "instructions": "Which tool should be called next for this request?",
        "criteria": {"complete_task: Mark done": None, "add_task: Add a task": None},
    }}
    assert row["gold"] == {"q": {"probabilities": {
        "complete_task: Mark done": 1.0, "add_task: Add a task": 0.0,
    }}}


def test_noul_row_omits_criteria_and_keys_gold_false_true():
    row = laya_export.to_laya_row(noul_example(label="yes", label_index=1))

    assert row["questions"] == {"q": {
        "type": "noul",
        "instructions": "Can this app do what the request asks?",
    }}
    assert row["gold"] == {"q": {"probabilities": {"false": 0.0, "true": 1.0}}}


def test_rejects_bad_label_or_noul_options():
    with pytest.raises(ValueError, match="label does not match"):
        laya_export.to_laya_row(choice_example(label_index=1))
    with pytest.raises(ValueError, match="duplicate choice options"):
        laya_export.to_laya_row(choice_example(options=["a", "a"], label="a", label_index=0))
    with pytest.raises(ValueError, match="unexpected noul options"):
        laya_export.to_laya_row(noul_example(options=["false", "true"], label="true", label_index=1))
    with pytest.raises(ValueError, match="unknown kind"):
        laya_export.to_laya_row(choice_example(kind="score"))


def test_split_is_deterministic_disjoint_and_holds_out_at_least_one_request():
    ids = {f"r{index}" for index in range(20)}
    first = laya_export.validation_request_ids(ids, 0.1)
    second = laya_export.validation_request_ids(ids, 0.1)

    assert first == second
    assert len(first) == 2
    assert first <= ids
    assert laya_export.validation_request_ids({"only"}, 0.1) == set()
    assert len(laya_export.validation_request_ids({"a", "b"}, 0.9)) == 1


def test_cli_writes_train_and_val_files_from_examples(tmp_path):
    examples = [choice_example(request_id="r1"), noul_example(request_id="r2")]
    input_path = tmp_path / "examples.jsonl"
    input_path.write_text("".join(json.dumps(example) + "\n" for example in examples), encoding="utf-8")
    out_dir = tmp_path / "laya"

    assert laya_export.main(["--input", str(input_path), "--out-dir", str(out_dir), "--val-fraction", "0.5"]) == 0

    def read(name):
        return [json.loads(line) for line in (out_dir / name).read_text(encoding="utf-8").splitlines()]

    assert len(read("train.jsonl")) + len(read("val.jsonl")) == 2
    assert len(read("val.jsonl")) == 1


def test_cli_single_request_goes_to_train(tmp_path):
    input_path = tmp_path / "examples.jsonl"
    input_path.write_text(json.dumps(choice_example()) + "\n", encoding="utf-8")
    out_dir = tmp_path / "laya"

    assert laya_export.main(["--input", str(input_path), "--out-dir", str(out_dir)]) == 0

    assert len((out_dir / "train.jsonl").read_text(encoding="utf-8").splitlines()) == 1
    assert (out_dir / "val.jsonl").read_text(encoding="utf-8") == ""


@pytest.mark.parametrize("flag", ["--input", "--out-dir"])
def test_cli_rejects_heldout_paths_case_insensitively(tmp_path, flag):
    safe = tmp_path / "examples.jsonl"
    args = {"--input": str(safe), "--out-dir": str(tmp_path / "laya")}
    args[flag] = str(tmp_path / "HeldOut" / "x")

    with pytest.raises(SystemExit):
        laya_export.main([item for pair in args.items() for item in pair])
    assert not (tmp_path / "HeldOut").exists()
