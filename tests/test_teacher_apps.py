import json

import pytest

from musdk.apps import table
from musdk.contract.registry import get_app
from musdk.eval.teacher import (
    build_prompt,
    main,
    parse_response,
    validate_record,
    validate_records,
)


def valid_table_dataset():
    return {
        "reference_date": "2026-12-28",
        "requests": [
            {
                "id": "table-001",
                "request": 'rename column role to "title"',
                "category": "complete_single",
                "expected_outcome": "done",
                "expected_calls": [
                    {"tool": "rename_column", "args": {"old": "role", "new": "title"}},
                ],
                "expected_pending": None,
                "expected_ask_for": [],
            },
            {
                "id": "table-002",
                "request": 'set row 2 city to "Marseille"',
                "category": "complete_single",
                "expected_outcome": "done",
                "expected_calls": [
                    {"tool": "set_cell", "args": {"row": 2, "column": "city", "value": "Marseille"}},
                ],
                "expected_pending": None,
                "expected_ask_for": [],
            },
            {
                "id": "table-003",
                "request": "set row 1 city",
                "category": "missing_value",
                "expected_outcome": "ask",
                "expected_calls": [],
                "expected_pending": {"tool": "set_cell", "args": {"row": 1, "column": "city"}},
                "expected_ask_for": ["value"],
            },
            {
                "id": "table-004",
                "request": "sort the table by city",
                "category": "impossible",
                "expected_outcome": "decline",
                "expected_calls": [],
                "expected_pending": None,
                "expected_ask_for": [],
            },
        ],
    }


def test_build_prompt_for_table_describes_tools_state_and_schema_rules():
    prompt = build_prompt(4, app="table")
    assert "table app" in prompt
    assert "exactly 4 records" in prompt
    assert "2026-12-28" in prompt and "Monday" in prompt
    for tool in table.TOOLS:
        assert tool.name in prompt
        assert f"risk: {tool.risk}" in prompt
        for arg in tool.args:
            assert arg.name in prompt
    for column in table.STARTING_STATE.columns:
        assert column in prompt
    for row in table.STARTING_STATE.rows:
        for value in row.values:
            assert value in prompt
    for field in ("expected_calls", "expected_pending", "expected_ask_for", "category", "expected_outcome"):
        assert field in prompt
    assert "integer row ids in STARTING_STATE" in prompt
    assert "column names in STARTING_STATE" in prompt
    assert "quoted(request)" in prompt and "phrases(request)" in prompt
    assert "table.run" in prompt
    assert "todo.run" not in prompt


def test_build_prompt_accepts_table_spec_and_rejects_non_positive_count():
    spec = get_app("table")
    assert build_prompt(2, spec) == build_prompt(2, "table")
    with pytest.raises(ValueError, match="at least 1"):
        build_prompt(0, app=spec)


def test_parse_response_and_validate_valid_table_dataset():
    dataset = valid_table_dataset()
    reply = "Here is the dataset:\n```json\n" + json.dumps(dataset) + "\n```\nDone."
    assert parse_response(reply, app="table") == dataset["requests"]
    assert parse_response(json.dumps(dataset["requests"]), app=get_app("table")) == dataset["requests"]
    assert validate_records(dataset, app="table") == []
    assert validate_records(dataset, app=get_app("table")) == []
    for record in dataset["requests"]:
        assert validate_record(record, app="table") == []


def test_validate_record_checks_table_item_values_text_and_replay():
    record = valid_table_dataset()["requests"][1]
    record["expected_calls"][0]["args"]["row"] = 99
    assert any(
        "row id 99 is not in STARTING_STATE" in error
        for error in validate_record(record, app="table")
    )

    record = valid_table_dataset()["requests"][1]
    record["expected_calls"][0]["args"]["column"] = "colour"
    assert any(
        "column 'colour' is not in STARTING_STATE" in error
        for error in validate_record(record, app="table")
    )

    record = valid_table_dataset()["requests"][1]
    record["expected_calls"][0]["args"]["value"] = "Berlin"
    assert any(
        "not offered by quoted(request) or phrases(request)" in error
        for error in validate_record(record, app="table")
    )

    record = valid_table_dataset()["requests"][1]
    record["category"] = "multi_step"
    record["request"] = "delete row 1 and delete row 1"
    record["expected_calls"] = [
        {"tool": "delete_row", "args": {"row": 1}},
        {"tool": "delete_row", "args": {"row": 1}},
    ]
    assert any(
        "row id 1 is not in the state after the earlier calls" in error
        for error in validate_record(record, app="table")
    )


def test_validate_record_lets_a_later_call_use_an_item_an_earlier_call_created():
    record = valid_table_dataset()["requests"][1]
    record["category"] = "multi_step"
    record["request"] = 'add a row "Zoe" and set its city to "Rome"'
    record["expected_calls"] = [
        {"tool": "add_row", "args": {"value": "Zoe"}},
        {"tool": "set_cell", "args": {"row": 4, "column": "city", "value": "Rome"}},
    ]
    assert validate_record(record, app="table") == []

    record["expected_calls"][1]["args"]["row"] = 5
    assert any("row id 5 is not in the state after the earlier calls" in error
               for error in validate_record(record, app="table"))


def test_table_dataset_is_rejected_under_todo_default():
    errors = validate_records(valid_table_dataset())
    assert any("unknown tool 'rename_column'" in error for error in errors)


def test_main_table_prints_prompt_and_validates_files(tmp_path, capsys):
    assert main(["--app", "table", "--print-prompt", "--count", "2"]) == 0
    out = capsys.readouterr().out
    assert "table app" in out
    assert "exactly 2 records" in out
    assert "rename_column" in out

    path = tmp_path / "table_dataset.json"
    path.write_text(json.dumps(valid_table_dataset()), encoding="utf-8")
    assert main(["--app", "table", "--validate", str(path)]) == 0
    assert "Valid: 4 requests" in capsys.readouterr().out

    dataset = valid_table_dataset()
    dataset["requests"][1]["expected_calls"][0]["args"]["row"] = 99
    path.write_text(json.dumps(dataset), encoding="utf-8")
    assert main(["--app", "table", "--validate", str(path)]) == 1
    assert "row id 99 is not in STARTING_STATE" in capsys.readouterr().err
