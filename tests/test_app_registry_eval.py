"""App registry, table evaluation and table training-data export on inline fixtures."""

import dataclasses
import json

import pytest

from musdk import eval as eval_module
from musdk.apps import table, todo
from musdk.contract.registry import get_app
from musdk.contract.schema import App, AppError, Arg, Tool
from musdk.eval import OracleBackend, evaluate_dataset, main, validate_dataset
from musdk.eval.teacher import validate_record as teacher_validate_record
from musdk.eval.training_data import export_dataset, load_examples
from musdk.eval.training_data import main as export_main


def table_dataset():
    return {
        "reference_date": "2026-12-28",
        "requests": [
            {
                "id": "table-001",
                "request": 'rename column role to "title"',
                "category": "complete_single",
                "expected_outcome": "done",
                "expected_calls": [{"tool": "rename_column", "args": {"old": "role", "new": "title"}}],
                "expected_pending": None,
                "expected_ask_for": [],
            },
            {
                "id": "table-002",
                "request": 'set row 2 role to "Marseille"',
                "category": "complete_single",
                "expected_outcome": "done",
                "expected_calls": [
                    {"tool": "set_cell", "args": {"row": 2, "column": "role", "value": "Marseille"}},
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
                "request": "merge this table with another spreadsheet",
                "category": "impossible",
                "expected_outcome": "decline",
                "expected_calls": [],
                "expected_pending": None,
                "expected_ask_for": [],
            },
        ],
    }


def test_todo_app_spec_keeps_existing_defaults():
    spec = get_app("todo")
    assert spec.app is todo.APP
    assert spec.starting_state is todo.STARTING_STATE
    assert spec.tools_by_name == todo.TOOLS_BY_NAME
    assert spec.item_values("task", spec.starting_state) == [1, 2, 3, 4]
    snapshot = todo.STARTING_STATE.snapshot()
    assert spec.option_label("task", 1, snapshot) == "buy milk"
    assert spec.option_label("task", 3, snapshot) == "pay rent (done)"
    duplicate = {
        "tasks": [
            {"id": 1, "title": "milk", "due": None, "done": False},
            {"id": 2, "title": "milk", "due": None, "done": True},
        ],
    }
    assert spec.option_label("task", 1, duplicate) == "milk (id 1)"
    assert spec.option_label("task", 2, duplicate) == "milk (id 2) (done)"


def test_table_app_spec_reads_items_and_labels_from_snapshot():
    spec = get_app("table")
    assert spec.app is table.APP
    assert spec.starting_state is table.STARTING_STATE
    assert spec.item_values("row", spec.starting_state) == [1, 2, 3]
    assert spec.item_values("column", spec.starting_state) == ["name", "role", "city"]
    snapshot = table.STARTING_STATE.snapshot()
    assert spec.option_label("row", 2, snapshot) == "row 2: Ben, designer, Lyon"
    assert spec.option_label("column", "role", snapshot) == "role"
    assert spec.option_label("row", 2, {"app_state": snapshot}) == "row 2: Ben, designer, Lyon"


def test_unknown_app_name_is_rejected():
    with pytest.raises(ValueError, match="unknown app 'calendar'"):
        get_app("calendar")


def test_table_dataset_validates_and_oracle_reaches_full_task_success():
    today, records = validate_dataset(table_dataset(), app="table")
    assert today.isoformat() == "2026-12-28"
    assert [record.id for record in records] == ["table-001", "table-002", "table-003", "table-004"]

    report = evaluate_dataset(table_dataset(), "oracle", app="table")

    assert report["task_successes"] == report["total"] == 4
    assert report["task_success_rate"] == 1.0
    assert report["outcome_matches"] == 4
    assert report["wrong_actions"] == 0
    assert all(record["task_success"] for record in report["records"])


def _rename_call(dataset):
    return dataset["requests"][0]["expected_calls"][0]


def _set_cell_call(dataset):
    return dataset["requests"][1]["expected_calls"][0]


@pytest.mark.parametrize(("mutate", "error"), [
    (lambda d: _rename_call(d).update(tool="clear_table"), "unknown tool"),
    (lambda d: _set_cell_call(d)["args"].update(extra=1), "has no argument"),
    (lambda d: _set_cell_call(d)["args"].pop("value"), "rejected"),
    (lambda d: _set_cell_call(d)["args"].update(row=99), "no row with id 99 in STARTING_STATE"),
    (lambda d: _set_cell_call(d)["args"].update(column="colour"), "no column 'colour' in STARTING_STATE"),
    (lambda d: _set_cell_call(d)["args"].update(value="Berlin"), "not offered by the request"),
])
def test_table_validation_rejects_bad_calls(mutate, error):
    dataset = table_dataset()
    mutate(dataset)
    with pytest.raises(ValueError, match=error):
        validate_dataset(dataset, app="table")


def test_table_export_uses_table_state_and_labels():
    dataset = table_dataset()
    records_by_id = {record["id"]: record for record in dataset["requests"]}

    result = export_dataset(dataset, app="table")

    assert result.record_count == 4
    assert result.skipped_ids == []
    assert result.examples
    assert all(example["state"]["app"] == table.APP.description for example in result.examples)
    assert all("columns" in example["state"]["app_state"] for example in result.examples)
    row_example = next(example for example in result.examples if "argument `row`" in example["question"])
    assert row_example["label"] == "row 2: Ben, designer, Lyon"
    column_example = next(
        example for example in result.examples
        if "argument `column`" in example["question"] and "`set_cell`" in example["question"]
    )
    assert column_example["label"] == "role"
    value_example = next(example for example in result.examples if "argument `value`" in example["question"])
    assert value_example["label"] == '"Marseille"'
    rename_example = next(example for example in result.examples if "argument `new`" in example["question"])
    assert rename_example["label"] == '"title"'
    for example in result.examples:
        decision = OracleBackend(records_by_id[example["request_id"]], app="table").choice(
            example["state"], example["question"], example["options"], example["kind"]
        )
        assert decision.choice == example["label"]
        assert decision.index == example["label_index"]


def test_training_data_cli_exports_table_dataset(tmp_path, capsys):
    path = tmp_path / "table.json"
    path.write_text(json.dumps(table_dataset()), encoding="utf-8")
    out = tmp_path / "table.jsonl"

    code = export_main(["--app", "table", "--file", str(path), "--out", str(out), "--summary"])

    assert code == 0
    assert "4/4 requests" in capsys.readouterr().out
    assert load_examples(out) == export_dataset(table_dataset(), app="table").examples


def test_eval_cli_evaluates_table_dataset(tmp_path, capsys):
    path = tmp_path / "table.json"
    path.write_text(json.dumps(table_dataset()), encoding="utf-8")

    assert main(["--app", "table", "--file", str(path), "--backend", "oracle", "--json"]) == 0

    report = json.loads(capsys.readouterr().out)
    assert report["task_successes"] == report["total"] == 4
    assert report["task_success_rate"] == 1.0


def test_training_data_exports_use_todo_by_default():
    dataset = {
        "reference_date": "2026-12-28",
        "requests": [{
            "id": "todo-001",
            "request": "mark buy milk as done",
            "category": "complete_single",
            "expected_outcome": "done",
            "expected_calls": [{"tool": "complete_task", "args": {"task": 1}}],
            "expected_pending": None,
            "expected_ask_for": [],
        }],
    }
    result = export_dataset(dataset)
    assert result.record_count == 1
    assert result.skipped_ids == []
    assert all(example["state"]["app"] == todo.APP.description for example in result.examples)


def test_eval_defaults_remain_todo():
    report = eval_module.evaluate_dataset({
        "reference_date": "2026-12-28",
        "requests": [{
            "id": "todo-001",
            "request": "mark buy milk as done",
            "category": "complete_single",
            "expected_outcome": "done",
            "expected_calls": [{"tool": "complete_task", "args": {"task": 1}}],
            "expected_pending": None,
            "expected_ask_for": [],
        }],
    }, "oracle")
    assert report["task_successes"] == report["total"] == 1


SHELF_TOOL = Tool("dust_shelf", "Dust one shelf.", "edit", (Arg("shelf", "shelf"),))


def _dust_shelf(state: tuple[str, ...], tool_name: str, args: dict[str, object]) -> tuple[str, ...]:
    if tool_name != "dust_shelf" or args.get("shelf") not in state:
        raise AppError(f"cannot run {tool_name} with {args}")
    return state


SHELF_APP = App(
    name="shelf",
    description="Shelves you can dust.",
    tools=(SHELF_TOOL,),
    run=_dust_shelf,
    snapshot=lambda state: {"shelves": list(state)},
    item_options={"shelf": lambda state: [(name, name) for name in state]},
)
SHELF_SPEC = dataclasses.replace(
    get_app("todo"), name="shelf", app=SHELF_APP, starting_state=("top", "bottom"),
    tools_by_name={SHELF_TOOL.name: SHELF_TOOL}, state_from_snapshot=lambda snapshot: tuple(snapshot["shelves"]),
)


def shelf_record(shelf: object) -> dict[str, object]:
    return {
        "id": "shelf-001",
        "request": "dust the top shelf",
        "category": "complete_single",
        "expected_outcome": "done",
        "expected_calls": [{"tool": "dust_shelf", "args": {"shelf": shelf}}],
        "expected_pending": None,
        "expected_ask_for": [],
    }


@pytest.mark.parametrize(("shelf", "error", "teacher_error"), [
    ("middle", "no shelf 'middle' in STARTING_STATE", "shelf 'middle' is not in STARTING_STATE"),
    (3, "shelf must be a string, got 3", "must be a non-empty string shelf name"),
])
def test_validation_checks_custom_item_kind_values(shelf, error, teacher_error):
    dataset = {"reference_date": "2026-12-28", "requests": [shelf_record("top")]}
    assert validate_dataset(dataset, app=SHELF_SPEC)[1][0].expected_calls[0].args == {"shelf": "top"}
    assert teacher_validate_record(shelf_record("top"), app=SHELF_SPEC) == []

    dataset["requests"] = [shelf_record(shelf)]
    with pytest.raises(ValueError, match=error):
        validate_dataset(dataset, app=SHELF_SPEC)
    assert teacher_validate_record(shelf_record(shelf), app=SHELF_SPEC) == [
        f"expected_calls[0].args.shelf: {teacher_error}"
    ]
