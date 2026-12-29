import json
from collections import Counter
from datetime import date

import pytest

from musdk.apps.table import (
    APP,
    STARTING_STATE,
    TOOLS,
    TOOLS_BY_NAME,
    Row,
    TableState,
    column_options,
    row_options,
    run,
    simulate,
)
from musdk.contract.schema import AppError, Arg
from musdk.eval import evaluate_file, validate_dataset
from musdk.resources import RESOURCE_DIRS
from musdk.runtime.agent import TOOL_QUESTION, Agent
from musdk.runtime.compiler import NOT_SPECIFIED, value_options
from musdk.runtime.decision import Backend, Decision

DATASET_PATH = RESOURCE_DIRS["data"] / "table" / "requests.json"

STATE = TableState(
    columns=("name", "role"),
    rows=(Row(1, ("Ada", "engineer")), Row(2, ("Ben", "designer")), Row(3, ("Cleo", "manager"))),
)
WEDNESDAY = date(2026, 12, 23)


def test_rename_column_updates_columns_and_keeps_cells_in_place():
    new_state = run(STATE, "rename_column", {"old": "role", "new": "  title "})
    assert new_state.columns == ("name", "title")
    assert new_state.rows == STATE.rows


def test_set_cell_changes_only_its_cell():
    new_state = run(STATE, "set_cell", {"row": 2, "column": "role", "value": "  lead designer "})
    assert new_state.rows[1] == Row(2, ("Ben", "lead designer"))
    assert new_state.rows[0] == STATE.rows[0] and new_state.rows[2] == STATE.rows[2]


def test_move_row_before_another_and_to_the_end():
    before = run(STATE, "move_row", {"row": 3, "before_row": 1})
    assert [row.id for row in before.rows] == [3, 1, 2]
    at_end = run(STATE, "move_row", {"row": 1})
    assert [row.id for row in at_end.rows] == [2, 3, 1]


def test_delete_row_removes_it():
    assert [row.id for row in run(STATE, "delete_row", {"row": 2}).rows] == [1, 3]


def test_sort_rows_orders_rows_by_column_value():
    sorted_state = run(STATE, "sort_rows", {"column": "role"})
    assert [row.id for row in sorted_state.rows] == [2, 1, 3]
    assert sorted(STATE.rows, key=lambda row: row.values[1]) == list(sorted_state.rows)


def test_add_row_appends_with_empty_other_cells():
    new_state = run(STATE, "add_row", {"value": "  Dora "})
    assert new_state.rows[:-1] == STATE.rows
    assert new_state.rows[-1] == Row(4, ("Dora", ""))


def test_new_tools_declare_their_risks():
    assert TOOLS_BY_NAME["sort_rows"].risk == "edit"
    assert TOOLS_BY_NAME["add_row"].risk == "add"


def test_add_row_rejects_table_without_columns():
    with pytest.raises(AppError, match="no columns"):
        run(TableState(), "add_row", {"value": "Dora"})


def test_sort_rows_and_add_row_leave_original_state_untouched():
    before = STATE.snapshot()
    simulate(STATE, "sort_rows", {"column": "role"})
    simulate(STATE, "add_row", {"value": "Dora"})
    assert STATE.snapshot() == before


def test_simulate_leaves_the_original_state_untouched():
    before = STATE.snapshot()
    simulate(STATE, "delete_row", {"row": 1})
    assert STATE.snapshot() == before
    assert simulate is run


@pytest.mark.parametrize(("tool_name", "args", "reason"), [
    ("clear_table", {}, "unknown tool"),
    ("sort_rows", {}, "needs 'column'"),
    ("sort_rows", {"column": "colour"}, "no column 'colour'"),
    ("sort_rows", {"column": 1}, "must be column"),
    ("sort_rows", {"column": ""}, "is empty"),
    ("add_row", {}, "needs 'value'"),
    ("add_row", {"value": "  "}, "is empty"),
    ("add_row", {"value": 4}, "must be text"),
    ("add_row", {"value": "Dora", "extra": 1}, "no argument"),
    ("rename_column", {}, "needs 'old'"),
    ("rename_column", {"old": "", "new": "x"}, "is empty"),
    ("rename_column", {"old": "role", "new": "name"}, "already exists"),
    ("rename_column", {"old": "colour", "new": "hue"}, "no column 'colour'"),
    ("rename_column", {"old": "role", "new": "   "}, "is empty"),
    ("set_cell", {"row": True, "column": "role", "value": "x"}, "must be row"),
    ("set_cell", {"row": 1, "column": 2, "value": "x"}, "must be column"),
    ("set_cell", {"row": 1, "column": "role", "value": 7}, "must be text"),
    ("set_cell", {"row": 1, "column": "role", "value": "  "}, "is empty"),
    ("set_cell", {"row": 9, "column": "role", "value": "x"}, "no row with id 9"),
    ("set_cell", {"row": 1, "column": "colour", "value": "x"}, "no column 'colour'"),
    ("set_cell", {"row": 1, "column": "role", "value": "x", "extra": 1}, "no argument"),
    ("move_row", {"row": 2, "before_row": 2}, "before itself"),
    ("move_row", {"row": 2, "before_row": 9}, "no row with id 9"),
    ("delete_row", {"row": 9}, "no row with id 9"),
])
def test_app_rejects_bad_calls(tool_name, args, reason):
    with pytest.raises(AppError, match=reason):
        run(STATE, tool_name, args)


def test_snapshot_is_plain_json_data():
    snapshot = STATE.snapshot()
    assert json.loads(json.dumps(snapshot)) == snapshot
    assert snapshot == {
        "columns": ["name", "role"],
        "rows": [
            {"id": 1, "cells": {"name": "Ada", "role": "engineer"}},
            {"id": 2, "cells": {"name": "Ben", "role": "designer"}},
            {"id": 3, "cells": {"name": "Cleo", "role": "manager"}},
        ],
    }


def test_every_tool_has_a_known_risk_and_supported_arg_kinds():
    assert {tool.risk for tool in TOOLS} <= {"add", "edit", "delete"}
    assert {arg.kind for tool in TOOLS for arg in tool.args} <= {"text", "date", "task", "row", "column"}


def test_item_options_label_rows_with_ids_and_columns_with_names():
    assert row_options(STATE) == [
        ("row 1: Ada, engineer", 1),
        ("row 2: Ben, designer", 2),
        ("row 3: Cleo, manager", 3),
    ]
    assert column_options(STATE) == [("name", "name"), ("role", "role")]


def test_starting_state_has_three_columns_and_three_rows():
    snapshot = STARTING_STATE.snapshot()
    assert len(snapshot["columns"]) == 3 and len(snapshot["rows"]) == 3
    assert all(set(row["cells"]) == set(snapshot["columns"]) for row in snapshot["rows"])


class ScriptedModel(Backend):
    name = "scripted"

    def __init__(self, script):
        super().__init__()
        self.script = {prefix: list(answers) for prefix, answers in script.items()}

    def _choice(self, state, question, options, kind):
        answers = next((a for prefix, a in self.script.items() if question.startswith(prefix)), None)
        answer = answers.pop(0) if answers else ("yes" if kind == "noul" else NOT_SPECIFIED, 0.95)
        p_by_start = answer if isinstance(answer, dict) else dict([answer])
        p_by_index = {next(i for i, o in enumerate(options) if o.startswith(start)): p
                      for start, p in p_by_start.items()}
        rest = (1 - sum(p_by_index.values())) / (len(options) - len(p_by_index))
        return Decision(question, options, [p_by_index.get(i, rest) for i in range(len(options))], kind)


def test_agent_asks_row_and_column_questions_without_todo_imports():
    script = {
        TOOL_QUESTION: [("set_cell", 0.95)],
        "Which row": [("row 2", 0.95)],
        "Which column": [("role", 0.95)],
        "Which words": [('"Marseille"', 0.95)],
    }
    result = Agent(APP, ScriptedModel(script)).run(
        'set row 2 role to "Marseille"', STATE, WEDNESDAY
    )
    assert result.outcome == "done"
    assert result.state.rows[1] == Row(2, ("Ben", "Marseille"))


def test_value_options_uses_item_options_for_row_and_column_kinds():
    row_values = value_options(Arg("row", "row"), "", STATE, WEDNESDAY, APP.item_options)
    column_values = value_options(Arg("column", "column"), "", STATE, WEDNESDAY, APP.item_options)
    assert row_values == row_options(STATE)
    assert column_values == column_options(STATE)


def test_table_dataset_validates_and_oracle_reaches_full_task_success():
    dataset = json.loads(DATASET_PATH.read_text(encoding="utf-8"))
    today, records = validate_dataset(dataset, app="table")

    assert today.isoformat() == "2026-12-28"
    assert 12 <= len(records) <= 15
    categories = Counter(record.category for record in records)
    assert set(categories) == {"complete_single", "multi_step", "missing_value", "impossible"}
    single_tools = {
        call.tool for record in records if record.category == "complete_single"
        for call in record.expected_calls
    }
    assert single_tools == {
        "rename_column", "set_cell", "move_row", "delete_row", "sort_rows", "add_row",
    }

    report = evaluate_file(DATASET_PATH, "oracle", app="table")

    assert report["task_successes"] == report["total"] == len(records)
    assert report["task_success_rate"] == 1.0
    assert report["wrong_actions"] == 0
    assert all(record["task_success"] for record in report["records"])
