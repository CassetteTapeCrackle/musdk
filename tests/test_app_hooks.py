"""The todo and table apps supply the AppSpec hooks with the output the shared code used to build."""

import os
import subprocess
import sys
import warnings
from datetime import date
from pathlib import Path

import pytest

from musdk.apps import table, todo
from musdk.contract.registry import APP_NAMES, get_app, resolve_app
from musdk.contract.schema import App, Arg, Tool
from musdk.runtime.compiler import value_options
from musdk.runtime.reasoning import _pronoun, split_request

MONDAY = date(2027, 1, 4)


def test_registry_keeps_todo_and_table_and_resolves_their_apps():
    assert {"todo", "table"} <= set(APP_NAMES)
    assert resolve_app(None) is get_app("todo")
    assert resolve_app(table.APP) is get_app("table")


def test_unregistered_app_gets_a_spec_with_generic_hooks():
    bare = App("bare", "no hooks", table.TOOLS, table.run, table.TableState.snapshot, table.APP.item_options)
    spec = resolve_app(bare)
    assert spec.app is bare and spec.name == "bare"
    assert spec.answer_query("how many rows?", table.STARTING_STATE, MONDAY) is None
    assert spec.view_state(table.STARTING_STATE)[1][0] == ["row", "row 1: Ada, engineer, Paris"]
    assert spec.teacher_state() == ("STARTING_STATE:", "null")


def test_bare_app_named_like_a_registered_app_resolves_to_the_registered_spec():
    twin = App("table", "copy", table.TOOLS, table.run, table.TableState.snapshot, table.APP.item_options)
    assert resolve_app(twin) is get_app("table")


def test_todo_teacher_state_lists_each_task_with_due_date_and_status():
    assert get_app("todo").teacher_state() == (
        "STARTING_STATE (task id, title, due date, status):",
        ("1. buy milk (due: 2027-01-04, status: open)\n"
        "2. call the dentist (due: 2027-01-05, status: open)\n"
        "3. pay rent (due: none, status: done)\n"
        "4. book a haircut (due: none, status: open)"),
    )


def test_table_teacher_state_lists_columns_then_rows():
    assert get_app("table").teacher_state(table.STARTING_STATE) == (
        "STARTING_STATE (columns, then rows as row id and cell values):",
        ("columns: name, role, city\nrows:\n"
        "row 1: Ada, engineer, Paris\nrow 2: Ben, designer, Lyon\nrow 3: Cleo, manager, Nice"),
    )


def test_view_state_gives_ui_tables_for_todo_and_table():
    headers, rows = get_app("todo").view_state(todo.STARTING_STATE)
    assert headers == ["Task", "Due", "Done"]
    assert rows[0] == ["buy milk", "2027-01-04", "no"] and rows[2] == ["pay rent", "", "yes"]
    assert get_app("table").view_state(table.STARTING_STATE) == (
        ["name", "role", "city"],
        [["Ada", "engineer", "Paris"], ["Ben", "designer", "Lyon"], ["Cleo", "manager", "Nice"]],
    )


def test_answer_query_is_todo_only():
    assert get_app("todo").answer_query("how many tasks do I have?", todo.STARTING_STATE, MONDAY) == (
        "You have 4 tasks (3 open, 1 done).")
    assert get_app("table").answer_query("how many tasks do I have?", table.STARTING_STATE, MONDAY) is None


def test_todo_action_words_split_only_for_the_todo_app():
    request = "add milk and buy bread"
    assert split_request(request) == ["add milk", "buy bread"]
    assert split_request(request, todo.APP) == ["add milk", "buy bread"]
    assert split_request(request, table.APP) == [request]


def test_todo_value_options_offer_done_task_titles_without_their_status():
    options = value_options(Arg("title", "text"), "rename pay the rent to 'pay rent'", None, MONDAY,
                            todo.APP.item_options, todo.APP.hints)
    done = todo.TodoState((todo.Task(1, "call the bank", is_done=True),))
    known = value_options(Arg("title", "text"), "remind me call the bank", done, MONDAY,
                          todo.APP.item_options, todo.APP.hints)
    assert '"pay rent"' in [label for label, _ in options]
    assert '"call the bank"' in [label for label, _ in known]


PLUGIN = """
from musdk.apps import table
from musdk.contract.registry import AppSpec, register_app
from musdk.contract.schema import App

APP = App("sheet", "a plugin app", table.TOOLS, table.run, table.TableState.snapshot, table.APP.item_options)
register_app(AppSpec("sheet", APP, table.STARTING_STATE, table.TOOLS_BY_NAME, table.state_from_snapshot))
"""


def test_an_app_module_named_in_the_environment_is_registered_in_a_fresh_process(tmp_path):
    (tmp_path / "sheet_plugin.py").write_text(PLUGIN, encoding="utf-8")
    root = Path(__file__).resolve().parents[1]
    env = {**os.environ, "MUSDK_APPS": "sheet_plugin",
           "PYTHONPATH": os.pathsep.join([str(tmp_path), str(root)])}
    code = ("from musdk import cli, eval\n"
            "from musdk.contract.registry import get_app\n"
            "assert 'sheet' in eval.APP_NAMES\n"
            "assert get_app('sheet').app.description == 'a plugin app'\n"
            "raise SystemExit(cli.main(['apps']))")
    completed = subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True,
                               check=False)
    assert completed.returncode == 0, completed.stderr
    assert "sheet" in completed.stdout


def test_table_does_not_inherit_todo_pronoun_lookahead_but_todo_still_rewrites_it():
    assert _pronoun("row", table.APP.hints.pronoun_follow_words).search("set that due friday") is None
    assert _pronoun("row", table.APP.hints.pronoun_follow_words).search("set that done") is None
    todo_follow = todo.APP.hints.pronoun_follow_words
    assert _pronoun("task", todo_follow).search("set that due friday") is not None
    assert _pronoun("task", todo_follow).search("mark that done") is not None
    assert _pronoun("row", ()).search("move that to the top") is not None


def _app(tools=table.TOOLS, item_options=None):
    options = table.APP.item_options if item_options is None else item_options
    return App("probe", "probe", tuple(tools), table.run, table.TableState.snapshot, options)


def test_arg_rejects_an_unknown_value_type_at_construction():
    with pytest.raises(ValueError, match="value_type"):
        Arg("count", "text", value_type="float")
    assert Arg("count", "text", value_type="int").value_type == "int"


def test_app_rejects_duplicate_tool_names():
    tool = Tool("ping", "ping", "add", ())
    with pytest.raises(ValueError, match="duplicate tool names: ping"):
        _app((tool, tool))


def test_app_rejects_more_than_63_tools_and_accepts_63():
    tools = [Tool(f"tool_{i}", "t", "add", ()) for i in range(64)]
    with pytest.raises(ValueError, match="64 options"):
        _app(tools)
    assert len(_app(tools[:63]).tools) == 63


def test_app_rejects_an_arg_kind_missing_from_item_options():
    tool = Tool("pin", "pin", "edit", (Arg("note", "note"),))
    with pytest.raises(ValueError, match="kind 'note'"):
        _app((tool,))
    assert _app((tool,), {"note": lambda state: []}).tools == (tool,)


def test_value_options_rejects_an_unknown_kind_with_a_value_error():
    with pytest.raises(ValueError, match="kind 'note'"):
        value_options(Arg("note", "note"), "pin it", None, MONDAY, {})


def test_value_options_warns_when_it_truncates_more_than_63_items():
    items = [(f"item {i}", i) for i in range(70)]
    with pytest.warns(UserWarning, match="first 63"):
        options = value_options(Arg("item", "item"), "x", None, MONDAY, {"item": lambda state: items})
    assert len(options) == 63
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert len(value_options(Arg("item", "item"), "x", None, MONDAY, {"item": lambda s: items[:63]})) == 63
