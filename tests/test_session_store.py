import json
from datetime import date

import pytest

from musdk.apps import table, todo
from musdk.contract.registry import AppSpec, get_app
from musdk.contract.schema import App, Arg, Tool, arg_value_type
from musdk.runtime import chat
from musdk.runtime.agent import Call
from musdk.runtime.chat import Session
from musdk.runtime.session_store import SessionStoreError, load_session, save_session

TODAY = date(2026, 12, 26)


def test_todo_session_round_trip_keeps_typed_state_and_calls(tmp_path):
    state = todo.TodoState((
        todo.Task(1, "buy milk", due=date(2027, 1, 4)),
        todo.Task(2, "pay rent", is_done=True),
        todo.Task(3, "call mum"),
    ))
    session = Session(
        state,
        pending=Call("set_due_date", {"task": 3, "due": date(2027, 1, 8)}, 0.85),
        request="set call mum due",
        today=TODAY,
        completed=(Call("add_task", {"title": "call mum", "due": date(2027, 1, 7)}, 0.9),),
    )
    path = tmp_path / "todo_session.json"

    save_session(path, session, "todo")
    loaded = load_session(path, get_app("todo"))

    assert loaded == session
    assert isinstance(loaded.state, todo.TodoState)
    assert loaded.pending is not None and loaded.pending.args["due"] == date(2027, 1, 8)
    assert loaded.completed[0].args["due"] == date(2027, 1, 7)


def test_table_session_round_trip_keeps_rows_and_pending_call(tmp_path):
    state = table.TableState(
        columns=("name", "role"),
        rows=(table.Row(2, ("Ada", "engineer")), table.Row(5, ("Ben", "designer"))),
    )
    session = Session(
        state,
        pending=Call("set_cell", {"row": 5, "column": "role", "value": "lead"}, 0.7),
        request="set ben role to lead",
        today=TODAY,
        completed=(Call("move_row", {"row": 2, "before_row": 5}, 0.95),),
    )
    path = tmp_path / "table_session.json"

    save_session(path, session, "table")
    loaded = load_session(path, get_app("table"))

    assert loaded == session
    assert isinstance(loaded.state, table.TableState)
    assert loaded.state.columns == ("name", "role")
    assert loaded.state.rows == state.rows
    assert loaded.pending == Call("set_cell", {"row": 5, "column": "role", "value": "lead"}, 0.7)


def test_pending_missing_and_resume_fields_round_trip(tmp_path):
    session = Session(
        todo.STARTING_STATE,
        pending=Call("rename_task", {"task": 1}, 0.65),
        missing=("title",),
        request="rename buy milk to milk",
        today=TODAY,
        resume=True,
        completed=(Call("complete_task", {"task": 2}, 0.9),),
    )
    path = tmp_path / "resume.json"

    save_session(path, session, "todo")
    loaded = load_session(path, get_app("todo"))

    assert loaded == session
    assert loaded.pending == session.pending
    assert loaded.missing == ("title",)
    assert loaded.request == "rename buy milk to milk"
    assert loaded.today == TODAY
    assert loaded.resume is True
    assert loaded.completed == session.completed


def test_canceled_session_saves_with_pending_context_cleared(tmp_path):
    session = Session(
        todo.STARTING_STATE,
        pending=Call("delete_task", {}, 0.4),
        missing=("task",),
        request="delete buy milk; finish the report",
        today=TODAY,
        resume=True,
        completed=(Call("complete_task", {"task": 2}, 0.9),),
    )
    canceled, _ = chat.cancel(session)
    path = tmp_path / "canceled.json"

    save_session(path, canceled, "todo")
    loaded = load_session(path, get_app("todo"))

    assert loaded == Session(todo.STARTING_STATE)
    assert loaded.state == session.state
    assert loaded.pending is None
    assert loaded.missing == ()
    assert loaded.request == ""
    assert loaded.today is None
    assert loaded.resume is False
    assert loaded.completed == ()


def test_load_rejects_corrupt_json(tmp_path):
    path = tmp_path / "session.json"
    path.write_text("{not json", encoding="utf-8")

    with pytest.raises(SessionStoreError, match="not valid JSON"):
        load_session(path, get_app("todo"))


def test_load_rejects_unknown_version(tmp_path):
    path = tmp_path / "session.json"
    save_session(path, Session(todo.STARTING_STATE), "todo")
    payload = json.loads(path.read_text(encoding="utf-8"))
    payload["version"] = 2
    path.write_text(json.dumps(payload), encoding="utf-8")

    with pytest.raises(SessionStoreError, match="version"):
        load_session(path, get_app("todo"))


def test_load_rejects_session_for_another_app(tmp_path):
    path = tmp_path / "session.json"
    save_session(path, Session(todo.STARTING_STATE), "todo")

    with pytest.raises(SessionStoreError, match="expected 'table'"):
        load_session(path, get_app("table"))


def test_load_rejects_invalid_state_snapshot(tmp_path):
    path = tmp_path / "session.json"
    save_session(path, Session(todo.STARTING_STATE), "todo")
    payload = json.loads(path.read_text(encoding="utf-8"))
    payload["state"] = {"tasks": [{"id": "one", "title": "buy milk", "due": None, "done": False}]}
    path.write_text(json.dumps(payload), encoding="utf-8")

    with pytest.raises(SessionStoreError, match="invalid app state"):
        load_session(path, get_app("todo"))


def test_load_missing_file_raises_clear_error(tmp_path):
    path = tmp_path / "absent.json"

    with pytest.raises(FileNotFoundError, match="session file not found"):
        load_session(path, get_app("todo"))
    assert not path.exists()


def test_save_is_atomic_and_leaves_no_temp_file(tmp_path):
    path = tmp_path / "nested" / "session.json"
    save_session(path, Session(todo.STARTING_STATE), "todo")
    state = todo.run(todo.STARTING_STATE, "add_task", {"title": "saved later"})

    save_session(path, Session(state), "todo")

    assert load_session(path, get_app("todo")).state == state
    assert [entry.name for entry in path.parent.iterdir()] == ["session.json"]


def test_loaded_todo_session_still_uses_deterministic_query_guard(tmp_path):
    path = tmp_path / "session.json"
    save_session(path, Session(todo.STARTING_STATE), "todo")
    loaded = load_session(path, get_app("todo"))

    class NeverRunsAgent:
        app = todo.APP

        def run(self, request, state, today):
            raise AssertionError("deterministic query should not run the agent")

    after, answer = chat.send(NeverRunsAgent(), loaded, "show open tasks", TODAY)

    assert after == loaded
    assert "Open tasks:" in answer


class _StockState:
    def snapshot(self) -> dict:
        return {}


def _stock_spec() -> AppSpec:
    """A throwaway app whose "bin" and "label" item kinds carry explicit value types."""
    tools = (
        Tool("move_item", "Move an item.", "edit", (
            Arg("bin", "bin", value_type="int"),
            Arg("label", "label", value_type="str"),
            Arg("when", "date", is_required=False),
        )),
    )
    app = App(
        name="stock", description="Stock bins.", tools=tools,
        run=lambda state, tool, args: state, snapshot=_StockState.snapshot,
        item_options={"bin": lambda state: [], "label": lambda state: []},
    )
    return AppSpec("stock", app, _StockState(), {tool.name: tool for tool in tools}, lambda snapshot: _StockState())


def test_custom_item_kinds_round_trip_by_declared_value_type(tmp_path):
    spec = _stock_spec()
    call = Call("move_item", {"bin": 7, "label": "crate", "when": date(2027, 1, 4)}, 0.8)
    path = tmp_path / "stock.json"

    save_session(path, Session(_StockState(), pending=call), "stock")
    loaded = load_session(path, spec)

    assert loaded.pending == call
    assert isinstance(loaded.pending.args["bin"], int)
    assert isinstance(loaded.pending.args["label"], str)
    assert loaded.pending.args["when"] == date(2027, 1, 4)


@pytest.mark.parametrize(("name", "value", "expected"), [
    ("bin", "7", "bin must be an integer"),
    ("bin", True, "bin must be an integer"),
    ("label", 3, "label must be a string"),
    ("when", "tomorrow", "is not an ISO date"),
])
def test_custom_item_kind_with_wrong_value_type_is_rejected(tmp_path, name, value, expected):
    spec = _stock_spec()
    path = tmp_path / "stock.json"
    save_session(path, Session(_StockState(), pending=Call("move_item", {"bin": 7, "label": "crate"}, 0.8)), "stock")
    payload = json.loads(path.read_text(encoding="utf-8"))
    payload["pending"]["args"][name] = value
    path.write_text(json.dumps(payload), encoding="utf-8")

    with pytest.raises(SessionStoreError, match=expected):
        load_session(path, spec)


def test_arg_value_type_rejects_an_unknown_declared_type():
    app = App("x", "x", (), lambda state, tool, args: state, lambda state: {}, {})
    with pytest.raises(ValueError, match="unknown value_type"):
        arg_value_type(app, Arg("note", "note", value_type="integer"))
