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


# --- snapshot through the app (H21) ---


class _PlainState:
    """A state with no snapshot method: the app describes it."""

    def __init__(self, items):
        self.items = tuple(items)


def _plain_spec() -> AppSpec:
    tools = (Tool("add_item", "Add an item.", "add", (Arg("title", "text"),)),)
    app = App(
        name="plain", description="Plain items.", tools=tools,
        run=lambda state, tool, args: state,
        snapshot=lambda state: {"items": list(state.items)},
        item_options={},
    )
    return AppSpec("plain", app, _PlainState(()), {tool.name: tool for tool in tools},
                   lambda snapshot: _PlainState(snapshot["items"]))


def test_save_uses_the_app_snapshot_when_state_has_no_snapshot_method(tmp_path):
    spec = _plain_spec()
    path = tmp_path / "plain.json"
    session = Session(_PlainState(["a", "b"]), pending=Call("add_item", {"title": "c"}, 0.8))

    save_session(path, session, "plain", spec)
    loaded = load_session(path, spec)

    assert loaded.state.items == ("a", "b")
    assert json.loads(path.read_text(encoding="utf-8"))["state"] == {"items": ["a", "b"]}


def test_save_finds_a_registered_app_by_name_without_a_spec(tmp_path):
    path = tmp_path / "todo.json"
    state = todo.run(todo.STARTING_STATE, "add_task", {"title": "x"})

    save_session(path, Session(state), "todo")

    assert load_session(path, get_app("todo")).state == state


# --- a session that cannot be read back is refused at save (M15) ---


def test_save_refuses_an_int_item_id_the_app_declares_as_str(tmp_path):
    tools = (Tool("pick", "Pick one.", "edit", (Arg("note", "note"),)),)
    app = App("notes", "Notes.", tools, lambda state, tool, args: state, lambda state: {},
              {"note": lambda state: []})
    spec = AppSpec("notes", app, None, {tool.name: tool for tool in tools}, lambda snapshot: object())
    path = tmp_path / "notes.json"

    with pytest.raises(SessionStoreError, match="note must be a string"):
        save_session(path, Session(_PlainState(()), pending=Call("pick", {"note": 4}, 0.8)), "notes", spec)

    assert not path.exists()


def test_save_refuses_a_completed_call_of_the_wrong_type(tmp_path):
    path = tmp_path / "bad.json"
    session = Session(todo.STARTING_STATE, completed=(Call("complete_task", {"task": "one"}, 0.9),))

    with pytest.raises(SessionStoreError, match=r"completed\[0\]"):
        save_session(path, session, "todo")


def test_save_refuses_an_unknown_value_type_and_load_reports_it(tmp_path):
    bad_arg = Arg("note", "note")
    object.__setattr__(bad_arg, "value_type", "float")
    tools = (Tool("pick", "Pick one.", "edit", (bad_arg,)),)
    app = App("notes", "Notes.", tools, lambda state, tool, args: state, lambda state: {},
              {"note": lambda state: []})
    spec = AppSpec("notes", app, None, {tool.name: tool for tool in tools}, lambda snapshot: object())
    path = tmp_path / "notes.json"

    with pytest.raises(SessionStoreError, match="unknown value_type"):
        save_session(path, Session(_PlainState(()), pending=Call("pick", {"note": 4}, 0.8)), "notes", spec)
    path.write_text(json.dumps({
        "version": 1, "app": "notes", "state": {}, "missing": [], "request": "", "today": None,
        "resume": False, "completed": [],
        "pending": {"tool": "pick", "args": {"note": 4}, "confidence": 0.8},
    }), encoding="utf-8")
    with pytest.raises(SessionStoreError, match="unknown value_type"):
        load_session(path, spec)


# --- bad files (M30, L-36) ---


def _saved_payload(tmp_path, session=None):
    path = tmp_path / "session.json"
    save_session(path, session or Session(todo.STARTING_STATE, pending=Call("rename_task", {"task": 1}, 0.6),
                                          missing=("title",)), "todo")
    return path, json.loads(path.read_text(encoding="utf-8"))


def test_load_rejects_a_file_that_is_not_utf8(tmp_path):
    path = tmp_path / "session.json"
    path.write_bytes(b"\xff\xfe{\x80")

    with pytest.raises(SessionStoreError, match="UTF-8"):
        load_session(path, get_app("todo"))


@pytest.mark.parametrize("version", [1.0, True, "1"])
def test_load_rejects_a_version_that_is_not_the_integer_one(tmp_path, version):
    path, payload = _saved_payload(tmp_path)
    payload["version"] = version
    path.write_text(json.dumps(payload), encoding="utf-8")

    with pytest.raises(SessionStoreError, match="version"):
        load_session(path, get_app("todo"))


@pytest.mark.parametrize("confidence", [-0.1, 1.5, True, "high", float("nan"), float("inf")])
def test_load_rejects_a_confidence_outside_zero_to_one(tmp_path, confidence):
    path, payload = _saved_payload(tmp_path)
    payload["pending"]["confidence"] = confidence
    path.write_text(json.dumps(payload), encoding="utf-8")

    with pytest.raises(SessionStoreError, match="confidence"):
        load_session(path, get_app("todo"))


def test_load_accepts_confidence_at_the_bounds(tmp_path):
    path, payload = _saved_payload(tmp_path)
    for value in (0, 1):
        payload["pending"]["confidence"] = value
        path.write_text(json.dumps(payload), encoding="utf-8")
        assert load_session(path, get_app("todo")).pending.confidence == value


def test_load_rejects_a_missing_name_the_pending_call_already_has(tmp_path):
    path, payload = _saved_payload(tmp_path)
    payload["missing"] = ["task"]
    path.write_text(json.dumps(payload), encoding="utf-8")

    with pytest.raises(SessionStoreError, match="already has"):
        load_session(path, get_app("todo"))


@pytest.mark.parametrize("error", [AttributeError("x"), RuntimeError("x"), TypeError("x"), KeyError("x")])
def test_load_wraps_any_failure_of_state_from_snapshot(tmp_path, error):
    spec = _plain_spec()

    def broken(snapshot):
        raise error

    spec = AppSpec(spec.name, spec.app, spec.starting_state, spec.tools_by_name, broken)
    path = tmp_path / "plain.json"
    save_session(path, Session(_PlainState(["a"])), "plain", spec)

    with pytest.raises(SessionStoreError, match="invalid app state"):
        load_session(path, spec)

def test_plan_fields_round_trip_and_old_files_without_them_still_load(tmp_path):
    walk = Call("add_task", {"title": "walk the dog", "due": date(2027, 1, 2)}, 0.4)
    session = Session(todo.STARTING_STATE, pending=walk, request="add walk the dog; add task", today=TODAY,
                      planned_calls=(walk, Call("add_task", {"title": "date with janet"}, 0.4)),
                      remaining_clauses=("tick off pay rent",))
    path = tmp_path / "plan.json"

    save_session(path, session, "todo")
    assert load_session(path, get_app("todo")) == session

    payload = json.loads(path.read_text(encoding="utf-8"))
    del payload["planned_calls"], payload["remaining_clauses"]
    path.write_text(json.dumps(payload), encoding="utf-8")
    old = load_session(path, get_app("todo"))
    assert old.planned_calls == () and old.remaining_clauses == ()
