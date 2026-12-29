from datetime import date

import pytest

from musdk.apps.todo import STARTING_STATE, TOOLS, Task, TodoState, run, simulate, task_options
from musdk.contract.schema import AppError

FRIDAY = date(2026, 12, 25)
STATE = TodoState((
    Task(1, "buy milk"),
    Task(2, "call mum", due=FRIDAY),
    Task(3, "pay rent", is_done=True),
))


def test_add_task_gets_next_id_and_strips_title():
    new_state = run(STATE, "add_task", {"title": "  book dentist ", "due": FRIDAY})
    assert new_state.tasks[-1] == Task(4, "book dentist", due=FRIDAY)


def test_add_task_to_empty_list_starts_at_id_1():
    assert run(TodoState(), "add_task", {"title": "x"}).tasks == (Task(1, "x"),)


def test_add_task_without_due_date_is_allowed():
    assert run(STATE, "add_task", {"title": "x"}).tasks[-1].due is None


@pytest.mark.parametrize(("tool_name", "args", "expected"), [
    ("complete_task", {"task": 1}, Task(1, "buy milk", is_done=True)),
    ("reopen_task", {"task": 3}, Task(3, "pay rent")),
    ("rename_task", {"task": 1, "title": "buy oat milk"}, Task(1, "buy oat milk")),
    ("set_due_date", {"task": 1, "due": FRIDAY}, Task(1, "buy milk", due=FRIDAY)),
    ("clear_due_date", {"task": 2}, Task(2, "call mum")),
])
def test_edit_tools_change_only_their_task(tool_name, args, expected):
    new_state = run(STATE, tool_name, args)
    assert expected in new_state.tasks
    assert [t for t in new_state.tasks if t.id != expected.id] == [t for t in STATE.tasks if t.id != expected.id]


def test_delete_task_removes_it():
    assert [t.id for t in run(STATE, "delete_task", {"task": 2}).tasks] == [1, 3]


def test_simulate_leaves_the_original_state_untouched():
    before = STATE.snapshot()
    simulate(STATE, "delete_task", {"task": 1})
    assert STATE.snapshot() == before


@pytest.mark.parametrize(("tool_name", "args", "reason"), [
    ("fly_to_moon", {}, "unknown tool"),
    ("add_task", {}, "needs 'title'"),
    ("add_task", {"title": "   "}, "is empty"),
    ("add_task", {"title": "x", "colour": "red"}, "no argument"),
    ("add_task", {"title": "x", "due": "friday"}, "must be date"),
    ("complete_task", {"task": True}, "must be task"),
    ("complete_task", {"task": 99}, "no task with id 99"),
    ("complete_task", {"task": 3}, "already done"),
    ("reopen_task", {"task": 1}, "not done"),
    ("clear_due_date", {"task": 1}, "no due date"),
])
def test_app_rejects_bad_calls(tool_name, args, reason):
    with pytest.raises(AppError, match=reason):
        run(STATE, tool_name, args)


def test_snapshot_is_plain_data():
    assert STATE.snapshot()["tasks"][1] == {"id": 2, "title": "call mum", "due": "2026-12-25", "done": False}


def test_every_tool_has_a_known_risk():
    assert {tool.risk for tool in TOOLS} <= {"add", "edit", "delete"}


def test_task_options_keep_duplicate_titles_distinct_and_show_done():
    state = TodoState((Task(1, "buy milk"), Task(2, "buy milk"), Task(3, "pay rent", is_done=True)))
    assert task_options(state) == [("buy milk (id 1)", 1), ("buy milk (id 2)", 2), ("pay rent (done)", 3)]


def test_starting_state_has_open_done_and_due_tasks():
    assert STARTING_STATE.snapshot()["tasks"] == [
        {"id": 1, "title": "buy milk", "due": "2027-01-04", "done": False},
        {"id": 2, "title": "call the dentist", "due": "2027-01-05", "done": False},
        {"id": 3, "title": "pay rent", "due": None, "done": True},
        {"id": 4, "title": "book a haircut", "due": None, "done": False},
    ]
