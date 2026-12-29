from datetime import date

import pytest

from musdk.apps.todo import STARTING_STATE, Task, TodoState
from musdk.apps.todo.query import answer_query

MONDAY = date(2027, 1, 4)
FRIDAY = date(2027, 1, 1)


def ask(request, state=STARTING_STATE, today=MONDAY):
    return answer_query(request, state, today)


def test_today_shows_only_open_tasks_due_today():
    answer = ask("what do I have planned today")

    assert "buy milk" in answer and "2027-01-04" in answer
    assert "call the dentist" not in answer
    assert "pay rent" not in answer and "book a haircut" not in answer


def test_tomorrow_shows_open_tasks_due_tomorrow():
    answer = ask("what do I have due tomorrow")

    assert "call the dentist" in answer and "2027-01-05" in answer
    assert "buy milk" not in answer


def test_specific_iso_date_filters_tasks():
    answer = ask("what do I have on 2027-01-05")

    assert "call the dentist" in answer
    assert "buy milk" not in answer


def test_specific_weekday_with_no_due_tasks_says_nothing_is_due():
    answer = ask("what is due on Friday")

    assert answer == "Nothing is due on Friday (2027-01-08)."


def test_this_week_includes_both_upcoming_due_tasks():
    answer = ask("what do I have planned this week")

    assert "buy milk" in answer and "call the dentist" in answer
    assert "2027-01-04 to 2027-01-10" in answer


def test_next_week_uses_the_following_monday_to_sunday():
    answer = ask("what do I have next week", today=FRIDAY)

    assert "buy milk" in answer and "call the dentist" in answer
    assert "2027-01-04 to 2027-01-10" in answer


def test_next_week_empty_when_no_tasks_fall_in_range():
    assert ask("what do I have planned next week") == "Nothing is due next week (2027-01-11 to 2027-01-17)."


def test_weekday_query_filters_to_that_day():
    state = TodoState((
        Task(1, "buy milk", due=date(2027, 1, 8)),
        Task(2, "call the dentist", due=date(2027, 1, 5)),
    ))

    answer = ask("show tasks due on friday", state=state)

    assert "buy milk" in answer and "call the dentist" not in answer


def test_ambiguous_date_asks_for_clarification():
    answer = ask("what do I have on 03/04")

    assert answer.startswith("Which date do you mean:")
    assert "2027-04-03" in answer and "2027-03-04" in answer


@pytest.mark.parametrize(("request_text", "present", "absent"), [
    ("show open tasks", ["buy milk", "call the dentist", "book a haircut"], ["pay rent"]),
    ("show done tasks", ["pay rent"], ["buy milk", "call the dentist", "book a haircut"]),
    ("show completed tasks", ["pay rent"], ["buy milk", "book a haircut"]),
    ("show all tasks", ["buy milk", "call the dentist", "pay rent", "book a haircut"], []),
])
def test_status_lists_filter_by_done_flag(request_text, present, absent):
    answer = ask(request_text)

    for title in present:
        assert title in answer
    for title in absent:
        assert title not in answer


def test_status_lists_show_status_and_due_information():
    assert "pay rent (done)" in ask("show done tasks")
    assert "book a haircut (no due date)" in ask("show open tasks")
    assert "buy milk (due 2027-01-04)" in ask("show open tasks")


def test_completed_today_reports_that_completion_dates_are_not_tracked():
    answer = ask("what did I finish today")

    assert "not tracked" in answer
    assert "pay rent (done)" in answer


def test_completed_today_handles_empty_done_list():
    answer = ask("what did I complete today", state=TodoState((Task(1, "buy milk"),)))

    assert "not tracked" in answer
    assert "No tasks are done." in answer


def test_when_is_task_due_uses_exact_or_substring_title_match():
    assert "buy milk is due on 2027-01-04" in ask("when is buy milk due")
    assert "buy milk is due on 2027-01-04" in ask("when is milk due")
    assert "call the dentist is due on 2027-01-05" in ask("when is the dentist due")


def test_when_is_task_without_due_date_says_so():
    assert ask("when is pay rent due") == "pay rent has no due date."


def test_when_is_unknown_task_reports_no_match():
    assert ask("when is buy bread due") == "No task matches 'buy bread'."


def test_when_is_ambiguous_substring_asks_for_clarification():
    state = TodoState((Task(1, "buy milk"), Task(2, "buy oat milk")))

    answer = ask("when is milk due", state=state)

    assert answer == "Which task do you mean: buy milk (id 1); buy oat milk (id 2)?"


def test_when_is_exact_title_wins_over_longer_substring_match():
    state = TodoState((Task(1, "buy milk"), Task(2, "buy milk and bread", due=date(2027, 1, 8))))

    assert ask("when is buy milk due", state=state) == "buy milk has no due date."


def test_when_is_duplicate_exact_title_asks_for_clarification():
    state = TodoState((Task(1, "buy milk"), Task(2, "buy milk")))

    answer = ask("when is buy milk due", state=state)

    assert answer == "Which task do you mean: buy milk (id 1); buy milk (id 2)?"


def test_anything_about_matches_title_substring():
    answer = ask("do I have anything about milk")

    assert "buy milk" in answer and "2027-01-04" in answer
    assert "pay rent" not in answer


def test_anything_about_includes_done_tasks_with_status():
    answer = ask("do I have anything about rent")

    assert "pay rent (done)" in answer


def test_anything_about_no_match_reports_empty():
    assert ask("do I have anything about taxes") == "No tasks about 'taxes'."


@pytest.mark.parametrize(("request_text", "expected_start"), [
    ("how many open tasks", "You have 3 open tasks."),
    ("how many done tasks", "You have 1 done task."),
    ("how many tasks", "You have 4 tasks (3 open, 1 done)."),
    ("how many open tasks today", "You have 1 open task due today (2027-01-04)."),
    ("how many tasks due tomorrow", "You have 1 open task due tomorrow (2027-01-05)."),
])
def test_counts(request_text, expected_start):
    assert ask(request_text) == expected_start


def test_count_on_empty_state():
    assert ask("how many open tasks", state=TodoState()) == "You have no open tasks."
    assert ask("how many tasks", state=TodoState()) == "You have no tasks."


def test_empty_results_for_lists_and_dates():
    empty = TodoState()
    assert ask("show open tasks", state=empty) == "No open tasks."
    assert ask("show done tasks", state=empty) == "No done tasks."
    assert ask("show all tasks", state=empty) == "No tasks."
    assert ask("what do I have planned today", state=empty) == "Nothing is due today (2027-01-04)."


def test_queries_never_mutate_state():
    before = STARTING_STATE.snapshot()
    for request in (
        "what do I have planned today",
        "show open tasks",
        "when is buy milk due",
        "do I have anything about milk",
        "how many open tasks",
    ):
        ask(request)
    assert STARTING_STATE.snapshot() == before


@pytest.mark.parametrize("request_text", [
    "",
    "hello",
    "add buy milk",
    "complete task 1",
    "delete task 2",
    "rename pay rent to rent",
    "what is the weather today",
    "show me how to add a task",
    "what did I add today",
    "tell me a joke",
])
def test_unsupported_or_command_requests_return_none(request_text):
    assert ask(request_text) is None
