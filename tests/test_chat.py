from dataclasses import replace
from datetime import date

import pytest

from musdk.apps import table, todo
from musdk.runtime import chat
from musdk.runtime.agent import Call, Result

TODAY = date(2026, 12, 26)
MILK = todo.TodoState((todo.Task(1, "buy milk"),))
TWO = todo.TodoState((todo.Task(1, "buy milk"), todo.Task(2, "call the dentist")))


class FixedAgent:
    app = todo.APP

    def __init__(self, result):
        self.result = result
        self.runs = 0

    def run(self, request, state, today):
        self.runs += 1
        return self.result


class SequenceAgent:
    app = todo.APP

    def __init__(self, results):
        self.results = list(results)
        self.requests = []

    def run(self, request, state, today):
        self.requests.append((request, state))
        return self.results.pop(0)


def ask(pending, ask_for=()):
    return FixedAgent(Result("ask", MILK, [], ask_for=list(ask_for), pending=pending))


def test_unsure_delete_changes_nothing_until_confirmed():
    agent = ask(Call("delete_task", {"task": 1}, 0.4))

    session, answer = chat.send(agent, chat.Session(MILK), "remove milk", TODAY)

    assert session.state == MILK and session.can_confirm
    assert "delete task (task: buy milk)" in answer
    confirmed, _ = chat.confirm(todo.APP, session)
    assert confirmed.state.tasks == () and confirmed.pending is None


def test_cancel_leaves_the_state_as_it_was():
    session = chat.Session(MILK, pending=Call("delete_task", {"task": 1}, 0.4))

    cancelled, _ = chat.cancel(session)

    assert cancelled == chat.Session(MILK)


def test_missing_date_is_asked_then_confirmed():
    agent = ask(Call("set_due_date", {"task": 1}, 0.9), ["due"])
    session, _ = chat.send(agent, chat.Session(MILK), "set a date for milk", TODAY)

    session, _ = chat.send(agent, session, "tomorrow", TODAY)
    assert session.can_confirm
    assert chat.confirm(todo.APP, session)[0].state.tasks[0].due == date(2026, 12, 27)


def test_unread_answer_starts_a_new_request_instead_of_asking_forever():
    first = Result("ask", MILK, [], ask_for=["due"], pending=Call("set_due_date", {"task": 1}, 0.9))
    second = Result("decline", MILK, [], reason="the app cannot do this")
    agent = SequenceAgent([first, second])
    session, _ = chat.send(agent, chat.Session(MILK), "set a date for milk", TODAY)

    after, answer = chat.send(agent, session, "book a flight to Rome", TODAY)

    assert after == chat.Session(MILK)
    assert agent.requests[-1][0] == "book a flight to Rome"
    assert "Starting a new request." in answer
    assert "cannot do this" in answer


def test_cancel_word_drops_a_missing_value_question():
    agent = ask(Call("set_due_date", {"task": 1}, 0.9), ["due"])
    session, _ = chat.send(agent, chat.Session(MILK), "set a date for milk", TODAY)

    after, answer = chat.send(agent, session, "cancel", TODAY)

    assert after == chat.Session(MILK) and "Cancelled" in answer


def test_missing_task_is_read_from_its_title():
    agent = ask(Call("complete_task", {}, 0.9), ["task"])
    session, _ = chat.send(agent, chat.Session(MILK), "tick it", TODAY)

    session, _ = chat.send(agent, session, "Buy Milk", TODAY)

    assert session.pending.args == {"task": 1}


def test_app_refusal_is_reported_and_clears_the_pending_call():
    session = chat.Session(MILK, pending=Call("reopen_task", {"task": 1}, 0.4))

    after, answer = chat.confirm(todo.APP, session)

    assert after == chat.Session(MILK) and "refused" in answer


def test_stuck_result_offers_nothing_to_confirm():
    call = Call("complete_task", {"task": 1}, 0.9)
    agent = FixedAgent(Result("stuck", MILK, [], reason="the loop repeats a call", pending=call))

    session, answer = chat.send(agent, chat.Session(MILK), "tick milk", TODAY)

    assert not session.can_confirm and "repeats" in answer


def test_missing_done_task_is_read_from_its_title():
    state = todo.TodoState((todo.Task(1, "pay rent", is_done=True),))
    agent = FixedAgent(Result("ask", state, [], ask_for=["task"], pending=Call("reopen_task", {}, 0.9)))
    session, _ = chat.send(agent, chat.Session(state), "reopen it", TODAY)

    session, _ = chat.send(agent, session, "pay rent", TODAY)

    assert session.pending.args == {"task": 1}


def test_duplicate_titles_stay_unread_from_chat():
    state = todo.TodoState((todo.Task(1, "buy milk"), todo.Task(2, "buy milk")))
    agent = FixedAgent(Result("ask", state, [], ask_for=["task"], pending=Call("complete_task", {}, 0.9)))
    session, _ = chat.send(agent, chat.Session(state), "tick it", TODAY)

    session, answer = chat.send(agent, session, "buy milk", TODAY)

    assert session.missing == ("task",) and "could not read" in answer


def test_confirm_resumes_remaining_step_of_two_step_request():
    after_delete = todo.run(TWO, "delete_task", {"task": 1})
    final = todo.run(after_delete, "complete_task", {"task": 2})
    first = Result("ask", TWO, [], reason="not sure enough for this risk",
                   pending=Call("delete_task", {"task": 1}, 0.7))
    second = Result("done", final, [Call("complete_task", {"task": 2}, 0.9)])
    agent = SequenceAgent([first, second])

    session, _ = chat.send(agent, chat.Session(TWO), "delete buy milk; complete call the dentist", TODAY)
    confirmed, reply = chat.confirm(todo.APP, session)

    assert confirmed.state == final
    assert confirmed.pending is None
    assert "delete task (task: buy milk)" in reply
    assert "complete task (task: call the dentist)" in reply
    assert agent.requests[1] == ("delete buy milk; complete call the dentist", after_delete)


def test_confirm_single_step_does_not_rerun_agent():
    agent = FixedAgent(Result("ask", TWO, [], reason="not sure enough for this risk",
                              pending=Call("delete_task", {"task": 1}, 0.7)))
    session, _ = chat.send(agent, chat.Session(TWO), "delete buy milk", TODAY)
    confirmed, reply = chat.confirm(todo.APP, session)

    assert agent.runs == 1
    assert confirmed.state == todo.run(TWO, "delete_task", {"task": 1})
    assert confirmed.pending is None and "delete task (task: buy milk)" in reply


def test_cancel_after_two_step_ask_drops_resume_context():
    pending = Result("ask", TWO, [], reason="not sure enough for this risk",
                     pending=Call("delete_task", {"task": 1}, 0.7))
    agent = SequenceAgent([pending])
    session, _ = chat.send(agent, chat.Session(TWO), "delete buy milk; complete call the dentist", TODAY)

    cancelled, _ = chat.cancel(session)

    assert cancelled == chat.Session(TWO)
    assert chat.confirm(todo.APP, cancelled)[1] == "There is nothing to confirm."
    assert len(agent.requests) == 1


def test_confirm_stops_when_resume_repeats_a_completed_call():
    after_complete = todo.run(TWO, "complete_task", {"task": 1})
    expected = todo.run(after_complete, "delete_task", {"task": 2})
    completed = Result("ask", after_complete, [Call("complete_task", {"task": 1}, 0.9)],
                       reason="not sure enough for this risk",
                       pending=Call("delete_task", {"task": 2}, 0.7))
    repeated = Result("done", todo.TodoState(()), [
        Call("complete_task", {"task": 1}, 0.9),
        Call("add_task", {"title": "sneaky"}, 0.9),
    ])
    agent = SequenceAgent([completed, repeated])

    session, _ = chat.send(agent, chat.Session(TWO), "complete buy milk and delete call the dentist", TODAY)
    confirmed, reply = chat.confirm(todo.APP, session)

    assert confirmed.state == expected
    assert confirmed.pending is None and "sneaky" not in reply


def test_query_request_answers_without_running_agent():
    agent = FixedAgent(Result("done", MILK, []))

    session, answer = chat.send(agent, chat.Session(MILK), "show open tasks", TODAY)

    assert agent.runs == 0
    assert session == chat.Session(MILK)
    assert answer == "Open tasks: buy milk (no due date)."


def test_mutation_request_still_runs_agent():
    after = todo.run(MILK, "add_task", {"title": "call mom"})
    agent = FixedAgent(Result("done", after, [Call("add_task", {"title": "call mom"}, 0.9)]))

    session, answer = chat.send(agent, chat.Session(MILK), "add call mom", TODAY)

    assert agent.runs == 1
    assert session.state == after
    assert "add task (title: call mom)" in answer


def test_query_while_answer_is_unread_drops_pending_and_answers():
    agent = FixedAgent(Result("ask", MILK, [], ask_for=["due"],
                              pending=Call("set_due_date", {"task": 1}, 0.9)))
    session, _ = chat.send(agent, chat.Session(MILK), "set a date for milk", TODAY)

    after, answer = chat.send(agent, session, "show open tasks", TODAY)

    assert after == chat.Session(MILK)
    assert after.missing == ()
    assert "Starting a new request." in answer
    assert "Open tasks" in answer


def test_query_drops_unconfirmed_pending_call_without_running_agent():
    agent = FixedAgent(Result("done", MILK, []))
    session = chat.Session(MILK, pending=Call("delete_task", {"task": 1}, 0.4))

    after, answer = chat.send(agent, session, "show open tasks", TODAY)

    assert agent.runs == 0
    assert after == chat.Session(MILK)
    assert answer.startswith("Dropped the unconfirmed action.")
    assert "Open tasks: buy milk (no due date)." in answer
    assert chat.confirm(todo.APP, after)[1] == "There is nothing to confirm."


def test_table_app_skips_todo_query_and_runs_agent():
    class TableAgent:
        app = table.APP

        def __init__(self):
            self.runs = 0

        def run(self, request, state, today):
            self.runs += 1
            return Result("done", state, [])

    agent = TableAgent()

    session, answer = chat.send(agent, chat.Session(table.STARTING_STATE), "show open tasks", TODAY)

    assert agent.runs == 1
    assert session == chat.Session(table.STARTING_STATE)
    assert answer == "Nothing to do."


# --- confirm resumes without running calls twice (H17) ---


class CountingApp:
    """A todo App whose run counts every call, to prove no call is applied twice."""

    def __init__(self):
        self.runs = []
        self.app = replace(todo.APP, run=self._run)

    def _run(self, state, tool, args):
        self.runs.append((tool, dict(args)))
        return todo.run(state, tool, args)


class RunningAgent:
    """An agent that really applies its calls through app.run, like Agent does."""

    def __init__(self, app, pending_first, steps_after):
        self.app = app
        self.pending_first = pending_first
        self.steps_after = steps_after
        self.requests = 0

    def run(self, request, state, today):
        self.requests += 1
        if self.requests == 1:
            return Result("ask", state, [], reason="not sure enough for this risk", pending=self.pending_first)
        calls = []
        for tool, args in self.steps_after:
            state = self.app.run(state, tool, args)
            calls.append(Call(tool, args, 0.9))
        return Result("done", state, calls)


def test_confirm_runs_each_resumed_call_once_and_reports_all():
    counting = CountingApp()
    app = counting.app
    three = todo.TodoState((todo.Task(1, "a"), todo.Task(2, "b"), todo.Task(3, "c")))
    agent = RunningAgent(app, Call("delete_task", {"task": 1}, 0.7),
                         [("complete_task", {"task": 2}), ("rename_task", {"task": 3, "title": "cc"})])
    session, _ = chat.send(agent, chat.Session(three), "delete a; complete b; rename c to cc", TODAY)
    assert session.resume

    confirmed, reply = chat.confirm(agent, session)

    assert [tool for tool, _ in counting.runs] == ["delete_task", "complete_task", "rename_task"]
    assert confirmed.state.tasks[0].is_done and confirmed.state.tasks[1].title == "cc"
    assert reply.count("Done:") == 3 and "complete task (task: b)" in reply
    assert [call.tool for call in confirmed.last_applied] == ["delete_task", "complete_task", "rename_task"]


# --- reloaded session needs the agent to resume (H22) ---


def test_confirm_of_resuming_session_without_agent_raises_before_applying():
    counting = CountingApp()
    session = chat.Session(TWO, pending=Call("delete_task", {"task": 1}, 0.7), request="delete buy milk; x",
                           today=TODAY, resume=True)

    with pytest.raises(ValueError, match="pass the agent"):
        chat.confirm(counting.app, session)

    assert counting.runs == []


def test_confirm_of_resuming_session_with_agent_resumes():
    after_delete = todo.run(TWO, "delete_task", {"task": 1})
    final = todo.run(after_delete, "complete_task", {"task": 2})
    agent = SequenceAgent([Result("done", final, [Call("complete_task", {"task": 2}, 0.9)])])
    session = chat.Session(TWO, pending=Call("delete_task", {"task": 1}, 0.7), request="r", today=TODAY,
                           resume=True)

    confirmed, _ = chat.confirm(agent, session)

    assert confirmed.state == final


# --- last_applied (M27) ---


def test_send_records_the_calls_it_applied():
    after = todo.run(MILK, "add_task", {"title": "call mom"})
    call = Call("add_task", {"title": "call mom"}, 0.9)
    agent = FixedAgent(Result("done", after, [call]))

    session, _ = chat.send(agent, chat.Session(MILK), "add call mom", TODAY)

    assert session.last_applied == (call,)


def test_confirm_records_the_confirmed_call_and_cancel_clears_it():
    delete = Call("delete_task", {"task": 1}, 0.4)
    session = chat.Session(MILK, pending=delete)

    confirmed, _ = chat.confirm(todo.APP, session)
    cancelled, _ = chat.cancel(session)

    assert confirmed.last_applied == (delete,)
    assert cancelled.last_applied == ()
    assert chat.Session(MILK).last_applied == ()


def test_a_later_turn_does_not_keep_the_previous_last_applied():
    agent = ask(Call("set_due_date", {"task": 1}, 0.9), ["due"])
    session, _ = chat.send(agent, chat.Session(MILK), "set a date", TODAY)
    session = replace(session, last_applied=(Call("add_task", {"title": "x"}, 0.9),))

    after, _ = chat.send(agent, session, "tomorrow", TODAY)

    assert after.last_applied == ()


# --- answers the chat reads (M31) ---


@pytest.mark.parametrize("word", ["yes", "Yes!", "ok", "y", "confirm."])
def test_yes_at_a_confirmation_confirms(word):
    session = chat.Session(MILK, pending=Call("delete_task", {"task": 1}, 0.4))
    agent = FixedAgent(Result("done", MILK, []))

    after, reply = chat.send(agent, session, word, TODAY)

    assert after.state.tasks == () and "Done: delete task" in reply
    assert agent.runs == 0


def test_yes_while_a_value_is_missing_is_the_value():
    agent = ask(Call("rename_task", {"task": 1}, 0.9), ["title"])
    session, _ = chat.send(agent, chat.Session(MILK), "rename milk", TODAY)

    after, _ = chat.send(agent, session, "yes", TODAY)

    assert after.pending.args["title"] == "yes"


@pytest.mark.parametrize("word", ["Cancel.", "cancel!", "  Never mind. "])
def test_cancel_word_ignores_trailing_punctuation(word):
    session = chat.Session(MILK, pending=Call("delete_task", {"task": 1}, 0.4))

    after, reply = chat.send(FixedAgent(Result("done", MILK, [])), session, word, TODAY)

    assert after == chat.Session(MILK) and "Cancelled" in reply


class RowAgent:
    app = table.APP

    def __init__(self, pending, ask_for):
        self.result = Result("ask", table.STARTING_STATE, [], ask_for=ask_for, pending=pending)

    def run(self, request, state, today):
        return self.result


@pytest.mark.parametrize("answer", ["2", "row 2", "Row 2: Ben, designer, Lyon", "Ben, designer, Lyon"])
def test_item_question_is_answered_by_id_short_label_or_title(answer):
    agent = RowAgent(Call("delete_row", {}, 0.9), ["row"])
    session, _ = chat.send(agent, chat.Session(table.STARTING_STATE), "delete a row", TODAY)

    after, _ = chat.send(agent, session, answer, TODAY)

    assert after.pending.args == {"row": 2} and after.can_confirm


def test_item_question_with_unknown_id_is_not_read():
    agent = RowAgent(Call("delete_row", {}, 0.9), ["row"])
    session, _ = chat.send(agent, chat.Session(table.STARTING_STATE), "delete a row", TODAY)

    _, reply = chat.send(agent, session, "99", TODAY)

    assert "Starting a new request." in reply


def test_missing_text_the_app_refuses_is_asked_again():
    pending = Call("rename_column", {"old": "name"}, 0.9)
    agent = RowAgent(pending, ["new"])
    session, _ = chat.send(agent, chat.Session(table.STARTING_STATE), "rename name", TODAY)

    after, reply = chat.send(agent, session, "role", TODAY)

    assert after.missing == ("new",) and after.pending == pending
    assert "already exists" in reply and "What should the new be?" in reply


def test_missing_text_the_app_accepts_goes_to_confirmation():
    agent = RowAgent(Call("rename_column", {"old": "name"}, 0.9), ["new"])
    session, _ = chat.send(agent, chat.Session(table.STARTING_STATE), "rename name", TODAY)

    after, _ = chat.send(agent, session, "person", TODAY)

    assert after.can_confirm and after.pending.args["new"] == "person"


def test_refusal_check_propagates_unexpected_app_crash():
    def broken_run(state, tool, args):
        raise RuntimeError("database connection lost")

    broken_app = replace(todo.APP, run=broken_run)

    class BrokenAgent:
        app = broken_app

        def run(self, request, state, today):
            return Result("ask", MILK, [], ask_for=["title"], pending=Call("rename_task", {"task": 1}, 0.9))

    agent = BrokenAgent()
    session, _ = chat.send(agent, chat.Session(MILK), "rename milk", TODAY)

    with pytest.raises(RuntimeError, match="database connection lost"):
        chat.send(agent, session, "oat milk", TODAY)


def test_refusal_check_ignores_value_error_and_proceeds_to_confirmation():
    def flaky_run(state, tool, args):
        raise ValueError("unexpected format")

    flaky_app = replace(todo.APP, run=flaky_run)

    class FlakyAgent:
        app = flaky_app

        def run(self, request, state, today):
            return Result("ask", MILK, [], ask_for=["title"], pending=Call("rename_task", {"task": 1}, 0.9))

    agent = FlakyAgent()
    session, _ = chat.send(agent, chat.Session(MILK), "rename milk", TODAY)

    after, _ = chat.send(agent, session, "oat milk", TODAY)

    assert after.can_confirm and after.pending.args["title"] == "oat milk"


# --- call keys (M32) ---


def test_call_key_accepts_unhashable_argument_values():
    first = Call("t", {"a": [1, [2]], "b": {"x": {1, 2}}, "c": date(2027, 1, 1)}, 0.9)
    same = Call("t", {"c": date(2027, 1, 1), "b": {"x": {2, 1}}, "a": [1, [2]]}, 0.5)
    other = Call("t", {"a": [1, [3]], "b": {"x": {1, 2}}, "c": date(2027, 1, 1)}, 0.9)

    assert hash(chat._call_key(first)) == hash(chat._call_key(same))
    assert chat._call_key(first) == chat._call_key(same)
    assert chat._call_key(first) != chat._call_key(other)


def test_resume_guard_works_with_list_arguments():
    first = Call("t", {"ids": [1, 2]}, 0.9)
    session = chat.Session(MILK, pending=first, request="r", today=TODAY, resume=True)
    agent = FixedAgent(Result("done", MILK, [first]))
    state, _ = chat._resume(todo.APP, session, agent, MILK, (first,), agent.result, [])

    assert state.state == MILK

WALK = Call("add_task", {"title": "walk the dog", "due": date(2027, 1, 2)}, 0.4)
JANET = Call("add_task", {"title": "date with janet", "due": date(2027, 1, 6)}, 0.4)


def test_whole_plan_is_shown_numbered_and_one_confirm_applies_every_call():
    agent = FixedAgent(Result("ask", MILK, [], reason="not sure enough for this risk", pending=WALK,
                              planned_calls=[WALK, JANET]))

    session, answer = chat.send(
        agent, chat.Session(MILK), "add task walk the dog on saturday and add task date with janet on wednesday",
        TODAY)

    assert session.state == MILK and session.can_confirm and not session.resume
    assert answer == ("Should I run these 2 actions?\n"
                      "1. add task (title: walk the dog, due: 2027-01-02)\n"
                      "2. add task (title: date with janet, due: 2027-01-06)\n"
                      "Confirm or cancel.")
    confirmed, reply = chat.confirm(agent, session)
    assert [task.title for task in confirmed.state.tasks] == ["buy milk", "walk the dog", "date with janet"]
    assert reply.count("Done: ") == 2 and agent.runs == 1


def test_whole_plan_refused_by_the_app_changes_nothing():
    refused = Call("complete_task", {"task": 99}, 0.4)
    session = chat.Session(MILK, pending=WALK, planned_calls=(WALK, refused))

    after, answer = chat.confirm(todo.APP, session)

    assert after == chat.Session(MILK) and "refused" in answer


def test_missing_value_plan_asks_then_confirms_all_and_runs_the_remaining_clause():
    rename = Call("rename_task", {"task": 1}, 0.8)
    tick = Call("complete_task", {"task": 1}, 0.9)
    paused = Result("ask", TWO, [], reason="a required value is missing", ask_for=["title"], pending=rename,
                    planned_calls=[tick], remaining_clauses=("tick off call the dentist",))
    after_plan = todo.run(todo.run(TWO, "complete_task", {"task": 1}), "rename_task", {"task": 1, "title": "milk"})
    final = todo.run(after_plan, "complete_task", {"task": 2})
    rest = Result("done", final, [Call("complete_task", {"task": 2}, 0.9)])
    agent = SequenceAgent([paused, rest])

    session, answer = chat.send(agent, chat.Session(TWO),
                                "tick off buy milk; rename buy milk; tick off call the dentist", TODAY)
    assert answer.endswith("What should the title be?")
    session, answer = chat.send(agent, session, "milk", TODAY)
    assert answer.startswith("Should I run these 2 actions?")
    confirmed, reply = chat.confirm(agent, session)

    assert confirmed.state == final and confirmed.pending is None
    assert agent.requests[1] == ("tick off call the dentist", after_plan)
    assert reply.count("Done: ") == 3


def test_missing_item_answer_accepts_a_small_typo_but_not_an_ambiguous_one():
    agent = ask(Call("complete_task", {}, 0.9), ["task"])
    session, _ = chat.send(agent, chat.Session(TWO), "tick it", TODAY)

    read, _ = chat.send(agent, session, "buy mlik", TODAY)
    assert read.pending.args == {"task": 1}

    twins = todo.TodoState((todo.Task(1, "buy milk"), todo.Task(2, "buy milk")))
    twin_agent = FixedAgent(Result("ask", twins, [], ask_for=["task"], pending=Call("complete_task", {}, 0.9)))
    session, _ = chat.send(twin_agent, chat.Session(twins), "tick it", TODAY)
    unread, answer = chat.send(twin_agent, session, "buy mlik", TODAY)
    assert unread.missing == ("task",) and "could not read" in answer


def test_paused_plan_reads_missing_item_against_state_after_planned_calls():
    silk = todo.TodoState((todo.Task(1, "buy silk"),))
    paused = Result(
        "ask", silk, [], reason="a required value is missing", ask_for=["task"],
        pending=Call("delete_task", {}, 0.9),
        planned_calls=[Call("add_task", {"title": "buy milk"}, 0.9)],
    )
    agent = FixedAgent(paused)
    session, question = chat.send(agent, chat.Session(silk), "add buy milk; delete it", TODAY)
    assert "buy milk" in question

    filled, confirm_prompt = chat.send(agent, session, "buy milk", TODAY)
    assert filled.pending.args == {"task": 2}
    assert "delete task (task: buy milk)" in confirm_prompt
    assert "buy silk" not in confirm_prompt


def test_paused_plan_validates_text_answer_against_state_after_planned_calls():
    paused = Result(
        "ask", MILK, [], reason="a required value is missing", ask_for=["title"],
        pending=Call("rename_task", {"task": 2}, 0.8),
        planned_calls=[Call("add_task", {"title": "buy oat milk"}, 0.9)],
    )
    agent = FixedAgent(paused)
    session, question = chat.send(agent, chat.Session(MILK), "add buy oat milk and rename it", TODAY)
    assert question == "What should the title be?"

    filled, confirm_prompt = chat.send(agent, session, "buy soy milk", TODAY)
    assert filled.can_confirm and "could not use" not in confirm_prompt
    assert confirm_prompt.startswith("Should I run these 2 actions?")

    confirmed, reply = chat.confirm(agent, filled)
    assert [task.title for task in confirmed.state.tasks] == ["buy milk", "buy soy milk"]
    assert reply.count("Done: ") == 2


def test_paused_plan_keeps_duplicate_call_when_filled_pending_matches_planned():
    planned = Call("add_task", {"title": "walk dog"}, 0.9)
    paused = Result(
        "ask", MILK, [], reason="a required value is missing", ask_for=["title"],
        pending=Call("add_task", {}, 0.9),
        planned_calls=[planned],
    )
    agent = FixedAgent(paused)
    session, _ = chat.send(agent, chat.Session(MILK), "add walk dog and add another", TODAY)

    filled, confirm_prompt = chat.send(agent, session, "walk dog", TODAY)
    assert chat.plan_calls(filled) == [planned, planned]
    assert confirm_prompt.startswith("Should I run these 2 actions?")

    confirmed, reply = chat.confirm(agent, filled)
    assert [task.title for task in confirmed.state.tasks] == ["buy milk", "walk dog", "walk dog"]
    assert reply.count("Done: ") == 2
