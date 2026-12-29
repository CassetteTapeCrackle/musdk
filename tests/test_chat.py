from datetime import date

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
