import json
import re
import threading
from dataclasses import dataclass
from datetime import date
from pathlib import Path

import pytest

from musdk.apps import table
from musdk.apps.todo import APP, STARTING_STATE, Task, TodoState
from musdk.backends.lexical import LexicalBackend
from musdk.contract.schema import App, AppError, Arg, LanguageHints, Tool
from musdk.eval import ExpectedCall, OracleBackend, RequestRecord
from musdk.resources import PACKAGE_DIR
from musdk.runtime.agent import (
    CAPABLE_QUESTION,
    DONE_QUESTION,
    TOOL_QUESTION,
    Agent,
    Call,
    Result,
    Settings,
)
from musdk.runtime.compiler import NOT_SPECIFIED
from musdk.runtime.decision import Backend, Decision
from musdk.runtime.reasoning import (
    KnownCaseStore,
    ReasoningAgent,
    _action_cues,
    effective_hints,
    split_request,
)

MONDAY = date(2026, 12, 21)
TODAY = date(2026, 12, 28)
STATE = TodoState((Task(1, "buy milk"), Task(2, "call the dentist")))
ROOT = Path(__file__).resolve().parents[1]


def _dataset_request(relative_path, record_id):
    dataset = json.loads((PACKAGE_DIR / relative_path).read_text(encoding="utf-8"))
    return next(item["request"] for item in dataset["requests"] if item["id"] == record_id)


class RecordingAgent:
    def __init__(self, result_factory=None):
        self.requests = []
        self.states = []
        self.result_factory = result_factory

    def run(self, request, state, today):
        self.requests.append(request)
        self.states.append(state)
        if self.result_factory is not None:
            return self.result_factory(request, state, today)
        return Result("decline", state, [], reason="scripted fallback")


class ClauseAgent:
    def __init__(self, handlers):
        self.handlers = handlers
        self.seen = []

    def run(self, request, state, today):
        self.seen.append((request, state))
        return self.handlers[request](state)


def _done_complete(task_id):
    def complete(state):
        new_state = APP.run(state, "complete_task", {"task": task_id})
        return Result("done", new_state, [Call("complete_task", {"task": task_id}, 0.9)])
    return complete


@pytest.mark.parametrize(("request_text", "expected"), [
    ("buy milk and bread", ["buy milk and bread"]),
    ("buy milk.", ["buy milk."]),
    ("add milk; call mum", ["add milk", "call mum"]),
    ("add milk\ncall mum", ["add milk", "call mum"]),
    ("add milk. call mum", ["add milk", "call mum"]),
    ("add milk then call mum", ["add milk", "call mum"]),
    ("add milk and then call mum", ["add milk", "call mum"]),
    ("add milk, then call mum", ["add milk", "call mum"]),
    ("add milk after that call mum", ["add milk", "call mum"]),
    ("Add milk THEN call mum", ["Add milk", "call mum"]),
    ("Tick off buy milk and delete call the dentist",
     ["Tick off buy milk", "delete call the dentist"]),
    ("Add 'buy stamps' due January 5, complete book a haircut, and delete pay rent",
     ["Add 'buy stamps' due January 5", "complete book a haircut", "delete pay rent"]),
    ("Rename buy milk to 'call and delete' and set it due friday",
     ["Rename buy milk to 'call and delete'", "set it due friday"]),
])
def test_split_request_uses_only_explicit_boundaries(request_text, expected):
    assert split_request(request_text) == expected


def test_save_and_lookup_normalize_request_text(tmp_path):
    path = tmp_path / "known.json"
    store = KnownCaseStore(path)
    store.save("  Buy   MILK ", [Call("complete_task", {"task": 1}, 0.9)])

    calls = store.lookup("buy milk")
    assert calls is not None
    assert [(call.tool, call.args) for call in calls] == [("complete_task", {"task": 1})]
    assert store.lookup("buy   milk\n") is not None
    assert store.lookup("call the dentist") is None


def test_store_persists_several_requests_across_instances(tmp_path):
    path = tmp_path / "known.json"
    store = KnownCaseStore(path)
    store.save("buy milk", [Call("complete_task", {"task": 1}, 0.9)])
    store.save("call the dentist", [Call("complete_task", {"task": 2}, 0.9)])

    reloaded = KnownCaseStore(path)
    assert reloaded.lookup("buy milk") is not None
    assert reloaded.lookup("call the dentist") is not None


def test_missing_store_file_is_empty(tmp_path):
    path = tmp_path / "missing.json"
    store = KnownCaseStore(path)
    assert store.lookup("buy milk") is None
    assert not path.exists()


@pytest.mark.parametrize("content", [
    "{not json",
    "[]",
    '{"buy milk": "not a list"}',
    '{"buy milk": [{"tool": "complete_task"}]}',
])
def test_corrupt_store_file_reports_value_error(tmp_path, content):
    path = tmp_path / "known.json"
    path.write_text(content, encoding="utf-8")
    with pytest.raises(ValueError):
        KnownCaseStore(path)


def test_corruption_after_loading_reports_value_error(tmp_path):
    path = tmp_path / "known.json"
    store = KnownCaseStore(path)
    path.write_text("{bad", encoding="utf-8")
    with pytest.raises(ValueError):
        store.lookup("buy milk")


def test_known_case_hit_skips_underlying_agent_and_leaves_input_state_unchanged(tmp_path):
    store = KnownCaseStore(tmp_path / "known.json")
    store.save("buy milk", [Call("complete_task", {"task": 1}, 0.9)])
    underlying = RecordingAgent()
    before = STATE.snapshot()

    result = ReasoningAgent(underlying, known_cases=store).run("  BUY   milk ", STATE, MONDAY)

    assert result.outcome == "done"
    assert result.reason == "known case"
    assert [(call.tool, call.args) for call in result.calls] == [("complete_task", {"task": 1})]
    assert result.state.tasks[0].is_done
    assert underlying.requests == []
    assert STATE.snapshot() == before


def test_known_case_replay_rehydrates_dates(tmp_path):
    store = KnownCaseStore(tmp_path / "known.json")
    request = "add pay rent due 2027-01-06"
    store.save(request, [Call("add_task", {"title": "pay rent", "due": date(2027, 1, 6)}, 0.9)])
    underlying = RecordingAgent()

    result = ReasoningAgent(underlying, known_cases=store).run(request, STARTING_STATE, MONDAY)

    assert result.outcome == "done" and result.reason == "known case"
    assert result.state.tasks[-1].title == "pay rent"
    assert result.state.tasks[-1].due == date(2027, 1, 6)
    assert underlying.requests == []


def test_known_case_miss_falls_through_to_underlying_agent(tmp_path):
    store = KnownCaseStore(tmp_path / "known.json")
    store.save("buy milk", [Call("complete_task", {"task": 1}, 0.9)])
    underlying = RecordingAgent(lambda request, state, today: Result("stuck", state, [], reason="fallback"))

    result = ReasoningAgent(underlying, known_cases=store).run("call the dentist", STATE, MONDAY)

    assert (result.outcome, result.reason) == ("stuck", "fallback")
    assert underlying.requests == ["call the dentist"]


def test_rejected_known_case_falls_through_with_original_state(tmp_path):
    store = KnownCaseStore(tmp_path / "known.json")
    store.save("buy milk", [
        Call("complete_task", {"task": 1}, 0.9),
        Call("complete_task", {"task": 99}, 0.9),
    ])
    underlying = RecordingAgent(lambda request, state, today: Result("decline", state, [], reason="fallback"))

    result = ReasoningAgent(underlying, known_cases=store).run("buy milk", STATE, MONDAY)

    assert (result.outcome, result.reason) == ("decline", "fallback")
    assert underlying.requests == ["buy milk"]
    assert underlying.states == [STATE]
    assert not STATE.tasks[0].is_done


def test_known_case_is_not_saved_automatically_and_save_solved_skips_unaccepted(tmp_path):
    path = tmp_path / "known.json"
    store = KnownCaseStore(path)
    done = Result("done", APP.run(STATE, "complete_task", {"task": 1}),
                  [Call("complete_task", {"task": 1}, 0.9)])
    underlying = RecordingAgent(lambda request, state, today: done)
    reasoning = ReasoningAgent(underlying, known_cases=store)

    assert reasoning.run("buy milk", STATE, MONDAY) is done
    assert store.lookup("buy milk") is None

    ask = Result("ask", STATE, [], reason="missing", ask_for=["title"])
    reasoning.save_solved("rename buy milk", ask)
    assert store.lookup("rename buy milk") is None

    reasoning.save_solved("buy milk", done)
    saved = store.lookup("  BUY   MILK ")
    assert saved is not None
    assert [(call.tool, call.args) for call in saved] == [("complete_task", {"task": 1})]


def test_compound_request_saves_all_calls_as_one_known_case(tmp_path):
    store = KnownCaseStore(tmp_path / "known.json")
    underlying = ClauseAgent({
        "tick off buy milk": _done_complete(1),
        "tick off call the dentist": _done_complete(2),
    })
    reasoning = ReasoningAgent(underlying, known_cases=store)
    request = "tick off buy milk; tick off call the dentist"

    result = reasoning.run(request, STATE, MONDAY)
    reasoning.save_solved(request, result)
    result_again = ReasoningAgent(RecordingAgent(), known_cases=store).run(request, STATE, MONDAY)

    assert result_again.reason == "known case"
    assert [call.args for call in result_again.calls] == [{"task": 1}, {"task": 2}]
    assert all(task.is_done for task in result_again.state.tasks)


def test_split_runs_clauses_in_order_on_updated_state_and_accumulates_calls():
    underlying = ClauseAgent({
        "tick off buy milk": _done_complete(1),
        "tick off call the dentist": _done_complete(2),
    })

    result = ReasoningAgent(underlying).run("tick off buy milk; tick off call the dentist", STATE, MONDAY)

    assert result.outcome == "done" and result.reason == "split"
    assert [call.args for call in result.calls] == [{"task": 1}, {"task": 2}]
    assert all(task.is_done for task in result.state.tasks)
    assert [request for request, _ in underlying.seen] == ["tick off buy milk", "tick off call the dentist"]
    assert underlying.seen[1][1].tasks[0].is_done


@pytest.mark.parametrize(("outcome", "reason", "ask_for", "pending"), [
    ("decline", "the app cannot do this", [], None),
    ("stuck", "the app rejected the call", [], Call("delete_task", {"task": 1}, 0.8)),
])
def test_partial_split_failure_retries_the_original_request(outcome, reason, ask_for, pending):
    def fail(state):
        return Result(outcome, state, [], reason=reason, ask_for=list(ask_for), pending=pending)

    underlying = ClauseAgent({
        "tick off buy milk": _done_complete(1),
        "rename buy milk": fail,
        "tick off buy milk; rename buy milk": lambda state: Result(
            "done", state, [Call("complete_task", {"task": 1}, 0.9)], reason="whole request"),
    })

    result = ReasoningAgent(underlying).run("tick off buy milk; rename buy milk", STATE, MONDAY)

    assert (result.outcome, result.reason) == ("done", "whole request")
    assert [call.args for call in result.calls] == [{"task": 1}]
    assert [request for request, _ in underlying.seen][-1] == "tick off buy milk; rename buy milk"


def test_split_missing_value_pauses_the_plan_without_retrying_the_whole_request():
    pending = Call("rename_task", {"task": 1}, 0.8)
    underlying = ClauseAgent({
        "tick off buy milk": _done_complete(1),
        "rename buy milk": lambda state: Result("ask", state, [], reason="a required value is missing",
                                                ask_for=["title"], pending=pending),
    })

    result = ReasoningAgent(underlying).run(
        "tick off buy milk; rename buy milk; tick off call the dentist", STATE, MONDAY)

    assert (result.outcome, result.ask_for, result.pending) == ("ask", ["title"], pending)
    assert result.calls == [] and result.state == STATE
    assert result.planned_calls == [Call("complete_task", {"task": 1}, 0.9)]
    assert result.remaining_clauses == ("tick off call the dentist",)
    assert [request for request, _ in underlying.seen] == ["tick off buy milk", "rename buy milk"]


@pytest.mark.parametrize("outcome", ["ask", "decline"])
def test_split_fallback_rolls_back_partial_calls_and_state_when_not_done(outcome):
    after_complete = APP.run(STATE, "complete_task", {"task": 1})
    partial = [Call("complete_task", {"task": 1}, 0.9)]
    pending = Call("rename_task", {"task": 1}, 0.8) if outcome == "ask" else None

    def fail(state):
        return Result(outcome, after_complete, partial, reason=outcome,
                      ask_for=["title"] if outcome == "ask" else [], pending=pending)

    underlying = ClauseAgent({
        "tick off buy milk": _done_complete(1),
        "rename buy milk": fail,
        "tick off buy milk; rename buy milk": fail,
    })

    result = ReasoningAgent(underlying).run("tick off buy milk; rename buy milk", STATE, MONDAY)

    assert result.outcome == outcome and result.reason == outcome
    assert result.calls == [] and result.state == STATE
    assert result.pending is pending
    assert result.ask_for == (["title"] if outcome == "ask" else [])


def test_stress_013_split_ask_does_not_commit_earlier_reopen():
    request = _dataset_request("data/todo/stress/requests.json", "stress-013")
    reopened = APP.run(STARTING_STATE, "reopen_task", {"task": 3})
    pending = Call("rename_task", {"task": 3}, 0.8)
    reopen_call = Call("reopen_task", {"task": 3}, 0.9)
    underlying = ClauseAgent({
        "reopen pay rent": _done_reopen(3),
        "rename pay rent": lambda state: Result(
            "ask", state, [], reason="a required value is missing", ask_for=["title"], pending=pending),
        request: lambda state: Result(
            "ask", reopened, [reopen_call], reason="a required value is missing",
            ask_for=["title"], pending=pending),
    })

    result = ReasoningAgent(underlying).run(request, STARTING_STATE, TODAY)

    assert result.outcome == "ask" and result.reason == "a required value is missing"
    assert result.calls == [] and result.state == STARTING_STATE
    assert result.ask_for == ["title"] and result.pending == pending
    assert next(task for task in result.state.tasks if task.id == 3).is_done
    assert result.planned_calls == [Call("reopen_task", {"task": 3}, 0.9)]
    assert result.remaining_clauses == ()
    assert [clause for clause, _ in underlying.seen] == ["reopen pay rent", "rename pay rent"]


@pytest.mark.parametrize(("path", "record_id", "task_id", "first_clause", "restatement"), [
    ("data/todo/dev/requests.json", "dev-032", 1,
     "buy milk doesn't need a due date anymore", "clear it."),
    ("data/todo/dev/requests_wide.json", "devx04-09", 1,
     "buy milk doesn't need a due date anymore", "remove it"),
    ("data/todo/dev/requests_wide.json", "devx02-11", 2,
     "call the dentist no longer needs a deadline", "drop its due date"),
])
def test_split_skips_clear_due_restatement_after_context_first_clear(
        path, record_id, task_id, first_clause, restatement):
    request = _dataset_request(path, record_id)
    assert split_request(request) == [first_clause, restatement]
    rewritten_restatement = ("clear buy milk" if restatement == "clear it." else
                             "remove buy milk" if restatement == "remove it" else
                             "drop call the dentist due date")
    underlying = ClauseAgent({
        first_clause: _done_clear_due(task_id),
        rewritten_restatement: _done_delete(task_id),
    })

    result = ReasoningAgent(underlying).run(request, STARTING_STATE, TODAY)

    assert result.outcome == "done" and result.reason == "split"
    assert [(call.tool, call.args) for call in result.calls] == [("clear_due_date", {"task": task_id})]
    assert [clause for clause, _ in underlying.seen] == [first_clause]
    assert next(task for task in result.state.tasks if task.id == task_id).due is None


def test_split_false_and_unbounded_request_delegate_whole_request():
    for split, request_text in [(False, "tick off buy milk; tick off call the dentist"),
                                (True, "buy milk and bread")]:
        underlying = RecordingAgent()
        result = ReasoningAgent(underlying, split=split).run(request_text, STATE, MONDAY)
        assert result.outcome == "decline"
        assert underlying.requests == [request_text]


def test_reasoning_agent_matches_plain_agent_with_lexical_and_oracle():
    lexical = LexicalBackend()
    request_text = "mark buy milk as done"
    expected = Agent(APP, lexical).run(request_text, STARTING_STATE, MONDAY)
    actual = ReasoningAgent(Agent(APP, lexical), split=False).run(request_text, STARTING_STATE, MONDAY)
    assert (actual.outcome, actual.state, actual.calls, actual.reason) == (
        expected.outcome, expected.state, expected.calls, expected.reason)

    record = RequestRecord(
        "test", "tick off buy milk", "complete_single", "done",
        (ExpectedCall("complete_task", {"task": 1}),), None, (),
    )
    oracle = OracleBackend(record)
    expected = Agent(APP, oracle).run(record.request, STARTING_STATE, MONDAY)
    actual = ReasoningAgent(Agent(APP, oracle), split=False).run(record.request, STARTING_STATE, MONDAY)
    assert (actual.outcome, actual.state, actual.calls, actual.reason) == (
        expected.outcome, expected.state, expected.calls, expected.reason)


def _done_rename(task_id, title):
    def handler(state):
        new_state = APP.run(state, "rename_task", {"task": task_id, "title": title})
        return Result("done", new_state, [Call("rename_task", {"task": task_id, "title": title}, 0.9)])
    return handler


def _done_set_due(task_id, due):
    def handler(state):
        new_state = APP.run(state, "set_due_date", {"task": task_id, "due": due})
        return Result("done", new_state, [Call("set_due_date", {"task": task_id, "due": due}, 0.9)])
    return handler


def _done_reopen(task_id):
    def handler(state):
        new_state = APP.run(state, "reopen_task", {"task": task_id})
        return Result("done", new_state, [Call("reopen_task", {"task": task_id}, 0.9)])
    return handler


def _done_clear_due(task_id):
    def handler(state):
        new_state = APP.run(state, "clear_due_date", {"task": task_id})
        return Result("done", new_state, [Call("clear_due_date", {"task": task_id}, 0.9)])
    return handler


def _done_delete(task_id):
    def handler(state):
        new_state = APP.run(state, "delete_task", {"task": task_id})
        return Result("done", new_state, [Call("delete_task", {"task": task_id}, 0.9)])
    return handler


def test_split_rewrites_pronoun_to_current_task_title_in_dev_style_request():
    request = "Rename book a haircut to haircut appointment and set it due this friday."
    underlying = ClauseAgent({
        "Rename book a haircut to haircut appointment": _done_rename(4, "haircut appointment"),
        "set haircut appointment due this friday.": _done_set_due(4, date(2027, 1, 1)),
    })

    result = ReasoningAgent(underlying).run(request, STARTING_STATE, date(2026, 12, 28))

    assert result.outcome == "done" and result.reason == "split"
    assert [call.tool for call in result.calls] == ["rename_task", "set_due_date"]
    assert [call.args["task"] for call in result.calls] == [4, 4]
    assert [clause for clause, _ in underlying.seen] == [
        "Rename book a haircut to haircut appointment",
        "set haircut appointment due this friday.",
    ]


def test_split_rewrites_pronoun_after_add_task_to_new_title():
    underlying = ClauseAgent({
        "add 'buy stamps'": lambda state: Result(
            "done", APP.run(state, "add_task", {"title": "buy stamps"}),
            [Call("add_task", {"title": "buy stamps"}, 0.9)],
        ),
        "set buy stamps due friday": _done_set_due(3, date(2027, 1, 1)),
    })

    result = ReasoningAgent(underlying).run("add 'buy stamps' then set it due friday", STATE, MONDAY)

    assert result.outcome == "done" and result.reason == "split"
    assert [call.tool for call in result.calls] == ["add_task", "set_due_date"]
    assert [clause for clause, _ in underlying.seen] == ["add 'buy stamps'", "set buy stamps due friday"]


def test_split_skips_pronoun_rewrite_when_referent_task_was_deleted_or_quoted():
    deleted = ClauseAgent({
        "delete buy milk": lambda state: Result(
            "done", APP.run(state, "delete_task", {"task": 1}),
            [Call("delete_task", {"task": 1}, 0.9)],
        ),
        "set it due friday": lambda state: Result("done", state, [], reason="unrewritten"),
    })
    result = ReasoningAgent(deleted).run("delete buy milk; set it due friday", STATE, MONDAY)
    assert result.outcome == "done" and result.reason == "split"
    assert [clause for clause, _ in deleted.seen] == ["delete buy milk", "set it due friday"]

    quoted = ClauseAgent({
        "tick off buy milk": _done_complete(1),
        "add 'set it due friday'": lambda state: Result("done", state, [], reason="literal title"),
    })
    result = ReasoningAgent(quoted).run("tick off buy milk and add 'set it due friday'", STATE, MONDAY)
    assert result.outcome == "done" and result.reason == "split"
    assert [clause for clause, _ in quoted.seen] == ["tick off buy milk", "add 'set it due friday'"]


def test_split_rewrites_extended_pronouns_and_leaves_unrelated_that_alone():
    underlying = RecordingAgent(lambda request, state, today: Result(
        "done", state, [Call("set_due_date", {"task": 1, "due": date(2027, 1, 4)}, 0.9)]))
    request = (
        "tick off buy milk; complete it; reopen them; delete that; rename that task to 'x'; "
        "finish this one; drop the same task; clear its due date; update the previous task"
    )

    result = ReasoningAgent(underlying).run(request, STATE, MONDAY)

    assert result.outcome == "done" and result.reason == "split"
    assert underlying.requests == [
        "tick off buy milk", "complete buy milk", "reopen buy milk", "delete buy milk",
        "rename buy milk to 'x'", "finish buy milk", "drop buy milk",
        "clear buy milk due date", "update buy milk",
    ]


def test_split_does_not_rewrite_that_conjunction_or_quoted_title():
    underlying = RecordingAgent(lambda request, state, today: Result(
        "done", state, [Call("complete_task", {"task": 1}, 0.9)]))
    request = "tick off buy milk; email my boss that I am sick today; rename it to 'set it due friday'"

    result = ReasoningAgent(underlying).run(request, STATE, MONDAY)

    assert result.outcome == "done" and result.reason == "split"
    assert underlying.requests == [
        "tick off buy milk",
        "email my boss that I am sick today",
        "rename buy milk to 'set it due friday'",
    ]


def test_split_context_first_bare_task_skips_reference_clause_and_tracks_renamed_title():
    request = _dataset_request("data/todo/stress/requests.json", "stress-010")
    underlying = ClauseAgent({
        "rename book a haircut to 'trim'": _done_rename(4, "trim"),
        "set trim due 2027-02-04": _done_set_due(4, date(2027, 2, 4)),
    })

    result = ReasoningAgent(underlying).run(request, STARTING_STATE, TODAY)

    assert result.outcome == "done" and result.reason == "split"
    assert [clause for clause, _ in underlying.seen] == [
        "rename book a haircut to 'trim'",
        "set trim due 2027-02-04",
    ]
    assert [(call.tool, call.args) for call in result.calls] == [
        ("rename_task", {"task": 4, "title": "trim"}),
        ("set_due_date", {"task": 4, "due": date(2027, 2, 4)}),
    ]


def test_split_context_first_status_assertion_carries_task_without_calls():
    request = _dataset_request("data/todo/stress/requests.json", "stress-008")
    underlying = ClauseAgent({
        "buy milk needs more time": lambda state: Result("done", state, []),
        "push buy milk to jan 6": _done_set_due(1, date(2027, 1, 6)),
        "mark call the dentist done": _done_complete(2),
    })

    result = ReasoningAgent(underlying).run(request, STARTING_STATE, TODAY)

    assert result.outcome == "done" and result.reason == "split"
    assert [clause for clause, _ in underlying.seen] == [
        "buy milk needs more time",
        "push buy milk to jan 6",
        "mark call the dentist done",
    ]
    assert [call.tool for call in result.calls] == ["set_due_date", "complete_task"]

    fallback_agent = RecordingAgent(lambda request, state, today: Result(
        "ask", state, [], reason="scripted ask", ask_for=["due"]))
    fallback = ReasoningAgent(fallback_agent).run(
        "buy milk needs more time; push it to jan 6", STARTING_STATE, TODAY)
    assert fallback.outcome == "ask"
    assert fallback_agent.requests == [
        "buy milk needs more time", "buy milk needs more time; push it to jan 6",
    ]


def test_split_context_first_done_assertion_skips_completion_restatement_on_stress_and_dev():
    cases = [
        ("data/todo/stress/requests.json", "stress-007", 4, 2),
        ("data/todo/dev/requests.json", "dev-016", 2, None),
    ]
    for path, record_id, done_id, delete_id in cases:
        request = _dataset_request(path, record_id)
        handlers = {}
        for clause in split_request(request):
            if clause in ("book a haircut is sorted", "call the dentist is done now"):
                handlers[clause] = _done_complete(done_id)
        if delete_id is not None:
            handlers["delete call the dentist"] = _done_delete(delete_id)
        underlying = ClauseAgent(handlers)

        result = ReasoningAgent(underlying).run(request, STARTING_STATE, TODAY)

        assert result.outcome == "done" and result.reason == "split"
        assert [clause for clause, _ in underlying.seen] == list(handlers)
        assert [call.tool for call in result.calls] == (
            ["complete_task", "delete_task"] if delete_id is not None else ["complete_task"]
        )
        assert next(task for task in result.state.tasks if task.id == done_id).is_done
        if delete_id is not None:
            assert all(task.id != delete_id for task in result.state.tasks)


def test_split_pronoun_chain_handles_its_and_renamed_title_on_dev_and_stress():
    request = _dataset_request("data/todo/stress/requests.json", "stress-011")
    underlying = ClauseAgent({
        "buy milk is done": _done_complete(1),
        "rename buy milk to 'milk bought'": _done_rename(1, "milk bought"),
        "clear milk bought due date": _done_clear_due(1),
    })

    result = ReasoningAgent(underlying).run(request, STARTING_STATE, TODAY)

    assert result.outcome == "done" and result.reason == "split"
    assert [clause for clause, _ in underlying.seen] == [
        "buy milk is done",
        "rename buy milk to 'milk bought'",
        "clear milk bought due date",
    ]
    assert [call.tool for call in result.calls] == ["complete_task", "rename_task", "clear_due_date"]
    task = next(item for item in result.state.tasks if item.id == 1)
    assert (task.title, task.due, task.is_done) == ("milk bought", None, True)


def test_split_causal_leading_context_is_skipped_and_pronoun_resolves():
    request = _dataset_request("data/todo/stress/requests.json", "stress-030")
    underlying = ClauseAgent({
        "reopen pay rent": _done_reopen(3),
        "set pay rent due tomorrow": _done_set_due(3, date(2026, 12, 29)),
    })

    result = ReasoningAgent(underlying).run(request, STARTING_STATE, TODAY)

    assert result.outcome == "done" and result.reason == "split"
    assert [clause for clause, _ in underlying.seen] == [
        "reopen pay rent",
        "set pay rent due tomorrow",
    ]
    assert [(call.tool, call.args) for call in result.calls] == [
        ("reopen_task", {"task": 3}),
        ("set_due_date", {"task": 3, "due": date(2026, 12, 29)}),
    ]


def test_split_need_to_context_extracts_new_task_title():
    request = _dataset_request("data/todo/stress/requests.json", "stress-028")
    underlying = ClauseAgent({
        "add buy stamps with no due date": lambda state: Result(
            "done", APP.run(state, "add_task", {"title": "buy stamps"}),
            [Call("add_task", {"title": "buy stamps"}, 0.9)],
        ),
    })

    result = ReasoningAgent(underlying).run(request, STARTING_STATE, TODAY)

    assert result.outcome == "done" and result.reason == "split"
    assert [clause for clause, _ in underlying.seen] == ["add buy stamps with no due date"]
    assert result.state.tasks[-1].title == "buy stamps"


def test_split_duplicate_title_reference_uses_task_id_from_previous_call():
    state = TodoState((Task(1, "buy milk"), Task(2, "buy milk"), Task(3, "pay rent")))
    underlying = ClauseAgent({
        "tick off buy milk (id 2)": _done_complete(2),
        "rename buy milk (id 2) to 'milk bought'": _done_rename(2, "milk bought"),
    })

    result = ReasoningAgent(underlying).run(
        "tick off buy milk (id 2); rename it to 'milk bought'", state, MONDAY)

    assert result.outcome == "done" and result.reason == "split"
    assert [clause for clause, _ in underlying.seen] == [
        "tick off buy milk (id 2)",
        "rename buy milk (id 2) to 'milk bought'",
    ]
    assert next(task for task in result.state.tasks if task.id == 1).title == "buy milk"
    assert next(task for task in result.state.tasks if task.id == 2).title == "milk bought"


def test_split_ambiguous_duplicate_context_does_not_guess_and_falls_back():
    state = TodoState((Task(1, "buy milk"), Task(2, "buy milk"), Task(3, "pay rent")))
    underlying = RecordingAgent(lambda request, state, today: Result(
        "ask", state, [], reason="ambiguous task reference", ask_for=["task"]))

    result = ReasoningAgent(underlying).run("buy milk, rename it to 'trim'", state, MONDAY)

    assert result.outcome == "ask" and result.calls == []
    assert underlying.requests == ["buy milk", "buy milk, rename it to 'trim'"]
    assert not any("trim" in request and "it" not in request for request in underlying.requests)


class PlanSearchModel(Backend):
    name = "plansearch"

    def __init__(self, top, *, task_missing=False, done_prob=1.0):
        super().__init__()
        self.top = top
        self.task_missing = task_missing
        self.done_prob = done_prob

    def _choice(self, state, question, options, kind):
        if question == CAPABLE_QUESTION:
            return Decision(question, options, [0.0, 1.0], kind)
        if question == TOOL_QUESTION:
            probs = [0.0] * len(options)
            for name, value in self.top.items():
                index = next(i for i, option in enumerate(options) if option.startswith(f"{name}: "))
                probs[index] = value
            remaining = max(0.0, 1.0 - sum(probs))
            open_indices = [i for i, value in enumerate(probs) if value == 0.0]
            for index in open_indices:
                probs[index] = remaining / len(open_indices)
            return Decision(question, options, probs, kind)
        if question == DONE_QUESTION:
            task = next((item for item in state["app_state"]["tasks"] if item["id"] == 1), None)
            is_done = task is not None and task["done"]
            yes = self.done_prob if is_done else 0.0
            return Decision(question, options, [1.0 - yes, yes], kind)
        if question.startswith("Which task"):
            probs = [0.0] * len(options)
            if self.task_missing:
                probs[-1] = 1.0
            else:
                index = next(i for i, option in enumerate(options) if option == "buy milk")
                probs[index] = 1.0
            return Decision(question, options, probs, kind)
        probs = [1.0 if option == NOT_SPECIFIED else 0.0 for option in options]
        return Decision(question, options, probs, kind)


def _plan_agent(**model_kwargs):
    model = PlanSearchModel({"complete_task": 0.5, "delete_task": 0.45}, **model_kwargs)
    settings = Settings(act_at={"add": 0.5, "edit": 0.4, "delete": 0.3})
    return Agent(APP, model, settings)


def test_search_picks_highest_done_score_plan_and_applies_it():
    result = ReasoningAgent(_plan_agent(), search=True).run("finish the milk thing", STATE, MONDAY)

    assert result.outcome == "done" and result.reason == "search"
    assert [(call.tool, call.args) for call in result.calls] == [("complete_task", {"task": 1})]
    assert result.state.tasks[0].is_done
    assert not STATE.tasks[0].is_done


def test_search_respects_risk_gate_and_leaves_stuck_result_when_blocked():
    model = PlanSearchModel({"complete_task": 0.5, "delete_task": 0.45})
    agent = Agent(APP, model)  # default edit gate is 0.6, above the top tool confidence
    result = ReasoningAgent(agent, search=True).run("finish the milk thing", STATE, MONDAY)

    assert (result.outcome, result.reason) == ("stuck", "no tool clearly wins")
    assert result.calls == [] and result.state == STATE


def test_search_skips_missing_required_args_and_low_done_scores():
    missing_agent = _plan_agent(task_missing=True)
    missing = ReasoningAgent(missing_agent, search=True).run("finish the milk thing", STATE, MONDAY)
    assert (missing.outcome, missing.reason) == ("stuck", "no tool clearly wins")
    assert not any(item.question == DONE_QUESTION for item in missing_agent.backend.trace)

    low_done = ReasoningAgent(_plan_agent(done_prob=0.3), search=True).run(
        "finish the milk thing", STATE, MONDAY)
    assert (low_done.outcome, low_done.reason) == ("stuck", "no tool clearly wins")
    assert low_done.state == STATE


def test_search_defaults_off_and_returns_stuck_directly():
    agent = _plan_agent()
    result = ReasoningAgent(agent).run("finish the milk thing", STATE, MONDAY)
    assert (result.outcome, result.reason) == ("stuck", "no tool clearly wins")
    assert result.calls == []


def test_rejected_call_recovers_with_next_safe_candidate_without_retrying():
    calls = []

    def run(state, tool, args):
        calls.append(tool)
        return APP.run(state, tool, args)

    server = App(APP.name, APP.description, APP.tools, run, APP.snapshot, APP.item_options)
    model = PlanSearchModel({"clear_due_date": 0.5, "complete_task": 0.45})
    settings = Settings(act_at={"add": 0.5, "edit": 0.4, "delete": 0.3})
    agent = Agent(server, model, settings)

    result = ReasoningAgent(agent, app=server, search=True).run("finish the milk thing", STATE, MONDAY)

    assert result.outcome == "done" and result.reason == "search"
    assert [(call.tool, call.args) for call in result.calls] == [("complete_task", {"task": 1})]
    assert result.state.tasks[0].is_done
    assert calls.count("clear_due_date") == 1


def test_rejected_call_keeps_stuck_when_no_safe_alternative_passes():
    model = PlanSearchModel({"clear_due_date": 0.95, "complete_task": 0.02})
    settings = Settings(act_at={"add": 0.5, "edit": 0.4, "delete": 0.3})
    agent = Agent(APP, model, settings)

    result = ReasoningAgent(agent, search=True).run("finish the milk thing", STATE, MONDAY)

    assert result.outcome == "stuck" and "rejected" in result.reason
    assert result.pending is not None and result.pending.tool == "clear_due_date"
    assert result.calls == [] and result.state == STATE


_ARG_QUESTION = re.compile(r"argument `([^`]+)` of `([^`]+)`")


def _pick_option(fragment):
    def pick(state, options):
        return next((label for label in options if fragment in label), NOT_SPECIFIED)
    return pick


def _first_value(state, options):
    return next((label for label in options if label != NOT_SPECIFIED), NOT_SPECIFIED)


def _task_snapshot(state, task_id=1):
    return next(item for item in state["app_state"]["tasks"] if item["id"] == task_id)


class BeamModel(Backend):
    name = "beam"

    def __init__(self, tool_probs, done, arg_choices=None):
        super().__init__()
        self.tool_probs = tool_probs
        self.done = done
        self.arg_choices = arg_choices or {}

    def _choice(self, state, question, options, kind):
        if question == CAPABLE_QUESTION:
            return Decision(question, options, [0.0, 1.0], kind)
        if question == TOOL_QUESTION:
            configured = self.tool_probs(state) if callable(self.tool_probs) else self.tool_probs
            probs = [configured.get(option.split(":", 1)[0], 0.0) for option in options]
            remainder = max(0.0, 1.0 - sum(probs))
            open_indices = [index for index, prob in enumerate(probs) if prob == 0.0]
            if open_indices and remainder:
                for index in open_indices:
                    probs[index] = remainder / len(open_indices)
            return Decision(question, options, probs, kind)
        if question == DONE_QUESTION:
            yes = float(self.done(state))
            return Decision(question, options, [1.0 - yes, yes], kind)
        match = _ARG_QUESTION.search(question)
        assert match is not None, question
        arg_name, tool_name = match.group(1), match.group(2)
        handler = self.arg_choices.get((tool_name, arg_name))
        if handler is None:
            choice = _first_value(state, options)
        elif callable(handler):
            choice = handler(state, options)
        else:
            choice = handler
        probs = [1.0 if option == choice else 0.0 for option in options]
        return Decision(question, options, probs, kind)


def _two_step_model(done_both=1.0):
    def done(state):
        task = _task_snapshot(state)
        due_ready = task["due"] == "2026-12-25"
        if task["done"] and due_ready:
            return done_both
        if due_ready:
            return 0.3
        if task["done"]:
            return 0.2
        return 0.0

    return BeamModel(
        {"complete_task": 0.45, "set_due_date": 0.4},
        done,
        {
            ("complete_task", "task"): _pick_option("buy milk"),
            ("set_due_date", "task"): _pick_option("buy milk"),
            ("set_due_date", "due"): _first_value,
        },
    )


def _two_step_agent(done_both=1.0, edit_at=0.3, done_at=0.5):
    settings = Settings(act_at={"add": 0.5, "edit": edit_at, "delete": 0.8}, done_at=done_at)
    return Agent(APP, _two_step_model(done_both=done_both), settings)


def test_one_step_search_defaults_unchanged_with_explicit_params():
    default = ReasoningAgent(_plan_agent(), search=True)
    explicit = ReasoningAgent(_plan_agent(), search=True, search_depth=1, search_width=3)
    assert (default.search_depth, default.search_width) == (1, 3)

    for reasoning in (default, explicit):
        result = reasoning.run("finish the milk thing", STATE, MONDAY)
        assert (result.outcome, result.reason) == ("done", "search")
        assert [(call.tool, call.args) for call in result.calls] == [("complete_task", {"task": 1})]
        assert result.state.tasks[0].is_done


def test_multistep_search_recovers_two_step_plan_when_no_single_call_suffices():
    request = "finish buy milk due friday"
    one_step = ReasoningAgent(_two_step_agent(), search=True, search_depth=1, search_width=2)
    stuck = one_step.run(request, STATE, MONDAY)
    assert (stuck.outcome, stuck.reason) == ("stuck", "no tool clearly wins")

    result = ReasoningAgent(_two_step_agent(), search=True, search_depth=2, search_width=2).run(
        request, STATE, MONDAY)

    assert result.outcome == "done" and result.reason == "search"
    assert [(call.tool, call.args) for call in result.calls] == [
        ("set_due_date", {"task": 1, "due": date(2026, 12, 25)}),
        ("complete_task", {"task": 1}),
    ]
    assert result.state.tasks[0].is_done and result.state.tasks[0].due == date(2026, 12, 25)
    assert not STATE.tasks[0].is_done and STATE.tasks[0].due is None


def test_multistep_search_applies_risk_gate_and_leaves_stuck_when_blocked():
    request = "finish buy milk due friday"
    blocked = ReasoningAgent(_two_step_agent(edit_at=0.45), search=True,
                             search_depth=2, search_width=2).run(request, STATE, MONDAY)
    assert (blocked.outcome, blocked.reason) == ("stuck", "no tool clearly wins")
    assert blocked.state == STATE and blocked.calls == []

    allowed = ReasoningAgent(_two_step_agent(edit_at=0.3), search=True,
                             search_depth=2, search_width=2).run(request, STATE, MONDAY)
    assert allowed.outcome == "done" and len(allowed.calls) == 2


def test_multistep_search_skips_missing_required_args():
    agent = _plan_agent(task_missing=True)
    result = ReasoningAgent(agent, search=True, search_depth=2, search_width=2).run(
        "finish the milk thing", STATE, MONDAY)

    assert (result.outcome, result.reason) == ("stuck", "no tool clearly wins")
    assert not any(item.question == DONE_QUESTION for item in agent.backend.trace)


def test_search_skips_no_op_call():
    due_state = TodoState((Task(1, "buy milk", due=date(2026, 12, 25)), Task(2, "call the dentist")))

    def done(state):
        return 1.0 if _task_snapshot(state)["due"] is not None else 0.0

    model = BeamModel(
        {"set_due_date": 0.45, "clear_due_date": 0.4},
        done,
        {
            ("set_due_date", "task"): _pick_option("buy milk"),
            ("set_due_date", "due"): _first_value,
            ("clear_due_date", "task"): _pick_option("buy milk"),
        },
    )
    settings = Settings(act_at={"add": 0.5, "edit": 0.3, "delete": 0.8})
    result = ReasoningAgent(Agent(APP, model, settings), search=True,
                            search_depth=1, search_width=2).run("set buy milk due friday", due_state, MONDAY)

    assert (result.outcome, result.reason) == ("stuck", "no tool clearly wins")
    assert result.calls == [] and result.state == due_state


def test_multistep_search_skips_repeated_call():
    def tool_probs(state):
        if not state.get("done_so_far"):
            return {"complete_task": 0.9, "set_due_date": 0.05}
        return {"complete_task": 0.45, "set_due_date": 0.4}

    def done(state):
        tools = [call["tool"] for call in state.get("done_so_far", [])]
        return 1.0 if tools == ["complete_task", "set_due_date"] else 0.0

    model = BeamModel(
        tool_probs,
        done,
        {
            ("complete_task", "task"): _pick_option("buy milk"),
            ("set_due_date", "task"): _pick_option("buy milk"),
            ("set_due_date", "due"): _first_value,
        },
    )
    settings = Settings(act_at={"add": 0.5, "edit": 0.3, "delete": 0.8})
    result = ReasoningAgent(Agent(APP, model, settings), search=True,
                            search_depth=2, search_width=2).run(
        "finish buy milk due friday", STATE, MONDAY)

    assert result.outcome == "done" and result.reason == "search"
    assert [call.tool for call in result.calls] == ["complete_task", "set_due_date"]
    assert result.state.tasks[0].is_done and result.state.tasks[0].due == date(2026, 12, 25)


def test_beam_pruning_keeps_only_top_width_partial_plans():
    @dataclass(frozen=True)
    class TraceState:
        applied: tuple[str, ...] = ()

    tools = (
        Tool("alpha", "Run alpha.", "add", ()),
        Tool("beta", "Run beta.", "add", ()),
        Tool("gamma", "Run gamma.", "add", ()),
    )

    def run(state, tool_name, args):
        if tool_name not in {tool.name for tool in tools} or args:
            raise AppError(f"bad call {tool_name!r}")
        return TraceState((*state.applied, tool_name))

    app = App("trace", "A trace app.", tools, run,
              lambda state: {"applied": list(state.applied)}, {})

    def done(state):
        calls = tuple(item["tool"] for item in state.get("done_so_far", []))
        if calls == ("beta", "gamma", "alpha"):
            return 1.0
        depth_two = {
            ("alpha", "beta"): 0.45,
            ("alpha", "gamma"): 0.44,
            ("beta", "alpha"): 0.43,
            ("gamma", "alpha"): 0.42,
            ("gamma", "beta"): 0.41,
            ("beta", "gamma"): 0.10,
        }
        depth_one = {("alpha",): 0.35, ("beta",): 0.33, ("gamma",): 0.30}
        return depth_two.get(calls, depth_one.get(calls, 0.0))

    def build():
        model = BeamModel({"alpha": 0.35, "beta": 0.33, "gamma": 0.30}, done)
        settings = Settings(act_at={"add": 0.1, "edit": 0.1, "delete": 0.1})
        return Agent(app, model, settings)

    pruned = ReasoningAgent(build(), search=True, search_depth=3, search_width=3).run(
        "run all three", TraceState(), MONDAY)
    assert (pruned.outcome, pruned.reason) == ("stuck", "no tool clearly wins")
    assert pruned.state == TraceState()

    kept = ReasoningAgent(build(), search=True, search_depth=3, search_width=6).run(
        "run all three", TraceState(), MONDAY)
    assert kept.outcome == "done" and kept.reason == "search"
    assert [call.tool for call in kept.calls] == ["beta", "gamma", "alpha"]
    assert kept.state == TraceState(("beta", "gamma", "alpha"))


def test_multistep_final_done_score_must_pass_threshold():
    request = "finish buy milk due friday"
    low = ReasoningAgent(_two_step_agent(done_both=0.45), search=True,
                         search_depth=2, search_width=2).run(request, STATE, MONDAY)
    assert (low.outcome, low.reason) == ("stuck", "no tool clearly wins")
    assert low.state == STATE and low.calls == []

    passed = ReasoningAgent(_two_step_agent(done_both=0.45, done_at=0.4), search=True,
                            search_depth=2, search_width=2).run(request, STATE, MONDAY)
    assert passed.outcome == "done" and passed.reason == "search"
    assert [call.tool for call in passed.calls] == ["set_due_date", "complete_task"]


def test_known_case_fuzzy_hit_requires_enabled_store_and_exact_wins(tmp_path):
    path = tmp_path / "known.json"
    store = KnownCaseStore(path)
    store.save("mark buy milk as done", [Call("complete_task", {"task": 1}, 0.9)])
    store.save("mark buy milk done", [Call("complete_task", {"task": 2}, 0.9)])

    assert store.lookup("mark buy milk done") is not None  # exact on the second entry
    assert store.lookup("mark buy milk as done")[0].args == {"task": 1}
    assert KnownCaseStore(path).lookup("mark buy milk done now") is None

    fuzzy = KnownCaseStore(path, fuzzy=True)
    exact = fuzzy.lookup("mark buy milk as done")
    assert exact is not None and exact[0].args == {"task": 1}
    hit = fuzzy.lookup("mark buy milk done now")
    assert hit is not None and hit[0].args == {"task": 2}


def test_known_case_fuzzy_misses_below_threshold_and_ambiguous_ties(tmp_path):
    path = tmp_path / "known.json"
    store = KnownCaseStore(path, fuzzy=True)
    store.save("mark buy milk as done", [Call("complete_task", {"task": 1}, 0.9)])

    assert store.lookup("add buy stamps") is None

    ambiguous = KnownCaseStore(tmp_path / "ambiguous.json", fuzzy=True)
    ambiguous.save("buy milk now", [Call("complete_task", {"task": 1}, 0.9)])
    ambiguous.save("buy milk soon", [Call("complete_task", {"task": 2}, 0.9)])
    assert ambiguous.lookup("buy milk noon") is None


def test_fuzzy_known_case_still_validates_replay_on_state_copy(tmp_path):
    path = tmp_path / "known.json"
    store = KnownCaseStore(path, fuzzy=True)
    store.save("mark buy milk as done", [Call("complete_task", {"task": 1}, 0.9)])
    done_state = TodoState((Task(1, "buy milk", is_done=True), Task(2, "call the dentist")))
    underlying = RecordingAgent(lambda request, state, today: Result("stuck", state, [], reason="fallback"))

    result = ReasoningAgent(underlying, known_cases=store).run("mark buy milk done", done_state, MONDAY)

    assert (result.outcome, result.reason) == ("stuck", "fallback")
    assert underlying.requests == ["mark buy milk done"]
    assert underlying.states == [done_state]
    assert done_state.tasks[0].is_done


def test_stress_014_fuzzy_known_case_wrong_title_falls_through(tmp_path):
    request = _dataset_request("data/todo/stress/requests.json", "stress-014")
    store = KnownCaseStore(tmp_path / "known.json", fuzzy=True, threshold=0.8)
    store.save("add 'call the plumber' for tomorrow", [
        Call("add_task", {"title": "call the plumber", "due": date(2026, 12, 29)}, 0.9),
    ])
    underlying = RecordingAgent(lambda req, state, today: Result("stuck", state, [], reason="fallback"))

    result = ReasoningAgent(underlying, known_cases=store).run(request, STARTING_STATE, TODAY)

    assert (result.outcome, result.reason) == ("stuck", "fallback")
    assert underlying.requests == [request]
    assert result.state == STARTING_STATE


def test_known_case_rejects_changed_date_and_missing_argument_evidence(tmp_path):
    store = KnownCaseStore(tmp_path / "known.json", fuzzy=True)
    store.save("add 'call the bank' for 2027-01-06", [
        Call("add_task", {"title": "call the bank", "due": date(2027, 1, 6)}, 0.9),
    ])
    underlying = RecordingAgent(lambda request, state, today: Result("decline", state, [], reason="fallback"))

    changed = ReasoningAgent(underlying, known_cases=store).run(
        "add 'call the bank' for 2027-01-07", STARTING_STATE, TODAY)
    assert (changed.outcome, changed.reason) == ("decline", "fallback")
    assert underlying.requests == ["add 'call the bank' for 2027-01-07"]

    stale = KnownCaseStore(tmp_path / "stale.json")
    stale.save("add 'call the bank' for tomorrow", [
        Call("add_task", {"title": "call the bank", "due": date(2027, 1, 6)}, 0.9),
    ])
    miss = ReasoningAgent(underlying, known_cases=stale).run(
        "add 'call the bank' for tomorrow", STARTING_STATE, TODAY)
    assert (miss.outcome, miss.reason) == ("decline", "fallback")
    assert underlying.requests[-1] == "add 'call the bank' for tomorrow"


def test_known_case_rejects_changed_task_id_and_unknown_argument(tmp_path):
    store = KnownCaseStore(tmp_path / "known.json", fuzzy=True)
    store.save("mark buy milk as done", [Call("complete_task", {"task": 2}, 0.9)])
    underlying = RecordingAgent(lambda request, state, today: Result("stuck", state, [], reason="fallback"))

    result = ReasoningAgent(underlying, known_cases=store).run(
        "mark buy milk as done now", STATE, MONDAY)

    assert (result.outcome, result.reason) == ("stuck", "fallback")
    assert underlying.requests == ["mark buy milk as done now"]
    assert not STATE.tasks[0].is_done

    unknown = KnownCaseStore(tmp_path / "unknown.json")
    unknown.save("mark buy milk as done", [
        Call("complete_task", {"task": 1, "owner": "me"}, 0.9),
    ])
    blocked = ReasoningAgent(underlying, known_cases=unknown).run(
        "mark buy milk as done", STATE, MONDAY)
    assert (blocked.outcome, blocked.reason) == ("stuck", "fallback")
    assert underlying.requests[-1] == "mark buy milk as done"
    assert not STATE.tasks[0].is_done


def test_known_case_punctuation_variant_hits_and_exact_keeps_priority(tmp_path):
    store = KnownCaseStore(tmp_path / "known.json", fuzzy=True)
    store.save("add 'call the bank' for tomorrow.", [
        Call("add_task", {"title": "call the bank", "due": date(2026, 12, 29)}, 0.9),
    ])
    underlying = RecordingAgent()

    result = ReasoningAgent(underlying, known_cases=store).run(
        "add 'call the bank' for tomorrow", STARTING_STATE, TODAY)
    assert result.outcome == "done" and result.reason == "known case"
    assert underlying.requests == []

    both = KnownCaseStore(tmp_path / "both.json", fuzzy=True)
    both.save("mark buy milk as done", [Call("complete_task", {"task": 1}, 0.9)])
    both.save("mark buy milk as done now", [Call("complete_task", {"task": 2}, 0.9)])
    exact = ReasoningAgent(RecordingAgent(), known_cases=both).run(
        "mark buy milk as done", STATE, MONDAY)
    assert exact.reason == "known case"
    assert exact.calls[0].args == {"task": 1}
    assert exact.state.tasks[0].is_done and not exact.state.tasks[1].is_done


def test_known_case_rejects_action_mismatch_even_with_same_title_and_date(tmp_path):
    store = KnownCaseStore(tmp_path / "known.json", fuzzy=True)
    store.save("add 'call the bank' for tomorrow", [
        Call("add_task", {"title": "call the bank", "due": date(2026, 12, 29)}, 0.9),
    ])
    underlying = RecordingAgent(lambda request, state, today: Result("stuck", state, [], reason="fallback"))

    result = ReasoningAgent(underlying, known_cases=store).run(
        "delete 'call the bank' for tomorrow", STARTING_STATE, TODAY)

    assert (result.outcome, result.reason) == ("stuck", "fallback")
    assert underlying.requests == ["delete 'call the bank' for tomorrow"]


def test_exact_known_case_stale_state_falls_back_with_original_state(tmp_path):
    store = KnownCaseStore(tmp_path / "known.json")
    store.save("mark buy milk as done", [Call("complete_task", {"task": 1}, 0.9)])
    done_state = TodoState((Task(1, "buy milk", is_done=True), Task(2, "call the dentist")))
    underlying = RecordingAgent(lambda request, state, today: Result("ask", state, [], reason="fallback"))

    result = ReasoningAgent(underlying, known_cases=store).run(
        "mark buy milk as done", done_state, MONDAY)

    assert (result.outcome, result.reason) == ("ask", "fallback")
    assert underlying.requests == ["mark buy milk as done"]
    assert underlying.states == [done_state]
    assert done_state.tasks[0].is_done


class TableClauseAgent:
    app = table.APP

    def __init__(self):
        self.seen = []

    def run(self, request, state, today):
        self.seen.append((request, state))
        if request.startswith("rename column"):
            new_state = table.run(state, "rename_column", {"old": "role", "new": "title"})
            return Result("done", new_state, [Call("rename_column", {"old": "role", "new": "title"}, 0.9)])
        new_state = table.run(state, "delete_row", {"row": 3})
        return Result("done", new_state, [Call("delete_row", {"row": 3}, 0.9)])


def test_table_app_split_runs_clauses_without_task_context():
    underlying = TableClauseAgent()

    result = ReasoningAgent(underlying).run(
        'rename column role to "title"; delete row 3', table.STARTING_STATE, MONDAY)

    assert result.outcome == "done" and result.reason == "split"
    assert [call.tool for call in result.calls] == ["rename_column", "delete_row"]
    assert underlying.seen[0][1] is table.STARTING_STATE
    assert underlying.seen[1][1].columns == ("name", "title", "city")
    assert [row.id for row in result.state.rows] == [1, 2]


def test_known_case_replay_uses_table_app_for_row_and_column_args(tmp_path):
    store = KnownCaseStore(tmp_path / "known.json")
    store.save('rename column role to "title"', [
        Call("rename_column", {"old": "role", "new": "title"}, 0.9),
    ])
    store.save("delete row 2", [Call("delete_row", {"row": 2}, 0.9)])
    underlying = RecordingAgent()

    renamed = ReasoningAgent(underlying, app=table.APP, known_cases=store).run(
        'rename column role to "title"', table.STARTING_STATE, MONDAY)
    deleted = ReasoningAgent(underlying, app=table.APP, known_cases=store).run(
        "delete row 2", table.STARTING_STATE, MONDAY)

    assert renamed.outcome == "done" and renamed.reason == "known case"
    assert renamed.state.columns == ("name", "title", "city")
    assert deleted.outcome == "done" and deleted.reason == "known case"
    assert [row.id for row in deleted.state.rows] == [1, 3]
    assert underlying.requests == []


def test_split_uses_todo_verbs_only_for_the_todo_app():
    request = "complete the report and tick it off"
    assert split_request(request, "table") == [request]
    assert split_request(request, APP) == ["complete the report", "tick it off"]


# --- Side-effect safety: speculative runs work on copies and require copyable pure state --------------


def test_failed_known_case_replay_leaves_mutable_state_unchanged(tmp_path):
    @dataclass
    class MutableState:
        items: list[str]

    def run(state, tool, args):
        if tool == "fail":
            raise AppError("rejected")
        state.items.append(args["item"])
        return state

    app = App(
        "mutable", "app with copyable mutable state",
        (Tool("add", "add", "add", (Arg("item", "text"),)), Tool("fail", "fail", "edit", ())),
        run, lambda state: {"items": list(state.items)}, {},
    )
    store = KnownCaseStore(tmp_path / "known.json")
    store.save("add milk and fail", [Call("add", {"item": "milk"}, 1.0), Call("fail", {}, 1.0)])
    state = MutableState(["bread"])
    underlying = RecordingAgent(lambda req, st, today: Result("decline", st, [], reason="fallback"))

    result = ReasoningAgent(underlying, app=app, known_cases=store).run("add milk and fail", state, MONDAY)

    assert (result.outcome, result.reason) == ("decline", "fallback")
    assert state.items == ["bread"]


def test_failed_search_leaves_mutable_state_unchanged():
    @dataclass
    class MutableState:
        count: int

    def run(state, tool, args):
        state.count += 1
        return state

    app = App("counter", "bumps a counter", (Tool("bump", "add one", "edit", ()),), run,
              lambda state: {"count": state.count}, {})

    class LowDoneModel(Backend):
        name = "low-done"

        def _choice(self, state, question, options, kind):
            if question == CAPABLE_QUESTION:
                return Decision(question, options, [0.0, 1.0], kind)
            if question == DONE_QUESTION:
                return Decision(question, options, [0.9, 0.1], kind)
            return Decision(question, options, [1 / len(options)] * len(options), kind)

    state = MutableState(0)
    agent = Agent(app, LowDoneModel(), Settings(act_at={"edit": 0.0}))
    result = ReasoningAgent(agent, app=app, search=True).run("bump it", state, MONDAY)

    assert result.outcome == "stuck" and result.calls == []
    assert state.count == 0


class _Handle:
    """State that holds a live handle, so copy.deepcopy cannot copy it."""

    def __init__(self, n=0):
        self.n = n
        self.lock = threading.Lock()


def _bump(state, tool=None, args=None):
    new_state = _Handle(state.n + 1)
    new_state.lock = state.lock
    return new_state


def _handle_app():
    return App("handle", "bumps a counter", (Tool("bump", "add one", "edit", ()),), _bump,
               lambda state: {"n": state.n}, {})


def _bump_store(tmp_path):
    store = KnownCaseStore(tmp_path / "known.json")
    store.save("bump it", [Call("bump", {}, 1.0)])
    return store


def test_known_case_replay_on_uncopyable_state_explains_the_contract(tmp_path):
    app = _handle_app()
    reasoning = ReasoningAgent(RecordingAgent(), app=app, known_cases=_bump_store(tmp_path))

    with pytest.raises(TypeError, match=r"copy\.deepcopy.*pure") as error:
        reasoning.run("bump it", _Handle(), MONDAY)
    assert "simulate" not in str(error.value)


class _CoinFlipBackend(Backend):
    """Answers yes to every yes/no question and splits every choice evenly, so no tool clearly wins."""

    name = "coin-flip"

    def _choice(self, state, question, options, kind):
        probs = [0.05, 0.95] if kind == "noul" else [1 / len(options)] * len(options)
        return Decision(question, options, probs, kind)


def test_search_on_uncopyable_state_explains_the_contract():
    app = _handle_app()
    agent = Agent(app, _CoinFlipBackend(), Settings(act_at={"edit": 0.0}))
    reasoning = ReasoningAgent(agent, app=app, search=True)

    with pytest.raises(TypeError, match=r"copy\.deepcopy.*pure") as error:
        reasoning.run("bump it", _Handle(), MONDAY)
    assert "simulate" not in str(error.value)


# --- M11: item_nouns back-references and protecting new-item titles -----------------------------------


def test_pronoun_rewrite_recognizes_item_nouns_in_addition_to_context_kind():
    @dataclass(frozen=True)
    class Bookmark:
        id: int
        title: str

    @dataclass(frozen=True)
    class BookmarkState:
        bookmarks: tuple[Bookmark, ...]

    hints = LanguageHints(
        context_kind="bookmark",
        item_nouns=("bookmark", "link"),
        item_names=lambda st: [(item.title, item.id) for item in st.bookmarks],
    )
    tools = (
        Tool("add_bookmark", "add a bookmark", "add", (Arg("title", "text"),)),
        Tool("delete_bookmark", "delete a bookmark", "delete", (Arg("bookmark", "bookmark"),)),
    )

    def run(st, tool, args):
        if tool == "add_bookmark":
            next_id = max((b.id for b in st.bookmarks), default=0) + 1
            return BookmarkState((*st.bookmarks, Bookmark(next_id, args["title"])))
        return BookmarkState(tuple(b for b in st.bookmarks if b.id != args["bookmark"]))

    app = App("bookmarks", "a bookmark list", tools, run,
              lambda st: {"bookmarks": [b.title for b in st.bookmarks]},
              {"bookmark": lambda st: [(b.title, b.id) for b in st.bookmarks]}, hints=hints)
    state = BookmarkState((Bookmark(1, "python docs"),))
    # First clause returns a call referencing bookmark 1 so context tracks "python docs".
    underlying = RecordingAgent(lambda req, st, today: Result(
        "done", st, [Call("delete_bookmark", {"bookmark": 1}, 0.9)] if req == "check python docs"
        else []))

    result = ReasoningAgent(underlying, app=app).run(
        "check python docs; tag that link; star this link; open the same link; pin the previous link",
        state, MONDAY,
    )

    assert result.outcome == "done" and result.reason == "split"
    assert underlying.requests == [
        "check python docs",
        "tag python docs",
        "star python docs",
        "open python docs",
        "pin python docs",
    ]


def test_pronoun_rewrite_preserves_new_item_titles_and_quoted_strings():
    underlying = RecordingAgent(lambda req, st, today: Result(
        "done", st, [Call("complete_task", {"task": 1}, 0.9)] if req == "tick off buy milk" else []))
    request = (
        "tick off buy milk; add fix its brakes; add a new task check it out; "
        "rename it to fix its brakes; add 'set it due friday'"
    )

    result = ReasoningAgent(underlying).run(request, STATE, MONDAY)

    assert result.outcome == "done" and result.reason == "split"
    assert underlying.requests == [
        "tick off buy milk",
        "add fix its brakes",
        "add a new task check it out",
        "rename buy milk to fix its brakes",
        "add 'set it due friday'",
    ]


def test_pronoun_rewrite_still_rewrites_direct_object_of_add_and_make():
    underlying = RecordingAgent(lambda req, st, today: Result(
        "done", st, [Call("complete_task", {"task": 1}, 0.9)] if req == "tick off buy milk" else []))

    result = ReasoningAgent(underlying).run(
        "tick off buy milk; make it january 9", STATE, MONDAY)

    assert result.outcome == "done" and result.reason == "split"
    assert underlying.requests == ["tick off buy milk", "make buy milk january 9"]


@pytest.mark.parametrize("error", [ValueError("bad value"), KeyError("task")])
def test_value_error_from_a_rejected_call_does_not_crash_search(error):
    def run(state, tool, args):
        if tool == "clear_due_date":
            raise error
        return APP.run(state, tool, args)

    server = App(APP.name, APP.description, APP.tools, run, APP.snapshot, APP.item_options)
    model = PlanSearchModel({"clear_due_date": 0.5, "complete_task": 0.45})
    settings = Settings(act_at={"add": 0.5, "edit": 0.4, "delete": 0.3})

    result = ReasoningAgent(Agent(server, model, settings), app=server, search=True).run(
        "finish the milk thing", STATE, MONDAY)

    assert result.outcome == "done" and result.reason == "search"
    assert [call.tool for call in result.calls] == ["complete_task"]


def test_noun_first_tool_names_cue_on_their_verb():
    tools = (Tool("expense_add", "add an expense", "add", ()), Tool("expense_delete", "delete one", "delete", ()),
             Tool("complete_task", "tick a task off", "edit", ()))
    app = App("expenses", "an expense tracker", tools, lambda state, tool, args: state, lambda state: {}, {})

    assert _action_cues(app, "add an expense for lunch") == {"expense_add"}
    assert _action_cues(app, "delete the expense") == {"expense_delete"}
    assert _action_cues(app, "complete the task") == {"complete_task"}
    assert _action_cues(app, "show my expenses") == set()

WALK_AND_DATE = "add task walk the dog on saturday and add task date with janet on wednesday"
WALK = Call("add_task", {"title": "walk the dog", "due": date(2027, 1, 2)}, 0.4)
JANET = Call("add_task", {"title": "date with janet", "due": date(2027, 1, 6)}, 0.4)


def _unsure(call):
    return lambda state: Result("ask", state, [], reason="not sure enough for this risk", pending=call)


def _done(call):
    return lambda state: Result("done", APP.run(state, call.tool, call.args), [call])


@pytest.mark.parametrize(("first", "second"), [(_unsure, _unsure), (_done, _unsure), (_unsure, _done)])
def test_split_unsure_clauses_build_the_whole_plan_without_committing(first, second):
    underlying = ClauseAgent({
        "add task walk the dog on saturday": first(WALK),
        "add task date with janet on wednesday": second(JANET),
    })

    result = ReasoningAgent(underlying).run(WALK_AND_DATE, STATE, TODAY)

    assert result.outcome == "ask" and result.reason == "not sure enough for this risk"
    assert result.calls == [] and result.state == STATE
    assert result.planned_calls == [WALK, JANET] and result.pending == WALK
    assert [request for request, _ in underlying.seen] == [
        "add task walk the dog on saturday", "add task date with janet on wednesday"]
    assert [task.title for task in underlying.seen[1][1].tasks][-1] == "walk the dog"


def test_split_unsure_clause_the_app_would_refuse_stops_at_that_ask():
    refused = Call("complete_task", {"task": 99}, 0.4)
    underlying = ClauseAgent({
        "tick off buy milk": _done_complete(1),
        "tick off ghost": _unsure(refused),
    })

    result = ReasoningAgent(underlying).run("tick off buy milk; tick off ghost", STATE, MONDAY)

    assert result.outcome == "ask" and result.pending == refused
    assert result.calls == [] and result.state == STATE
    assert result.planned_calls == [Call("complete_task", {"task": 1}, 0.9)]
    assert len(underlying.seen) == 2


def test_table_app_derives_action_words_from_its_tool_names():
    assert table.APP.hints.action_words == ()
    assert split_request("sort rows by city and add row Dana", table.APP) == ["sort rows by city", "add row Dana"]
    assert split_request("add row Dana and sort rows by city", table.APP) == ["add row Dana", "sort rows by city"]


def test_effective_hints_reads_verbs_from_noun_first_tool_names():
    expenses = App(
        name="expenses",
        description="Track expenses.",
        tools=[
            Tool("expense_delete", "Delete an expense.", "delete", (Arg("expense", "text", True),)),
            Tool("expense_create", "Create an expense.", "add", (Arg("expense", "text", True),)),
        ],
        run=lambda state, tool, args: state,
        snapshot=lambda state: "",
        item_options={},
    )
    assert effective_hints(expenses).action_words == ("delete", "create")
