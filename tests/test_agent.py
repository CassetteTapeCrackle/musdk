"""The loop and the compiler, driven by a scripted model so each outcome is reached on purpose."""

import dataclasses
import json
import subprocess
import sys
from datetime import date, datetime
from decimal import Decimal
from types import SimpleNamespace

import pytest

from musdk.apps.todo import APP, STARTING_STATE, Task, TodoState
from musdk.runtime.agent import (
    ALL_DONE,
    CAPABLE_QUESTION,
    DONE_QUESTION,
    NONE_FITS,
    TOOL_QUESTION,
    Agent,
    Settings,
)
from musdk.runtime.compiler import NOT_SPECIFIED
from musdk.runtime.decision import Backend, Decision
from musdk.runtime.reasoning import ReasoningAgent

MONDAY = date(2026, 12, 21)
TODAY = date(2026, 12, 28)
STATE = TodoState((Task(1, "buy milk"), Task(2, "call mum", due=date(2026, 12, 25))))


class ScriptedModel(Backend):
    """Answers by question: script maps a question prefix to the answers for successive askings.

    An answer maps option starts to probabilities ({"add_task": 0.9}); the rest of the mass is spread
    evenly over the other options. A single pair ("add_task", 0.9) is short for a one-entry map.
    Unscripted yes/no questions answer yes; unscripted value questions answer "not specified".
    """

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


def run(request, script, state=STATE):
    return Agent(APP, ScriptedModel(script)).run(request, state, MONDAY)


def test_completes_a_task_in_one_step():
    result = run("tick off buy milk", {TOOL_QUESTION: [("complete_task", 0.9)],
                                      "Which task": [("buy milk", 0.9)]})
    assert result.outcome == "done"
    assert [c.tool for c in result.calls] == ["complete_task"]
    assert result.state.tasks[0].is_done


def test_adds_two_tasks_without_taking_the_same_title_twice():
    script = {TOOL_QUESTION: [("add_task", 0.9), ("add_task", 0.9)],
              "Which words": [('"milk"', 0.9), {'"milk"': 0.6, '"bread"': 0.3}],  # milk is barred
              DONE_QUESTION: [("no", 0.9), ("yes", 0.9)]}
    result = run("add milk and bread", script)
    assert result.outcome == "done"
    assert [t.title for t in result.state.tasks[2:]] == ["milk", "bread"]


def test_optional_due_date_is_set_only_when_confident():
    sure = run("add pay rent on friday", {TOOL_QUESTION: [("add_task", 0.9)], "Which words": [('"pay rent"', 0.9)],
                                          "Which date": [("friday", 0.8)]})
    unsure = run("add pay rent on friday", {TOOL_QUESTION: [("add_task", 0.9)],
                                            "Which words": [('"pay rent"', 0.9)], "Which date": [("friday", 0.6)]})
    assert sure.state.tasks[-1].due == date(2026, 12, 25)
    assert unsure.state.tasks[-1].due is None


def test_asks_for_a_missing_required_value_and_changes_nothing():
    result = run("rename buy milk", {TOOL_QUESTION: [("rename_task", 0.9)], "Which task": [("buy milk", 0.9)]})
    assert (result.outcome, result.ask_for) == ("ask", ["title"])
    assert result.state == STATE


def test_a_date_the_request_does_not_write_is_missing_without_asking_the_model():
    model = ScriptedModel({TOOL_QUESTION: [("set_due_date", 0.9)], "Which task": [("buy milk", 0.9)]})
    result = Agent(APP, model).run("give buy milk a due date", STATE, MONDAY)
    assert result.ask_for == ["due"]
    assert not any(d.question.startswith("Which date") for d in model.trace)


def test_delete_needs_more_confidence_than_add():
    script = {TOOL_QUESTION: [("delete_task", 0.75)], "Which task": [("buy milk", 0.95)]}
    result = run("delete buy milk", script)
    assert (result.outcome, result.reason) == ("ask", "not sure enough for this risk")
    assert result.pending.tool == "delete_task" and result.state == STATE


def test_uncertain_value_is_shown_to_the_user():
    result = run("tick off milk", {TOOL_QUESTION: [("complete_task", 0.9)], "Which task": [("buy milk", 0.4)]})
    assert (result.outcome, result.ask_for) == ("ask", ["task"])


@pytest.mark.parametrize(("script", "reason"), [
    ({CAPABLE_QUESTION: [("no", 0.8)]}, "the app cannot do this"),
    ({TOOL_QUESTION: [(NONE_FITS, 0.9)]}, ""),
])
def test_declines_what_the_app_cannot_do(script, reason):
    result = run("book me a flight to Rome", script)
    assert (result.outcome, result.reason, result.calls) == ("decline", reason, [])


def test_no_clear_tool_is_stuck():
    result = run("do the milk thing", {TOOL_QUESTION: [("complete_task", 0.2)]})  # 8 options: 0.2 vs 0.114
    assert (result.outcome, result.reason) == ("stuck", "no tool clearly wins")


def test_a_rejected_call_is_stuck_and_keeps_the_state():
    done = TodoState((Task(1, "buy milk", is_done=True),))
    result = run("tick off buy milk", {TOOL_QUESTION: [("complete_task", 0.9)], "Which task": [("buy milk", 0.9)]},
                 state=done)
    assert result.outcome == "stuck" and "already done" in result.reason
    assert result.state == done


def test_choosing_no_tool_after_a_call_means_done():
    script = {TOOL_QUESTION: [("complete_task", 0.9), (ALL_DONE, 0.9)], "Which task": [("buy milk", 0.9)],
              DONE_QUESTION: [("no", 0.9)]}
    result = run("tick off buy milk", script)
    assert result.outcome == "done" and len(result.calls) == 1


def test_stops_and_asks_at_the_step_limit():
    script = {TOOL_QUESTION: [("add_task", 0.9)] * 3,
              "Which words": [('"eggs"', 0.9), ('"rice"', 0.9), ('"tea"', 0.9)],
              DONE_QUESTION: [("no", 0.9)] * 3}
    result = run("add eggs, rice, tea and jam", script)
    assert (result.outcome, result.reason, len(result.calls)) == ("ask", "step limit reached", 3)


def test_text_value_options_drop_duplicates_across_quoted_and_phrases():
    from musdk.contract.schema import Arg
    from musdk.runtime.compiler import value_options

    options = value_options(Arg("title", "text"), "rename it to 'milk bought'", None, MONDAY, {})
    labels = [label for label, _ in options]
    assert len(labels) == len(set(labels))
    assert labels.count('"milk bought"') == 1


def test_text_value_options_offer_unquoted_stop_word_titles_and_state_titles():
    from musdk.contract.schema import Arg
    from musdk.runtime.compiler import value_options

    state = TodoState((Task(1, "call the dentist"),))
    options = value_options(Arg("title", "text"), "rename call the dentist to call the plumber",
                            state, MONDAY, {})
    labels = [label for label, _ in options]
    assert '"call the plumber"' in labels
    assert len(labels) == len(set(labels)) <= 63


def test_adds_an_unquoted_title_with_stop_and_action_words():
    script = {TOOL_QUESTION: [("add_task", 0.9)],
              "Which words": [('"call the plumber"', 0.9)],
              "Which date": [("tomorrow", 0.9)]}
    result = run("add call the plumber for tomorrow", script)
    assert result.outcome == "done"
    assert result.state.tasks[-1].title == "call the plumber"
    assert result.state.tasks[-1].due == date(2026, 12, 22)


@pytest.mark.parametrize(("request_text", "answer", "outcome", "due"), [
    ("set buy milk due 03/04",
     {"03/04 (day first": 0.55, "03/04 (month first": 0.4}, "ask", None),
    ("set buy milk due 03/04",
     {"03/04 (day first": 0.9, "03/04 (month first": 0.05}, "done", date(2027, 4, 3)),
    ("set buy milk due next friday",
     {"next friday (coming": 0.55, "next friday (one week later": 0.4}, "ask", None),
    ("set buy milk due next friday",
     {"next friday (coming": 0.9, "next friday (one week later": 0.05}, "done", date(2026, 12, 25)),
])
def test_ambiguous_date_asks_unless_the_model_clearly_picks_one_reading(request_text, answer, outcome, due):
    script = {TOOL_QUESTION: [("set_due_date", 0.9)], "Which task": [("buy milk", 0.9)],
              "Which date": [answer]}
    result = run(request_text, script)
    assert result.outcome == outcome
    if outcome == "ask":
        assert result.ask_for == ["due"]
        assert result.calls == []
    else:
        assert result.calls[0].args["due"] == due


def test_ambiguous_optional_due_date_asks_instead_of_guessing():
    script = {TOOL_QUESTION: [("add_task", 0.9)], "Which words": [('"buy bread"', 0.9)],
              "Which date": [{"next friday (coming": 0.55, "next friday (one week later": 0.4}]}
    result = run("add buy bread due next friday", script)
    assert (result.outcome, result.ask_for) == ("ask", ["due"])
    assert result.state == STATE


@pytest.mark.parametrize(("request_text", "task", "task_id", "answer", "outcome", "due", "labels"), [
    ("set buy milk due next friday", "buy milk", 1,
     {"next friday (coming": 0.55, "next friday (one week later": 0.4},
     "ask", None, ["next friday (coming", "next friday (one week later"]),
    ("set call the dentist due 03/04", "call the dentist", 2,
     {"03/04 (day first": 0.55, "03/04 (month first": 0.4},
     "ask", None, ["03/04 (day first", "03/04 (month first"]),
    ("set buy milk due next friday", "buy milk", 1,
     {"next friday (coming": 0.9, "next friday (one week later": 0.05},
     "done", date(2027, 1, 1), ["next friday (coming", "next friday (one week later"]),
    ("set call the dentist due 03/04", "call the dentist", 2,
     {"03/04 (day first": 0.05, "03/04 (month first": 0.9},
     "done", date(2027, 3, 4), ["03/04 (day first", "03/04 (month first"]),
])
def test_stress_ambiguous_dates_ask_on_close_readings_and_keep_clear_picks(
        request_text, task, task_id, answer, outcome, due, labels):
    model = ScriptedModel({TOOL_QUESTION: [("set_due_date", 0.9)], "Which task": [(task, 0.9)],
                           "Which date": [answer]})
    result = ReasoningAgent(Agent(APP, model), split=True).run(request_text, STARTING_STATE, TODAY)

    assert result.outcome == outcome
    if outcome == "ask":
        assert result.ask_for == ["due"]
        assert result.calls == []
        assert result.state == STARTING_STATE
        assert result.pending.tool == "set_due_date" and result.pending.args == {"task": task_id}
    else:
        assert result.calls[0].args == {"task": task_id, "due": due}
    date_decision = next(decision for decision in model.trace if decision.question.startswith("Which date"))
    assert all(any(option.startswith(label) for option in date_decision.options) for label in labels)


# --- Construction checks, snapshots with dates, rejected calls and the public API -----------------------


def _app_with(**changes):
    return dataclasses.replace(APP, **changes)


def test_agent_rejects_an_app_with_more_tools_than_a_question_can_offer():
    tool = APP.tools[0]
    tools_64 = tuple(dataclasses.replace(tool, name=f"tool_{i}") for i in range(64))
    with pytest.raises(ValueError, match="more than 63"):
        _app_with(tools=tools_64)
    too_many = SimpleNamespace(name=APP.name, description=APP.description, tools=tools_64,
                               run=APP.run, snapshot=APP.snapshot, item_options=APP.item_options,
                               hints=APP.hints)
    with pytest.raises(ValueError, match="at most 63"):
        Agent(too_many, ScriptedModel({}))
    Agent(_app_with(tools=tools_64[:63]), ScriptedModel({}))


def test_snapshot_with_dates_and_decimals_reaches_the_backend_as_plain_data():
    app = _app_with(snapshot=lambda state: {"due": date(2026, 12, 25), "at": datetime(2026, 12, 25, 9, 30),
                                            "total": Decimal("12.50")})
    states = []

    class Recording(ScriptedModel):
        def _choice(self, state, question, options, kind):
            states.append(state)
            return super()._choice(state, question, options, kind)

    model = Recording({TOOL_QUESTION: [("complete_task", 0.9)], "Which task": [("buy milk", 0.9)]})

    result = Agent(app, model).run("tick off buy milk", STATE, MONDAY)

    assert result.outcome == "done"
    assert states
    for state in states:
        json.dumps(state)  # a backend can serialize it as is
        assert state["app_state"] == {"due": "2026-12-25", "at": "2026-12-25T09:30:00", "total": "12.50"}


def test_snapshot_with_an_unserializable_value_fails_with_a_clear_error():
    app = _app_with(snapshot=lambda state: {"handle": object()})
    with pytest.raises(TypeError, match="snapshot"):
        Agent(app, ScriptedModel({})).run("tick off buy milk", STATE, MONDAY)


@pytest.mark.parametrize("error", [ValueError("bad value"), KeyError("task")])
def test_a_value_or_key_error_from_run_is_a_rejected_call_not_a_crash(error):
    def run(state, tool, args):
        raise error

    result = Agent(_app_with(run=run), ScriptedModel({TOOL_QUESTION: [("complete_task", 0.9)],
                                                     "Which task": [("buy milk", 0.9)]})).run(
        "tick off buy milk", STATE, MONDAY)

    assert result.outcome == "stuck" and "rejected" in result.reason
    assert result.pending.tool == "complete_task" and result.calls == [] and result.state == STATE


def test_other_exceptions_from_run_are_bugs_and_propagate():
    def run(state, tool, args):
        raise ZeroDivisionError

    agent = Agent(_app_with(run=run), ScriptedModel({TOOL_QUESTION: [("complete_task", 0.9)],
                                                    "Which task": [("buy milk", 0.9)]}))
    with pytest.raises(ZeroDivisionError):
        agent.run("tick off buy milk", STATE, MONDAY)


def test_partial_act_at_takes_the_other_risks_from_the_defaults():
    settings = Settings(act_at={"edit": 0.9})
    assert settings.act_at == {"add": 0.5, "edit": 0.9, "delete": 0.8}
    assert Settings().act_at == {"add": 0.5, "edit": 0.6, "delete": 0.8}


def test_act_at_above_one_is_allowed_to_force_a_confirmation():
    assert Settings(act_at={"delete": 1.01}).act_at["delete"] == 1.01
    script = {TOOL_QUESTION: [("delete_task", 0.99)], "Which task": [("buy milk", 0.99)]}
    result = Agent(APP, ScriptedModel(script), Settings(act_at={"delete": 1.01})).run(
        "delete buy milk", STATE, MONDAY)
    assert result.outcome == "ask" and result.pending.tool == "delete_task"


@pytest.mark.parametrize(("act_at", "message"), [
    ({"remove": 0.5}, "unknown risks"),
    ({"add": -0.1}, "at least 0"),
    ({"add": float("nan")}, "finite"),
    ({"add": float("inf")}, "finite"),
    ({"add": "0.5"}, "finite number"),
    ({"add": True}, "finite number"),
])
def test_act_at_rejects_unknown_risks_and_bad_thresholds(act_at, message):
    with pytest.raises(ValueError, match=message):
        Settings(act_at=act_at)


def test_public_api_is_importable_from_the_package_root():
    import musdk
    import musdk.runtime

    assert isinstance(musdk.__version__, str) and musdk.__version__
    for name in musdk.__all__:
        assert getattr(musdk, name) is not None, name
    assert musdk.Agent is Agent and musdk.ReasoningAgent is ReasoningAgent
    assert musdk.App.__module__ == "musdk.contract.schema"
    assert musdk.Settings is musdk.runtime.Settings
    for name in musdk.runtime.__all__:
        assert getattr(musdk.runtime, name) is not None, name
    with pytest.raises(AttributeError):
        musdk.no_such_name  # noqa: B018


def test_importing_musdk_loads_no_heavy_modules():
    code = ("import sys, musdk, musdk.runtime; "
            "bad = [m for m in ('torch', 'gradio', 'onnxruntime', 'musdk.backends', 'musdk.runtime.agent') "
            "if m in sys.modules]; assert not bad, bad")
    subprocess.run([sys.executable, "-c", code], check=True)
