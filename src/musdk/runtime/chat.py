"""The conversation around the agent: show what it did, ask for what is missing, confirm before acting.

Agent.run takes one request and keeps no memory, so the call it leaves pending is finished here.
A split request the agent is not sure about comes back as a whole plan: the user confirms all its
calls at once. A plan paused for a missing value keeps the calls before it and the clauses after it.
No UI in this module: web.py draws it.
"""

from __future__ import annotations

import copy
import re
from dataclasses import dataclass, field, replace
from datetime import date
from difflib import SequenceMatcher

from musdk.contract.registry import resolve_app
from musdk.contract.schema import App, AppError, Arg
from musdk.runtime.agent import Agent, Call, Result
from musdk.runtime.dates import date_candidates
from musdk.runtime.reasoning import split_request


@dataclass(frozen=True)
class Session:
    state: object  # the app state
    pending: Call | None = None  # the call waiting for a value or a confirmation
    missing: tuple[str, ...] = ()  # arguments of the pending call still to ask for
    request: str = ""  # the request that produced the pending call
    today: date | None = None
    resume: bool = False  # whether the request may have steps after the pending call
    completed: tuple[Call, ...] = ()  # calls already applied for that request
    last_applied: tuple[Call, ...] = field(default=(), compare=False)  # calls applied by the last send or confirm
    planned_calls: tuple[Call, ...] = ()  # calls confirmed together with pending, none applied yet
    remaining_clauses: tuple[str, ...] = ()  # clauses of the request to run after the plan
    agent: object | None = field(default=None, repr=False, compare=False)

    @property
    def can_confirm(self) -> bool:
        return self.pending is not None and not self.missing


_CANCEL_WORDS = frozenset({"cancel", "never mind", "nevermind", "forget it", "stop", "abort", "quit"})
_CONFIRM_WORDS = frozenset({"yes", "y", "ok", "okay", "confirm"})
_FUZZY_ITEM_AT = 0.72  # how close a typed item name must be to an item to read it as that item
_FUZZY_ITEM_MARGIN = 0.12  # and by how much it must beat the next closest item
_LABEL_NOTES = re.compile(r"(?:\s+\([^()]*\))+$")  # trailing notes of an item label: " (id 2) (done)"


def _normal_word(message: str) -> str:
    return message.strip().casefold().rstrip(" .!?,;:")


def send(agent: Agent, session: Session, message: str, today: date) -> tuple[Session, str]:
    """One user message: the value just asked for, a read-only question the app answers itself
    (AppSpec.answer_query), or else a new request for the agent."""
    word = _normal_word(message)
    if word in _CANCEL_WORDS and session.pending is not None:
        return cancel(session)
    if word in _CONFIRM_WORDS and session.can_confirm:
        return confirm(agent, session)
    prefix = ""
    if session.missing:
        target_state = _state_after_planned(agent.app, session)
        value, status = _read_value(agent.app, _find_arg(agent.app, session.pending.tool, session.missing[0]),
                                    message, target_state, today)
        if value is not None:
            pending = replace(session.pending, args={**session.pending.args, session.missing[0]: value})
            missing = session.missing[1:]
            after = replace(session, pending=pending, missing=missing, last_applied=())
            refusal = _refusal(agent.app, after, session.missing[0])
            if refusal:
                return replace(session, last_applied=()), f"I could not use that: {refusal}. {_next_question(agent.app, session)}"
            if not missing and session.planned_calls:
                after = replace(after, planned_calls=(*session.planned_calls, pending))
            return after, _next_question(agent.app, after)
        if status == "ambiguous":
            return replace(session, last_applied=()), f"I could not read that. {_next_question(agent.app, session)}"
        prefix = "I could not read that. Starting a new request."
        session = Session(session.state)
    answer = resolve_app(agent.app).answer_query(message, session.state, today)
    if answer is not None:
        lines = [prefix] if prefix else (["Dropped the unconfirmed action."] if session.pending else [])
        lines.append(answer)
        return Session(session.state), "\n\n".join(lines)
    result = agent.run(message, session.state, today)
    lines = [prefix] if prefix else (["Dropped the unconfirmed action."] if session.pending else [])
    lines += [f"Done: {_describe(agent.app, session.state, call)}" for call in result.calls]
    after = Session(result.state, last_applied=tuple(result.calls))
    if result.outcome == "ask" and result.pending:
        after = _ask_session(result, result.state, message, today, tuple(result.calls), agent,
                             _has_remaining_work(agent.app, message, result))
        lines.append(_next_question(agent.app, after))
    elif result.outcome == "done":
        lines = lines or ["Nothing to do."]
    else:
        lines.append(f"I stopped: {result.reason}.")
    return after, "\n\n".join(lines)


def confirm(app: App | Agent, session: Session, agent: Agent | None = None) -> tuple[Session, str]:
    """Apply the pending call, then resume the rest of the request when it had more steps.

    Raises ValueError, before anything is applied, for a session that must resume but has no agent:
    load_session does not keep one, so pass the agent (or confirm(agent, session))."""
    if not session.can_confirm:
        return replace(session, last_applied=()), "There is nothing to confirm."
    app, agent = _resolve_app_and_agent(app, session, agent)
    if (session.resume or session.remaining_clauses) and agent is None:
        raise ValueError("this session has more steps after the pending call: pass the agent to confirm "
                         "so the request can resume (a reloaded session does not keep it)")
    plan = _plan(session)
    state = session.state
    lines = []
    for call in plan:
        try:
            next_state = app.run(state, call.tool, call.args)
        except AppError as error:
            return Session(session.state), f"The app refused: {error}."
        lines.append(f"Done: {_describe(app, state, call, next_state)}")
        state = next_state
    completed = (*session.completed, *plan)
    if session.remaining_clauses and session.today:
        # shortcut: the remaining clauses run without the pronoun context of the ones before them;
        # pass that context along if "add x and rename it" style follow ups need it.
        rest = "; ".join(session.remaining_clauses)
        resumed = agent.run(rest, state, session.today)
        return _resume(app, replace(session, request=rest), agent, state, completed, resumed, lines, tuple(plan))
    if not (session.resume and session.request and session.today):
        return Session(state, last_applied=tuple(plan)), "\n\n".join(lines)
    resumed = agent.run(session.request, state, session.today)
    return _resume(app, session, agent, state, completed, resumed, lines, tuple(plan))


def _plan(session: Session) -> list[Call]:
    """The calls a confirmation applies, in order: the planned calls, then pending if it is not one."""
    if session.pending is None:
        return []
    plan = list(session.planned_calls)
    if session.pending not in plan:
        plan.append(session.pending)
    return plan


def _ask_session(result: Result, state: object, request: str, today: date, completed: tuple[Call, ...],
                 agent: Agent, resume: bool) -> Session:
    """The session that waits on an ask result. A result that carries a plan never resumes the raw
    request: its planned calls and remaining clauses already say what is left."""
    planned = tuple(result.planned_calls)
    remaining = tuple(result.remaining_clauses)
    return Session(state, pending=result.pending, missing=_to_ask(result.pending, result.ask_for),
                   request=request, today=today, resume=resume and not (planned or remaining),
                   completed=completed, planned_calls=planned, remaining_clauses=remaining, agent=agent)


def _resolve_app_and_agent(app: App | Agent, session: Session, agent: Agent | None) -> tuple[App, Agent | None]:
    if agent is None and hasattr(app, "app") and hasattr(app, "run"):
        agent = app
        app = app.app
    if agent is None:
        agent = session.agent
    return app, agent


def _has_remaining_work(app: App, request: str, result: Result) -> bool:
    return bool(result.calls) or len(split_request(request, app)) > 1


def _resume(app: App, session: Session, agent: Agent, state: object, completed: tuple[Call, ...],
            resumed: Result, lines: list[str], confirmed: tuple[Call, ...] | None = None) -> tuple[Session, str]:
    """Report what the resumed agent run did. agent.run already applied resumed.calls to state, so
    resumed.state is used as is and no call runs twice."""
    confirmed = confirmed if confirmed is not None else ((session.pending,) if session.pending is not None else ())
    seen = {_call_key(call) for call in completed}
    kept: list[Call] = []
    repeated = False
    for call in resumed.calls:
        key = _call_key(call)
        if key in seen:
            repeated = True
            break
        kept.append(call)
        seen.add(key)
    if not repeated and resumed.outcome == "ask" and resumed.pending is not None:
        repeated = _call_key(resumed.pending) in seen
    if repeated:
        # shortcut: the run is dropped and only the calls before the repeat are replayed on state,
        # so an app whose run has side effects sees those calls twice; fix by giving the agent a guard.
        before, kept, current = kept, [], state
        for call in before:
            try:
                next_state = app.run(current, call.tool, call.args)
            except AppError:
                break
            lines.append(f"Done: {_describe(app, current, call, next_state)}")
            kept.append(call)
            current = next_state
        return Session(current, last_applied=(*confirmed, *kept)), "\n\n".join(lines)
    current = resumed.state
    lines += [f"Done: {_describe(app, state, call, current)}" for call in kept]
    applied = (*confirmed, *kept)
    if resumed.outcome == "ask" and resumed.pending is not None:
        after = replace(
            _ask_session(resumed, current, session.request, session.today, (*completed, *kept), agent,
                         bool(completed or kept) or len(split_request(session.request, app)) > 1),
            last_applied=applied,
        )
        lines.append(_next_question(app, after))
        return after, "\n\n".join(lines)
    if resumed.outcome != "done":
        lines.append(f"I stopped: {resumed.reason}.")
    return Session(current, last_applied=applied), "\n\n".join(lines)


def _call_key(call: Call) -> tuple[str, object]:
    return call.tool, _freeze(call.args)


def _freeze(value: object) -> object:
    """A hashable, order-independent form of an argument value (lists, dicts and sets included)."""
    if isinstance(value, dict):
        return ("dict", tuple(sorted(((repr(key), _freeze(item)) for key, item in value.items()), key=repr)))
    if isinstance(value, (list, tuple)):
        return ("seq", tuple(_freeze(item) for item in value))
    if isinstance(value, (set, frozenset)):
        return ("set", tuple(sorted((_freeze(item) for item in value), key=repr)))
    try:
        hash(value)
    except TypeError:
        return ("repr", repr(value))
    return value


def cancel(session: Session) -> tuple[Session, str]:
    return Session(session.state), "Cancelled. Nothing was changed by that action."


def _to_ask(pending: Call, ask_for: list[str]) -> tuple[str, ...]:
    """Only the absent arguments are asked for: an uncertain one is shown in the confirmation."""
    return tuple(name for name in ask_for if name not in pending.args)


def _read_value(app: App, arg: Arg, message: str, state: object, today: date) -> tuple[object | None, str]:
    """The answer to a question about one argument, read by code.

    Returns (value, "ok") when one value was read, (None, "ambiguous") when the message matches
    several values, or (None, "unread") when it does not answer the question at all.
    """
    text = message.strip()
    if arg.kind == "text":
        return (text, "ok") if text else (None, "unread")
    if arg.kind == "date":
        options = date_candidates(text, today)
    else:
        items = app.item_options[arg.kind](state)
        options = _match_items(items, text)
        if not options:
            return _closest_item(items, text)
    if len(options) == 1:
        return options[0][1], "ok"
    if len(options) > 1:
        return None, "ambiguous"
    return None, "unread"


def _match_items(options: list[tuple[str, object]], text: str) -> list[tuple[str, object]]:
    """The items an answer names, from the strictest reading to the loosest: the full label, the
    item id ("1"), the label up to its colon ("note 1"), then the title after the colon."""
    wanted = text.casefold()
    for matches in (_matches_label, _matches_id, _matches_short_label, _matches_title):
        found = [(label, value) for label, value in options if matches(label.casefold(), value, wanted)]
        if found:
            return found
    return []


def _matches_label(label: str, value: object, text: str) -> bool:
    return label == text or label.startswith(f"{text} (")


def _matches_id(label: str, value: object, text: str) -> bool:
    return str(value).casefold() == text


def _matches_short_label(label: str, value: object, text: str) -> bool:
    return label.startswith(f"{text}:")


def _matches_title(label: str, value: object, text: str) -> bool:
    title = label.partition(": ")[2]
    return bool(title) and (title == text or title.startswith(f"{text} ("))


def _refusal(app: App, session: Session, arg_name: str) -> str:
    """Why the app would refuse the call once its last text answer is filled in, or "" when it would not.

    The call runs on a copy of the state, so this assumes app.run only builds a new state; a state
    that cannot be copied skips the check."""
    arg = _find_arg(app, session.pending.tool, arg_name)
    if arg.kind != "text" or session.missing:
        return ""
    try:
        trial = copy.deepcopy(session.state)
    except (TypeError, copy.Error):
        return ""
    for call in session.planned_calls:
        try:
            trial = app.run(trial, call.tool, call.args)
        except AppError:
            return ""
    try:
        app.run(trial, session.pending.tool, session.pending.args)
    except AppError as error:
        return str(error)
    except (ValueError, TypeError):
        return ""
    return ""


def _closest_item(items: list[tuple[str, object]], text: str) -> tuple[object | None, str]:
    """The item a misspelled name means ("buy mlik"), only when it is close and clearly the closest."""
    typed = text.casefold()
    scored = sorted(((max(SequenceMatcher(None, typed, name).ratio()
                          for name in {label.casefold(), _LABEL_NOTES.sub("", label).casefold()}), value)
                     for label, value in items), key=lambda item: -item[0])
    if not scored or scored[0][0] < _FUZZY_ITEM_AT:
        return None, "unread"
    if len(scored) > 1 and scored[0][0] - scored[1][0] < _FUZZY_ITEM_MARGIN:
        return None, "ambiguous"
    return scored[0][1], "ok"


def _next_question(app: App, session: Session) -> str:
    if not session.missing:
        plan = _plan(session)
        if len(plan) > 1:
            return _plan_question(app, session.state, plan)
        return f"Should I {_describe(app, session.state, session.pending)}? Confirm or cancel."
    arg = _find_arg(app, session.pending.tool, session.missing[0])
    if arg.kind == "text":
        return f"What should the {arg.name} be?"
    if arg.kind == "date":
        return "Which date? For example: friday, in 3 days, 2027-01-15."
    labels = ", ".join(label for label, _ in app.item_options[arg.kind](_state_after_planned(app, session)))
    return f"Which {arg.kind}? Type one as listed: {labels or 'there is none yet'}."


def _state_after_planned(app: App, session: Session) -> object:
    """The state after applying session.planned_calls (before pending), for reading missing item answers."""
    state = session.state
    for call in session.planned_calls:
        try:
            state = app.run(state, call.tool, call.args)
        except AppError:
            break
    return state


def plan_calls(session: Session) -> list[Call]:
    """Every call confirmation will apply, in order."""
    return _plan(session)


def _plan_question(app: App, state: object, plan: list[Call]) -> str:
    """The whole plan as a numbered list, each call described on the state the calls before it leave."""
    lines = [f"Should I run these {len(plan)} actions?"]
    for number, call in enumerate(plan, 1):
        lines.append(f"{number}. {_describe(app, state, call)}")
        try:
            state = app.run(state, call.tool, call.args)
        except AppError:
            pass  # described anyway; confirm reports the refusal and changes nothing
    lines.append("Confirm or cancel.")
    return "\n".join(lines)


def _find_arg(app: App, tool_name: str, arg_name: str) -> Arg:
    tool = next(t for t in app.tools if t.name == tool_name)
    return next(a for a in tool.args if a.name == arg_name)


def _describe(app: App, state: object, call: Call, *later: object) -> str:
    """The call in words. state is the one before the call, so a deleted item still has its label;
    later states are tried when the item only exists after the call (a task it added)."""
    values = []
    for name, value in call.args.items():
        kind = _find_arg(app, call.tool, name).kind
        if kind in app.item_options:
            for known in (state, *later):
                label = next((label for label, item in app.item_options[kind](known) if item == value), None)
                if label is not None:
                    value = label
                    break
        values.append(f"{name}: {value}")
    return f"{call.tool.replace('_', ' ')} ({', '.join(values)})"
