"""The conversation around the agent: show what it did, ask for what is missing, confirm before acting.

Agent.run takes one request and keeps no memory, so the call it leaves pending is finished here.
No UI in this module: web.py draws it.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from datetime import date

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
    agent: object | None = field(default=None, repr=False, compare=False)

    @property
    def can_confirm(self) -> bool:
        return self.pending is not None and not self.missing


_CANCEL_WORDS = frozenset({"cancel", "never mind", "nevermind", "forget it", "stop", "abort", "quit"})


def send(agent: Agent, session: Session, message: str, today: date) -> tuple[Session, str]:
    """One user message: the value just asked for, a read-only question the app answers itself
    (AppSpec.answer_query), or else a new request for the agent."""
    if message.strip().casefold() in _CANCEL_WORDS and session.pending is not None:
        return cancel(session)
    prefix = ""
    if session.missing:
        value, status = _read_value(agent.app, _find_arg(agent.app, session.pending.tool, session.missing[0]),
                                    message, session.state, today)
        if value is not None:
            pending = replace(session.pending, args={**session.pending.args, session.missing[0]: value})
            after = replace(session, pending=pending, missing=session.missing[1:])
            return after, _next_question(agent.app, after)
        if status == "ambiguous":
            return session, f"I could not read that. {_next_question(agent.app, session)}"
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
    after = Session(result.state)
    if result.outcome == "ask" and result.pending:
        after = replace(after, pending=result.pending, missing=_to_ask(result.pending, result.ask_for),
                        request=message, today=today,
                        resume=_has_remaining_work(agent.app, message, result),
                        completed=tuple(result.calls), agent=agent)
        lines.append(_next_question(agent.app, after))
    elif result.outcome == "done":
        lines = lines or ["Nothing to do."]
    else:
        lines.append(f"I stopped: {result.reason}.")
    return after, "\n\n".join(lines)


def confirm(app: App | Agent, session: Session, agent: Agent | None = None) -> tuple[Session, str]:
    if not session.can_confirm:
        return session, "There is nothing to confirm."
    app, agent = _resolve_app_and_agent(app, session, agent)
    try:
        state = app.run(session.state, session.pending.tool, session.pending.args)
    except AppError as error:
        return Session(session.state), f"The app refused: {error}."
    lines = [f"Done: {_describe(app, session.state, session.pending)}"]
    completed = (*session.completed, session.pending)
    if not (session.resume and session.request and session.today and agent is not None):
        return Session(state), "\n\n".join(lines)
    resumed = agent.run(session.request, state, session.today)
    return _resume(app, session, agent, state, completed, resumed, lines)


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
            resumed: Result, lines: list[str]) -> tuple[Session, str]:
    seen = {_call_key(call) for call in completed}
    current = state
    applied: list[Call] = []
    repeated = False
    for call in resumed.calls:
        key = _call_key(call)
        if key in seen:
            repeated = True
            break
        try:
            next_state = app.run(current, call.tool, call.args)
        except AppError:
            break
        lines.append(f"Done: {_describe(app, current, call)}")
        applied.append(call)
        seen.add(key)
        current = next_state
    if not repeated and resumed.outcome == "ask" and resumed.pending is not None:
        repeated = _call_key(resumed.pending) in seen
    if repeated:
        return Session(current), "\n\n".join(lines)
    if resumed.outcome == "ask" and resumed.pending is not None:
        after = Session(current, pending=resumed.pending, missing=_to_ask(resumed.pending, resumed.ask_for),
                        request=session.request, today=session.today,
                        resume=bool(completed or applied) or len(split_request(session.request, app)) > 1,
                        completed=(*completed, *applied), agent=agent)
        lines.append(_next_question(app, after))
        return after, "\n\n".join(lines)
    if resumed.outcome != "done":
        lines.append(f"I stopped: {resumed.reason}.")
    return Session(current), "\n\n".join(lines)


def _call_key(call: Call) -> tuple[str, tuple[tuple[str, object], ...]]:
    return call.tool, tuple(sorted(call.args.items()))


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
        options = [(label, value) for label, value in app.item_options[arg.kind](state)
                   if _matches_item(label, text)]
    if len(options) == 1:
        return options[0][1], "ok"
    if len(options) > 1:
        return None, "ambiguous"
    return None, "unread"


def _matches_item(label: str, text: str) -> bool:
    label, text = label.casefold(), text.casefold()
    return label == text or label.startswith(f"{text} (")


def _next_question(app: App, session: Session) -> str:
    if not session.missing:
        return f"Should I {_describe(app, session.state, session.pending)}? Confirm or cancel."
    arg = _find_arg(app, session.pending.tool, session.missing[0])
    if arg.kind == "text":
        return f"What should the {arg.name} be?"
    if arg.kind == "date":
        return "Which date? For example: friday, in 3 days, 2027-01-15."
    labels = ", ".join(label for label, _ in app.item_options[arg.kind](session.state))
    return f"Which {arg.kind}? Type one as listed: {labels or 'there is none yet'}."


def _find_arg(app: App, tool_name: str, arg_name: str) -> Arg:
    tool = next(t for t in app.tools if t.name == tool_name)
    return next(a for a in tool.args if a.name == arg_name)


def _describe(app: App, state: object, call: Call) -> str:
    """The call in words. state is the one before the call, so a deleted item still has its label."""
    values = []
    for name, value in call.args.items():
        kind = _find_arg(app, call.tool, name).kind
        if kind in app.item_options:
            value = next((label for label, item in app.item_options[kind](state) if item == value), value)
        values.append(f"{name}: {value}")
    return f"{call.tool.replace('_', ' ')} ({', '.join(values)})"
