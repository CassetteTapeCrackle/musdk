"""The agent loop. Code owns the control flow; the model answers one closed question at a time.

    request -> can the app do it? -> which tool? -> which values? (compiler) -> gate: act or ask
            -> the app runs the call -> is the request fully handled? -> next step, up to max_steps

Outcomes: done; ask (a value is missing, a call is not sure enough for its risk, or the step limit is
reached); decline (the app cannot do it); stuck (no tool clearly wins, the app rejects the call, or the
loop repeats a call). Stuck is what the reasoning layer will take over.

After SystemOneAgents code/src/s1agent/agent.py (github.com/eltzanis/SystemOneAgents, Apache-2.0).
Every threshold is a start value, to be set from the dev set.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from datetime import date
from typing import Literal

from musdk.contract.schema import App, AppError, Risk, Tool
from musdk.runtime.compiler import FillSettings, fill, value_options
from musdk.runtime.decision import Backend, State

NONE_FITS = "none of these: the app cannot do this"
ALL_DONE = "none of these: the request is fully handled"
CAPABLE_QUESTION = "Can this app do what the request asks?"
TOOL_QUESTION = "Which tool should be called next for this request?"
DONE_QUESTION = "Is the request fully handled by the calls done so far?"

Outcome = Literal["done", "ask", "decline", "stuck"]


@dataclass(frozen=True)
class Settings:
    decline_below: float = 0.5  # P(the app can do it) under which the agent declines
    clear_win: float = 0.1  # the best tool must beat the second by this much
    act_at: dict[Risk, float] = field(default_factory=lambda: {"add": 0.5, "edit": 0.6, "delete": 0.8})
    done_at: float = 0.5
    max_steps: int = 3
    fill: FillSettings = field(default_factory=FillSettings)


@dataclass(frozen=True)
class Call:
    tool: str
    args: dict[str, object]
    confidence: float

    def as_json(self) -> dict:
        return {"tool": self.tool, "args": {k: v.isoformat() if isinstance(v, date) else v for k, v in self.args.items()}}


@dataclass
class Result:
    outcome: Outcome
    state: object  # the app state after the calls made
    calls: list[Call]
    reason: str = ""
    ask_for: list[str] = field(default_factory=list)  # arguments to ask the user about
    pending: Call | None = None  # the call the user is asked to confirm


class Agent:
    def __init__(self, app: App, backend: Backend, settings: Settings | None = None):
        self.app = app
        self.backend = backend
        self.settings = settings or Settings()
        self.tool_options = [f"{t.name}: {t.description}" for t in app.tools]

    def run(self, request: str, state: object, today: date) -> Result:
        calls: list[Call] = []
        if self.backend.noul(self._model_state(request, state, calls), CAPABLE_QUESTION) < self.settings.decline_below:
            return Result("decline", state, calls, reason="the app cannot do this")
        for step in range(self.settings.max_steps):
            result_or_call = self._next_call(request, state, today, calls, is_first=step == 0)
            if isinstance(result_or_call, Result):
                return result_or_call
            try:
                state = self.app.run(state, result_or_call.tool, result_or_call.args)
            except AppError as error:
                return Result("stuck", state, calls, reason=f"the app rejected the call: {error}",
                              pending=result_or_call)
            calls.append(result_or_call)
            if self.backend.noul(self._model_state(request, state, calls), DONE_QUESTION) >= self.settings.done_at:
                return Result("done", state, calls)
        return Result("ask", state, calls, reason="step limit reached")

    def _next_call(self, request: str, state: object, today: date, calls: list[Call], is_first: bool) -> Call | Result:
        model_state = self._model_state(request, state, calls)
        no_tool = NONE_FITS if is_first else ALL_DONE
        decision = self.backend.choice(model_state, TOOL_QUESTION, [*self.tool_options, no_tool])
        if decision.choice == no_tool:
            return Result("decline" if is_first else "done", state, calls)
        first, second = sorted(decision.probs, reverse=True)[:2]
        if first - second < self.settings.clear_win:
            return Result("stuck", state, calls, reason="no tool clearly wins")
        tool = self.app.tools[decision.index]
        options_by_arg = {arg.name: value_options(arg, request, state, today, self.app.item_options,
                                                  self.app.hints)
                          for arg in tool.args}
        # A title or task taken by an earlier call of this tool is not taken again ("add milk and bread");
        # a date may be shared ("both on friday").
        kind_by_arg = {arg.name: arg.kind for arg in tool.args}
        barred = {(name, value) for c in calls if c.tool == tool.name
                  for name, value in c.args.items() if kind_by_arg[name] != "date"}
        filled = fill(self.backend, model_state, options_by_arg, tool, barred, self.settings.fill)
        call = Call(tool.name, filled.args, decision.confidence * filled.confidence)
        return self._gate(tool, call, filled.missing, filled.uncertain, state, calls)

    def _gate(self, tool: Tool, call: Call, missing: list[str], uncertain: list[str], state: object,
              calls: list[Call]) -> Call | Result:
        """Act only if the answers are confident enough for the tool's risk; otherwise ask the user."""
        if missing:
            return Result("ask", state, calls, reason="a required value is missing", ask_for=missing, pending=call)
        if any(c.tool == call.tool and c.args == call.args for c in calls):
            return Result("stuck", state, calls, reason="the loop repeats a call", pending=call)
        if uncertain or call.confidence < self.settings.act_at[tool.risk]:
            return Result("ask", state, calls, reason="not sure enough for this risk", ask_for=uncertain,
                          pending=call)
        return call

    def _model_state(self, request: str, state: object, calls: list[Call]) -> State:
        model_state: State = {"app": self.app.description, "request": request, "app_state": self.app.snapshot(state)}
        if calls:
            model_state["done_so_far"] = [c.as_json() for c in calls]
        json.dumps(model_state)  # fail here, not in a backend, if the snapshot is not plain data
        return model_state
