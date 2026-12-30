"""The compiler: fill a tool's arguments with closed questions, never with generated text.

Each argument becomes one question over finite options built by code, plus "not specified":
    text   phrases and quoted spans of the request (candidates.py)
    date   dates the request writes, turned into dates by code (dates.py)
    any other kind      the items of the app state (the app's item_options for that kind)
A required argument left "not specified" is missing, so the agent asks instead of inventing a value.

Rules after SystemOneAgents code/src/s1agent/compiler.py (github.com/eltzanis/SystemOneAgents,
Apache-2.0): an optional value is set only when the model is confident the request gives one at all;
a required value below a bar is uncertain; a value already taken stays visible (removing options
changes the model's answer) but cannot be taken again.
"""

from __future__ import annotations

import warnings
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from datetime import date

from musdk.contract.schema import Arg, LanguageHints, Option, Tool
from musdk.runtime.candidates import phrases, quoted
from musdk.runtime.dates import ambiguity_groups, date_candidates
from musdk.runtime.decision import Backend, State

NOT_SPECIFIED = "not specified in the request"


@dataclass(frozen=True)
class FillSettings:
    optional_at: float = 0.7  # P(the request gives a value) an optional argument needs
    uncertain_below: float = 0.5  # a required value below this is shown to the user first
    ambiguous_margin: float = 0.2  # top reading of an ambiguous date must beat the other readings by this


@dataclass
class Filled:
    args: dict[str, object] = field(default_factory=dict)
    confidence: float = 1.0  # product of the probabilities of the values set
    missing: list[str] = field(default_factory=list)
    uncertain: list[str] = field(default_factory=list)


def value_options(arg: Arg, request: str, state: object, today: date,
                  item_options: Mapping[str, Callable[[object], list[Option]]],
                  hints: LanguageHints | None = None) -> list[Option]:
    """The values code can offer for one argument. Nothing here comes from the model.

    A text argument also gets the names of items already in state, so a title with stop or
    command words is offered whole. hints are the app's LanguageHints (App.hints); without them
    the item names are the item option labels and the phrase defaults apply.
    """
    if arg.kind == "text":
        seen: set[str] = set()
        options: list[Option] = []
        titles = known_item_names(state, item_options, hints)
        found = phrases(request, known_titles=titles, hints=hints or LanguageHints())
        for text in quoted(request) + found:
            if len(options) >= 63:
                break
            if text not in seen:
                seen.add(text)
                options.append((f'"{text}"', text))
        return options
    if arg.kind == "date":
        return date_candidates(request, today)
    if arg.kind not in item_options:
        raise ValueError(
            f"argument {arg.name!r} has kind {arg.kind!r}: use 'text', 'date' or a kind listed in "
            f"item_options ({', '.join(sorted(item_options)) or 'none'})")
    items = item_options[arg.kind](state)
    if len(items) > 63:
        # shortcut: the backend takes 64 options, so a state with more items needs a first filtering question.
        warnings.warn(
            f"{len(items)} {arg.kind!r} items for argument {arg.name!r}: only the first 63 are offered",
            UserWarning, stacklevel=2)
    return items[:63]


def known_item_names(state: object, item_options: Mapping[str, Callable[[object], list[Option]]],
                     hints: LanguageHints | None = None) -> list[str]:
    """The names of the items in state: the app's item_names hook, else every item option label."""
    if state is None:
        return []
    if hints is not None and hints.item_names is not None:
        return [name for name, _ in hints.item_names(state)]
    return [label for options in item_options.values() for label, _ in options(state)]


def question(tool: Tool, arg: Arg) -> str:
    what = {"text": "Which words of the request give", "date": "Which date does the request give for"}
    ask = what.get(arg.kind, f"Which {arg.kind} does the request mean for")
    return f"{ask} the argument `{arg.name}` of `{tool.name}`? `{tool.name}`: {tool.description}"


def fill(backend: Backend, model_state: State, options_by_arg: dict[str, list[Option]], tool: Tool,
         barred: set[tuple[str, object]], settings: FillSettings) -> Filled:
    """Ask one question per argument and settle the answers. barred: (argument, value) pairs taken before."""
    filled = Filled()
    for arg in tool.args:
        options = options_by_arg[arg.name]
        if not options:
            if arg.is_required:
                filled.missing.append(arg.name)
            continue
        labels = [label for label, _ in options] + [NOT_SPECIFIED]
        decision = backend.choice(model_state, question(tool, arg), labels)
        probs = _given_allowed(decision.probs, [(arg.name, value) not in barred for _, value in options])
        best = max(range(len(options)), key=probs.__getitem__) if any(probs[:-1]) else None
        ambiguous = arg.kind == "date" and _unresolved_ambiguity(options, probs, best, settings)
        if arg.is_required:
            if ambiguous:
                filled.missing.append(arg.name)
            else:
                _settle_required(filled, arg, options, probs, best, settings)
        elif best is not None and 1 - probs[-1] >= settings.optional_at:
            if ambiguous:
                filled.uncertain.append(arg.name)
            else:
                filled.args[arg.name] = options[best][1]
                filled.confidence *= probs[best]
        # An optional value left out does not lower the confidence: the call then only does less.
    return filled


def _unresolved_ambiguity(options: list[Option], probs: list[float], best: int | None,
                          settings: FillSettings) -> bool:
    if best is None or best >= len(options):
        return False
    for group in ambiguity_groups(options):
        if best in group:
            runner_up = max(probs[index] for index in group if index != best)
            return probs[best] - runner_up < settings.ambiguous_margin
    return False


def _given_allowed(probs: list[float], is_allowed: list[bool]) -> list[float]:
    """The probabilities given that barred values are ruled out; "not specified" (last) is always allowed."""
    kept = [p if ok else 0.0 for p, ok in zip(probs, [*is_allowed, True], strict=True)]
    total = sum(kept)
    return [p / total for p in kept] if total else kept


def _settle_required(filled: Filled, arg: Arg, options: list[Option], probs: list[float], best: int | None,
                     settings: FillSettings) -> None:
    if best is None or probs[-1] >= probs[best]:
        filled.missing.append(arg.name)
        return
    filled.args[arg.name] = options[best][1]
    filled.confidence *= probs[best]
    if probs[best] < settings.uncertain_below:
        filled.uncertain.append(arg.name)
