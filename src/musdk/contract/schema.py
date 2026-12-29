"""How an app describes itself to the harness: its tools, their arguments and their risk."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from datetime import date
from typing import Generic, Literal, TypeVar

Risk = Literal["add", "edit", "delete"]
ValueType = Literal["str", "int", "date"]

# text: words picked from the request. date: derived by code from the request.
# Any other kind names an item already in the app state ("task", "row", "column", "note"...):
# the app lists those items in App.item_options under the same kind.
ArgKind = str


@dataclass(frozen=True)
class Arg:
    name: str
    kind: ArgKind
    is_required: bool = True
    value_type: ValueType | None = None


def arg_value_type(app: App, arg: Arg) -> ValueType:
    """The Python type an argument's value has: its declared value_type, else date for kind date and
    str for kind text or an item kind that declares nothing."""
    if arg.value_type is not None:
        if arg.value_type not in ("str", "int", "date"):
            raise ValueError(f"unknown value_type {arg.value_type!r} for argument {arg.name!r}")
        return arg.value_type
    return "date" if arg.kind == "date" else "str"


@dataclass(frozen=True)
class Tool:
    name: str
    description: str
    risk: Risk
    args: tuple[Arg, ...]


class AppError(Exception):
    """The app rejects a call: unknown tool, bad or missing value, or a call that makes no sense."""


StateT = TypeVar("StateT")
# One option of a value question: the text the model reads, and the value the call gets.
Option = tuple[str, object]


@dataclass(frozen=True)
class LanguageHints:
    """What an app tells the shared reasoning code about how people talk about it. Every field is
    optional: the defaults give no item context, no restatement skipping and generic action cues.

    action_words: extra verbs that may open a new clause ("buy" in "add milk and buy bread").
    item_nouns: nouns for an item, dropped after "add a new ..." when offering text values.
    command_words: extra words that describe the request rather than name a value.
    context_kind: the item kind that later clauses may refer back to ("it", "that task").
    item_names(state): (name, value) for every item of context_kind, the name as people write it.
    has_reference(kind, value, request, state, today): whether the request points at that item;
        None accepts any value the state holds.
    action_cues(request): the tool names the request's wording asks for, used to keep fuzzy known
        case matches on the same action; None reads them from the tool names' verbs.
    new_item_name(clause): the name of an item a clause only announces ("I need to buy stamps").
    restatements: tool name to a check that a later pronoun clause only repeats that call.
    pronoun_follow_words: words that may follow a bare "that" for it to count as a pronoun.
    title_boundary_words: words that end a title phrase ("due" in "add pay rent due friday").
    title_before_blockers: words before an item name that show the name is not a new title.
    title_after_blockers: words after an item name that show the name is not a new title.
    """

    action_words: tuple[str, ...] = ()
    item_nouns: tuple[str, ...] = ("item",)
    command_words: frozenset[str] = frozenset()
    context_kind: str | None = None
    item_names: Callable[[object], list[tuple[str, object]]] | None = None
    has_reference: Callable[[str, object, str, object, date | None], bool] | None = None
    action_cues: Callable[[str], set[str]] | None = None
    new_item_name: Callable[[str], str | None] | None = None
    restatements: Mapping[str, Callable[[str], bool]] = field(default_factory=dict)
    pronoun_follow_words: tuple[str, ...] = ()
    title_boundary_words: tuple[str, ...] = ()
    title_before_blockers: tuple[str, ...] = ()
    title_after_blockers: tuple[str, ...] = ()


@dataclass(frozen=True)
class App(Generic[StateT]):
    """Everything the harness needs from an app. item_options lists, for an argument kind that names
    an item of the state ("task", "row", "column", or any kind the app defines), the items as options."""

    name: str
    description: str
    tools: tuple[Tool, ...]
    run: Callable[[StateT, str, dict[str, object]], StateT]
    snapshot: Callable[[StateT], dict]
    item_options: Mapping[str, Callable[[StateT], list[Option]]]
    hints: LanguageHints = field(default_factory=LanguageHints)
