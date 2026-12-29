"""A small notes app, used to show the App contract and the shared husk fit an app that is not in the package.

Load it with MUSDK_APPS=musdk.examples.notes_app.app, then pass --app notes to any musdk command.
The state is immutable and run returns a new one, so simulate is the same function.
"""

from __future__ import annotations

import re
from collections.abc import Mapping
from dataclasses import dataclass, replace
from datetime import date

from musdk.contract.registry import AppSpec, register_app
from musdk.contract.schema import App, AppError, Arg, LanguageHints, Option, Tool

NOTE = Arg("note", "note", value_type="int")

TOOLS = (
    Tool("add_note", "Add a new note with the given text.", "add", (Arg("text", "text"),)),
    Tool("pin_note", "Pin a note so it stays at the top.", "edit", (NOTE,)),
    Tool("unpin_note", "Remove the pin from a pinned note.", "edit", (NOTE,)),
    Tool("delete_note", "Delete a note for good.", "delete", (NOTE,)),
)
TOOLS_BY_NAME = {tool.name: tool for tool in TOOLS}


@dataclass(frozen=True)
class Note:
    id: int
    text: str
    pinned: bool = False


@dataclass(frozen=True)
class NotesState:
    notes: tuple[Note, ...] = ()

    def snapshot(self) -> dict:
        """The state as plain JSON-ready data, for the model input and the logs."""
        return {"notes": [{"id": note.id, "text": note.text, "pinned": note.pinned} for note in self.notes]}


STARTING_STATE = NotesState((
    Note(1, "call mom on Sunday"),
    Note(2, "book ideas", pinned=True),
))


def state_from_snapshot(snapshot: Mapping[str, object]) -> NotesState:
    """Rebuild typed state from a snapshot written by NotesState.snapshot."""
    notes = snapshot.get("notes")
    if not isinstance(notes, list):
        raise TypeError("notes snapshot notes must be a list")
    return NotesState(tuple(_note_from_snapshot(item) for item in notes))


def _note_from_snapshot(item: object) -> Note:
    if not isinstance(item, Mapping):
        raise TypeError("notes snapshot note must be an object")
    if set(item) != {"id", "text", "pinned"}:
        raise ValueError(f"notes snapshot note has unexpected fields {sorted(item)}")
    note_id, text, pinned = item["id"], item["text"], item["pinned"]
    if not isinstance(note_id, int) or isinstance(note_id, bool):
        raise TypeError(f"note id must be an integer, got {note_id!r}")
    if not isinstance(text, str):
        raise TypeError(f"note text must be a string, got {text!r}")
    if not isinstance(pinned, bool):
        raise TypeError(f"note pinned must be a boolean, got {pinned!r}")
    return Note(note_id, text, pinned)


def run(state: NotesState, tool_name: str, args: dict[str, object]) -> NotesState:
    """Apply one call and return the new state. Raises AppError if the app rejects it."""
    tool = _find_tool(tool_name)
    _check_args(tool, args)
    if tool_name == "add_note":
        return _add_note(state, args["text"])
    if tool_name == "pin_note":
        return _set_pinned(state, args["note"], True)
    if tool_name == "unpin_note":
        return _set_pinned(state, args["note"], False)
    return _delete_note(state, args["note"])


simulate = run


def _find_tool(tool_name: str) -> Tool:
    try:
        return TOOLS_BY_NAME[tool_name]
    except KeyError:
        raise AppError(f"unknown tool {tool_name!r}") from None


def _check_args(tool: Tool, args: dict[str, object]) -> None:
    names = {arg.name for arg in tool.args}
    unknown = set(args) - names
    if unknown:
        raise AppError(f"{tool.name} has no argument {sorted(unknown)}")
    for arg in tool.args:
        value = args.get(arg.name)
        if value is None:
            raise AppError(f"{tool.name} needs {arg.name!r}")
        if arg.kind == "text":
            if not isinstance(value, str):
                raise AppError(f"{tool.name}: {arg.name!r} must be text, got {value!r}")
            if not value.strip():
                raise AppError(f"{tool.name}: {arg.name!r} is empty")
        # bool is an int subclass, so a stray True must not pass as a note id.
        elif not isinstance(value, int) or isinstance(value, bool):
            raise AppError(f"{tool.name}: {arg.name!r} must be a note id, got {value!r}")


def _find_note(state: NotesState, note_id: int) -> Note:
    for note in state.notes:
        if note.id == note_id:
            return note
    raise AppError(f"no note with id {note_id}")


def _add_note(state: NotesState, text: str) -> NotesState:
    next_id = max((note.id for note in state.notes), default=0) + 1
    return replace(state, notes=(*state.notes, Note(next_id, text.strip())))


def _set_pinned(state: NotesState, note_id: int, pinned: bool) -> NotesState:
    note = _find_note(state, note_id)
    if note.pinned == pinned:
        raise AppError(f"note {note_id} is already {'pinned' if pinned else 'unpinned'}")
    return replace(state, notes=tuple(replace(n, pinned=pinned) if n.id == note_id else n for n in state.notes))


def _delete_note(state: NotesState, note_id: int) -> NotesState:
    _find_note(state, note_id)
    return replace(state, notes=tuple(n for n in state.notes if n.id != note_id))


def _pin_mark(note: Note) -> str:
    return " (pinned)" if note.pinned else ""


def note_options(state: NotesState) -> list[Option]:
    return [(f"note {note.id}: {note.text}{_pin_mark(note)}", note.id) for note in state.notes]


def option_label(kind: str, value: object, snapshot: Mapping[str, object]) -> str:
    """The note_options label of value, rebuilt from a NotesState snapshot."""
    if kind != "note":
        raise ValueError(f"notes app has no item kind {kind!r}")
    note = next((n for n in state_from_snapshot(snapshot).notes if n.id == value), None)
    if note is None:
        raise ValueError(f"oracle: no note with id {value!r} in app_state")
    return f"note {note.id}: {note.text}{_pin_mark(note)}"


def view_state(state: NotesState) -> tuple[list[str], list[list[str]]]:
    """The notes for a UI: the column names, then one row per note."""
    return ["Note", "Pinned"], [[note.text, "yes" if note.pinned else ""] for note in state.notes]


def teacher_state(state: NotesState) -> tuple[str, str]:
    """The notes for a teacher prompt: a heading, then one line per note."""
    lines = "\n".join(label for label, _ in note_options(state))
    return "STARTING_STATE (note id, text, pinned or not):", lines


_COUNT_QUERY = re.compile(r"\bhow many notes\b", re.IGNORECASE)


def answer_query(request: str, state: NotesState, today: date) -> str | None:
    """The count of notes for "how many notes do I have?", else None so the agent runs."""
    del today
    if _COUNT_QUERY.search(request) is None:
        return None
    pinned = sum(note.pinned for note in state.notes)
    return f"You have {len(state.notes)} notes ({pinned} pinned)."


def note_names(state: object) -> list[tuple[str, object]]:
    """Every note as (text, id), for pronoun context."""
    return [(note.text, note.id) for note in getattr(state, "notes", ()) if note.text.strip()]


def _is_pin_again(clause: str) -> bool:
    return re.search(r"\bpin\b.*\b(?:it|that)\b|\b(?:it|that)\b.*\bpinned\b", clause, re.IGNORECASE) is not None


HINTS = LanguageHints(
    action_words=("pin", "unpin", "jot", "note"),
    item_nouns=("note",),
    command_words=frozenset({"pin", "unpin", "jot", "note", "notes"}),
    context_kind="note",
    item_names=note_names,
    restatements={"pin_note": _is_pin_again},
)

APP = App(
    name="notes",
    description="A small notes list: add, pin, unpin and delete notes.",
    tools=TOOLS,
    run=run,
    snapshot=NotesState.snapshot,
    item_options={"note": note_options},
    hints=HINTS,
)

register_app(AppSpec(
    "notes", APP, STARTING_STATE, TOOLS_BY_NAME, state_from_snapshot,
    label_hook=option_label, query_hook=answer_query, view_hook=view_state, teacher_hook=teacher_state,
))
