"""A third app, defined only here, runs through the shared code: no edit to the core is needed.

The notes app has its own item kind ("note"), tools, state and hints, and is registered with
register_app. A keyword backend stands in for the model, so every outcome is reached on purpose.
"""

from __future__ import annotations

import re
from collections.abc import Mapping
from dataclasses import dataclass, replace
from datetime import date

import pytest

from musdk.contract.registry import AppSpec, get_app, register_app, resolve_app
from musdk.contract.schema import App, AppError, Arg, LanguageHints, Tool
from musdk.runtime import chat
from musdk.runtime.agent import CAPABLE_QUESTION, DONE_QUESTION, NONE_FITS, TOOL_QUESTION, Agent, Call
from musdk.runtime.compiler import NOT_SPECIFIED, value_options
from musdk.runtime.decision import Backend, Decision
from musdk.runtime.reasoning import KnownCaseStore, ReasoningAgent, split_request
from musdk.runtime.session_store import load_session, save_session

TODAY = date(2027, 1, 4)
NOTE = Arg("note", "note", value_type="int")
TOOLS = (
    Tool("add_note", "Write a new note.", "add", (Arg("text", "text"),)),
    Tool("pin_note", "Pin a note to the top.", "edit", (NOTE,)),
    Tool("delete_note", "Delete a note for good.", "delete", (NOTE,)),
)


@dataclass(frozen=True)
class Note:
    id: int
    text: str
    is_pinned: bool = False


@dataclass(frozen=True)
class NotesState:
    notes: tuple[Note, ...] = ()

    def snapshot(self) -> dict:
        return {"notes": [{"id": n.id, "text": n.text, "pinned": n.is_pinned} for n in self.notes]}


def notes_from_snapshot(snapshot: Mapping[str, object]) -> NotesState:
    return NotesState(tuple(Note(n["id"], n["text"], n["pinned"]) for n in snapshot["notes"]))


def run_notes(state: NotesState, tool: str, args: dict[str, object]) -> NotesState:
    if tool == "add_note":
        next_id = max((n.id for n in state.notes), default=0) + 1
        return NotesState((*state.notes, Note(next_id, args["text"])))
    note = next((n for n in state.notes if n.id == args.get("note")), None)
    if note is None:
        raise AppError(f"no note {args.get('note')!r}")
    if tool == "pin_note":
        if note.is_pinned:
            raise AppError(f"note {note.id} is already pinned")
        return NotesState(tuple(replace(n, is_pinned=True) if n is note else n for n in state.notes))
    if tool == "delete_note":
        return NotesState(tuple(n for n in state.notes if n is not note))
    raise AppError(f"unknown tool {tool!r}")


def note_options(state: NotesState) -> list[tuple[str, object]]:
    return [(note.text + (" (pinned)" if note.is_pinned else ""), note.id) for note in state.notes]


def count_notes(request: str, state: NotesState, today: date) -> str | None:
    return f"You have {len(state.notes)} notes." if "how many notes" in request.lower() else None


NOTES = App(
    name="notes",
    description="A notes list: write notes, pin them, delete them.",
    tools=TOOLS,
    run=run_notes,
    snapshot=NotesState.snapshot,
    item_options={"note": note_options},
    hints=LanguageHints(
        action_words=("pin",),
        item_nouns=("note",),
        context_kind="note",
        item_names=lambda state: [(note.text, note.id) for note in state.notes],
        restatements={"pin_note": lambda clause: re.search(r"\bpin\b", clause) is not None},
    ),
)
START = NotesState((Note(1, "groceries"), Note(2, "pay the rent")))
SPEC = AppSpec("notes", NOTES, START, {tool.name: tool for tool in TOOLS}, notes_from_snapshot,
               query_hook=count_notes)
register_app(SPEC)


class KeywordBackend(Backend):
    """Picks the tool whose verb the request writes and the value whose label it writes.

    tool_p sets the probability of a picked tool, so the risk gate can be reached on purpose.
    """

    name = "keyword"

    def __init__(self, tool_p: float = 0.9):
        super().__init__()
        self.tool_p = tool_p

    def _choice(self, state, question, options, kind):
        request = str(state["request"]).lower()
        if question == CAPABLE_QUESTION:
            return self._pick(question, options, kind, "yes", 0.95)
        if question == DONE_QUESTION:
            return self._pick(question, options, kind, "yes" if state.get("done_so_far") else "no", 0.95)
        if question == TOOL_QUESTION:
            if state.get("done_so_far"):
                return self._pick(question, options, kind, options[-1], 0.95)
            verbs = set(re.findall(r"[a-z]+", request))
            tool = next((o for o in options if o.split("_")[0] in verbs), NONE_FITS)
            return self._pick(question, options, kind, tool, self.tool_p)
        written = [o for o in options if o != NOT_SPECIFIED and o.strip('"').split(" (")[0].lower() in request]
        best = max(written, key=len) if written else NOT_SPECIFIED
        return self._pick(question, options, kind, best, 0.9)

    @staticmethod
    def _pick(question, options, kind, chosen, p):
        index = options.index(chosen)
        rest = (1 - p) / (len(options) - 1)
        return Decision(question, options, [p if i == index else rest for i in range(len(options))], kind)


def test_register_app_makes_the_new_app_resolvable():
    assert get_app("notes") is SPEC
    assert resolve_app("notes") is SPEC
    assert resolve_app(NOTES) is SPEC
    register_app(SPEC)  # the same spec again is a no-op
    with pytest.raises(ValueError, match="already registered"):
        register_app(replace(SPEC, starting_state=NotesState()))


def test_agent_loop_runs_a_tool_on_the_new_item_kind():
    result = Agent(NOTES, KeywordBackend()).run("pin groceries", START, TODAY)

    assert result.outcome == "done"
    assert [(call.tool, call.args) for call in result.calls] == [("pin_note", {"note": 1})]
    assert result.state.notes[0].is_pinned


def test_split_uses_app_action_words_and_rewrites_the_pronoun_to_the_new_note():
    request = "add 'call the bank' and pin it"
    assert split_request(request, NOTES) == ["add 'call the bank'", "pin it"]
    assert split_request(request, "table") == [request]  # "pin" opens a clause only in the notes app

    result = ReasoningAgent(Agent(NOTES, KeywordBackend())).run(request, START, TODAY)

    assert result.outcome == "done" and result.reason == "split"
    assert [(call.tool, call.args) for call in result.calls] == [
        ("add_note", {"text": "call the bank"}), ("pin_note", {"note": 3})]


def test_split_skips_a_pronoun_clause_that_restates_the_app_declared_call():
    result = ReasoningAgent(Agent(NOTES, KeywordBackend())).run(
        "groceries. pin it. yes pin it", START, TODAY)

    assert result.outcome == "done" and result.reason == "split"
    assert [(call.tool, call.args) for call in result.calls] == [("pin_note", {"note": 1})]


def test_known_case_replays_on_the_new_item_kind(tmp_path):
    store = KnownCaseStore(tmp_path / "known.json")
    store.save("pin groceries", [Call("pin_note", {"note": 1}, 0.9)])
    store.save("pin note 9", [Call("pin_note", {"note": 9}, 0.9)])

    replayed = ReasoningAgent(Agent(NOTES, KeywordBackend()), known_cases=store).run(
        "pin groceries", START, TODAY)
    missing = ReasoningAgent(Agent(NOTES, KeywordBackend()), known_cases=store).run(
        "pin note 9", START, TODAY)

    assert replayed.outcome == "done" and replayed.reason == "known case"
    assert replayed.state.notes[0].is_pinned
    assert missing.reason != "known case"  # note 9 is not in the state, so the agent runs instead


def test_value_options_offer_note_names_and_items_through_the_app_hooks():
    text = value_options(Arg("text", "text"), "remind me pay the rent", START, TODAY,
                         NOTES.item_options, NOTES.hints)
    notes = value_options(NOTE, "", START, TODAY, NOTES.item_options, NOTES.hints)

    assert '"pay the rent"' in [label for label, _ in text]
    assert notes == [("groceries", 1), ("pay the rent", 2)]


def test_chat_asks_for_a_missing_note_then_confirms():
    agent = Agent(NOTES, KeywordBackend())
    session, reply = chat.send(agent, chat.Session(START), "pin", TODAY)
    assert reply == "Which note? Type one as listed: groceries, pay the rent."

    session, reply = chat.send(agent, session, "groceries", TODAY)
    assert reply == "Should I pin note (note: groceries)? Confirm or cancel."

    session, reply = chat.confirm(agent, session)
    assert reply == "Done: pin note (note: groceries)"
    assert session.state.notes[0].is_pinned


def test_chat_holds_a_risky_delete_until_confirmed_or_cancelled():
    agent = Agent(NOTES, KeywordBackend(tool_p=0.85))
    session, reply = chat.send(agent, chat.Session(START), "delete groceries", TODAY)
    assert session.can_confirm and session.state is START
    assert reply.endswith("Confirm or cancel.")

    cancelled, reply = chat.cancel(session)
    assert cancelled.state is START and cancelled.pending is None

    confirmed, reply = chat.confirm(agent, session)
    assert reply == "Done: delete note (note: groceries)"
    assert [note.id for note in confirmed.state.notes] == [2]


def test_chat_answers_the_apps_own_query_without_running_the_agent():
    session, reply = chat.send(Agent(NOTES, KeywordBackend()), chat.Session(START), "how many notes?", TODAY)
    assert reply == "You have 2 notes."
    assert session.state is START


def test_generic_hooks_label_view_and_describe_the_new_app():
    pinned = run_notes(START, "pin_note", {"note": 2})
    snapshot = {"app_state": NOTES.snapshot(pinned)}

    assert SPEC.option_label("note", 2, snapshot) == "pay the rent (pinned)"
    with pytest.raises(ValueError, match="no note 7"):
        SPEC.option_label("note", 7, snapshot)
    with pytest.raises(ValueError, match="no item kind"):
        SPEC.option_label("task", 1, snapshot)
    assert SPEC.view_state(pinned) == (["Kind", "Item"], [["note", "groceries"], ["note", "pay the rent (pinned)"]])
    heading, text = SPEC.teacher_state()
    assert heading == "STARTING_STATE:"
    assert '"text": "groceries"' in text
    assert SPEC.answer_query("pin groceries", START, TODAY) is None


def test_pending_pin_note_call_survives_session_save_and_load(tmp_path):
    session = chat.Session(START, pending=Call("pin_note", {"note": 2}, 0.8), request="pin rent", today=TODAY)
    path = tmp_path / "notes.json"

    save_session(path, session, "notes")

    assert load_session(path, SPEC) == session
