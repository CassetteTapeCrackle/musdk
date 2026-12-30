"""Reasoning layer over the agent loop: known cases, compound split, pronoun context and plan search.

Everything app-specific comes from the app: its tools, item_options and LanguageHints (App.hints).
Known cases are accepted solves stored as data (tool and arguments), keyed by the normalized request.
Exact matching is the default. Fuzzy matching uses SequenceMatcher over normalized requests, requires
matching action cues and content words plus a clear margin over the runner-up, and every replay checks
argument evidence against the request, dates and current state before app.run validates the state.
Splitting is conservative: only explicit clause boundaries are used, so ordinary titles stay whole.
When the app declares a context item kind (hints.context_kind and hints.item_names), a later clause
that refers back to the most recent item ("it", "its", "them", "that", "that task", "this one", the
same task, the previous task, with the app's own item noun) has that reference replaced with the
item's current name, or name plus id when the name is repeated, when the item is known from calls or
context. A leading clause that only names or describes an item provides that context instead of
becoming an action, a pronoun-only repeat of a call the app lists in hints.restatements is skipped,
and a fallback whole-request retry that ends in ask or decline commits no calls or state changes.
When the underlying agent is stuck because no tool clearly wins or the app rejects a call, search
tries the top search_width tool options from the last tool decision on copies of the state, fills
arguments, enforces the risk gate, rejects repeats, missing arguments and no-op calls, and scores
each resulting state with the done head. With search_depth 1 (the default) the best one-step plan
passing done_at is adopted. With search_depth > 1 a beam of up to search_width partial plans is
extended level by level up to search_depth; only plans that make progress are kept, and the highest
done score passing done_at is applied to the real state. Search is bounded: it costs at most
search_depth * search_width * search_width simulated calls and score questions, and it never asks
the user to confirm a call (candidates below the risk gate or with uncertain or missing values are
skipped). A rejected call is never retried with the same tool and arguments.
Split clauses run one after another, each on the state the previous one left. A clause the agent is
not sure enough about is simulated and the rest still run, so the user confirms the whole plan at
once. A clause missing a required value pauses the plan: nothing is applied, and the result carries
the calls planned so far and the clauses still to run. Only a clause that does not parse (decline,
stuck, or an ask with no pending call) makes the whole original request run instead.

Side effects: known-case replay, split clauses and search all try calls before they are final, so
app.run must be pure (it returns a new state and touches nothing outside it) and the state must be
copyable with copy.deepcopy. State that holds a live handle (a database connection, a lock) cannot
be copied: it raises a TypeError that says so.
"""

from __future__ import annotations

import copy
import json
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from datetime import date
from difflib import SequenceMatcher
from functools import cache
from pathlib import Path

from musdk.contract.registry import AppSpec, resolve_app
from musdk.contract.schema import App, LanguageHints, Tool
from musdk.runtime.agent import APP_REJECTIONS, DONE_QUESTION, TOOL_QUESTION, Agent, Call, Result
from musdk.runtime.candidates import content_words, has_phrase, mask_quoted
from musdk.runtime.compiler import fill, value_options
from musdk.runtime.dates import date_candidates
from musdk.runtime.decision import Backend, State

# Verbs that open a new clause in any app; an app adds its own through hints.action_words.
_BASE_ACTIONS = (
    "add", "change", "clear", "create", "delete", "drop", "erase", "give", "list", "make", "move", "new",
    "put", "remove", "rename", "set", "show", "take",
)
_FILLER = re.compile(
    r"^(?:(?:actually|well|so|um|uh|hey|please|ok|okay|oh)\b[\s,]*)+", re.IGNORECASE
)
_STATUS_STARTERS = {
    "is", "are", "was", "were", "has", "have", "had", "does", "do", "did",
    "doesn't", "don't", "didn't", "isn't", "aren't", "wasn't", "weren't",
    "hasn't", "haven't", "hadn't", "needs", "need", "needed", "still", "already", "not",
}
# Verbs that only mark a tool name's action (not clause openers), such as "complete_task".
_CUE_VERBS = ("complete", "edit", "update")
DEFAULT_FUZZY_THRESHOLD = 0.88
_FUZZY_MARGIN = 0.05
_FUZZY_CONTENT_JACCARD = 0.75


@dataclass
class _Plan:
    calls: list[Call]
    state: object
    done_score: float


@cache
def _action_alternation(action_words: tuple[str, ...]) -> str:
    verbs = sorted({*_BASE_ACTIONS, *action_words})
    return "(?:" + "|".join(re.escape(verb) for verb in verbs) + ")"


@cache
def _clause_break(action_words: tuple[str, ...]) -> re.Pattern[str]:
    action = _action_alternation(action_words)
    return re.compile(
        r";|\r?\n|\.\s+|,\s*then\s+|,\s*and\s+(?=" + action + r"(?![A-Za-z]))|"
        r"\s+and\s+then\s+|\s+and\s+(?=" + action + r"(?![A-Za-z]))|\s+then\s+|"
        r"\s+after\s+that\s+|,\s*so\s+(?=" + action + r"(?![A-Za-z]))|"
        r",\s*(?=" + action + r"(?![A-Za-z]))",
        re.IGNORECASE,
    )


@cache
def _action_word(action_words: tuple[str, ...]) -> re.Pattern[str]:
    return re.compile(r"\b" + _action_alternation(action_words) + r"\b", re.IGNORECASE)


_ADD_CLAUSE = re.compile(
    r"^\s*(?:(?:actually|well|so|please|also|now|then|and|can you|could you|would you)\s+)*"
    r"(?:add|create|make|new)\s+",
    re.IGNORECASE,
)
_RENAME_TO = re.compile(r"\b(?:rename|retitle|change)\b.*?\bto\s+", re.IGNORECASE)


def _pronoun_nouns(noun: str, item_nouns: tuple[str, ...]) -> tuple[str, ...]:
    """Distinct item nouns for back-references, longest first so multi-word nouns match before prefixes."""
    seen: dict[str, str] = {}
    for word in (noun, *item_nouns):
        cleaned = word.strip()
        if cleaned:
            seen.setdefault(cleaned.casefold(), cleaned)
    return tuple(sorted(seen.values(), key=len, reverse=True))


@cache
def _pronoun(nouns: str | tuple[str, ...], follow_words: tuple[str, ...] = ()) -> re.Pattern[str]:
    """A pronoun or a back reference to the last item, with nouns the app's words for it.

    A bare "that" counts only before the end, punctuation or one of the shared follow words or the
    app's own follow_words.
    """
    noun_list = (nouns,) if isinstance(nouns, str) else nouns
    n = "(?:" + "|".join(re.escape(word) for word in noun_list) + ")"
    follow = "|".join(re.escape(word) for word in (
        "to", "as", "with", "on", "for", "now", "again", "back", "by", "in", "at", "from", "please",
        "tomorrow", "today", "and", "then", *follow_words))
    return re.compile(
        rf"\b(?:(?:the\s+)?(?:same|previous|last)\s+{n}|"
        rf"(?:that|this)\s+{n}|that one|this one|them|its|it|"
        rf"that(?=\s*(?:$|[.,;:!?]|\b(?:{follow})\b)))\b",
        re.IGNORECASE,
    )


def _copy_state(state: object) -> object:
    try:
        return copy.deepcopy(state)
    except TypeError as error:
        raise TypeError(
            f"cannot copy the app state to try a call on it ({error}). Speculative runs need a state that "
            "copy.deepcopy can copy and an app.run that is pure (it returns a new state and touches "
            "nothing outside it). Keep a pure in-memory mirror for app.run and commit the returned calls "
            "afterwards instead of holding a live handle such as a database connection or a lock in state."
        ) from error


def effective_hints(app: App) -> LanguageHints:
    """The app's LanguageHints, with the verbs of its tool names as action words when it gives none.

    A tool named sort_rows makes "sort" open a clause, and expense_delete adds "delete", so a new app
    splits requests with no hints.
    """
    if app.hints.action_words:
        return app.hints
    known = {*_BASE_ACTIONS, *_CUE_VERBS}
    verbs = tuple(dict.fromkeys(verb for tool in app.tools for verb in _name_verbs(tool.name, known)))
    return replace(app.hints, action_words=verbs)


def _app_of(app: App | AppSpec | str | None = None) -> App:
    """Resolve an App, app spec or registry name; None keeps the default todo app."""
    return resolve_app(app).app


def _normalize(request: str) -> str:
    return " ".join(request.lower().split())


def _content_words(text: str, app: App) -> set[str]:
    return content_words(text, app.hints.command_words)


def _action_cues(app: App, request: str) -> set[str]:
    """The tools the request's wording asks for: the app's hook, else tools whose name's verb it writes."""
    if app.hints.action_cues is not None:
        return app.hints.action_cues(request)
    written = set(re.findall(r"[a-z]+", mask_quoted(request, " ").lower()))
    verbs = {*_BASE_ACTIONS, *_CUE_VERBS, *app.hints.action_words}
    return {tool.name for tool in app.tools if any(verb in written for verb in _name_verbs(tool.name, verbs))}


def _name_verbs(tool_name: str, verbs: set[str]) -> tuple[str, ...]:
    """The verb words of a tool name: "add_task" gives add, "expense_delete" gives delete; a name with
    no known verb falls back to its first word."""
    words = tool_name.split("_")
    return tuple(dict.fromkeys(word for word in words if word in verbs)) or (words[0],)


def _offered_dates(request: str, today: date | None) -> set[date]:
    if today is None:
        return set()
    return {value for _, value in date_candidates(request, today)}


def _as_date(value: object) -> date | None:
    if isinstance(value, date):
        return value
    if isinstance(value, str):
        try:
            return date.fromisoformat(value)
        except ValueError:
            return None
    return None


def _item_has_evidence(app: App, kind: str, value: object, request: str, state: object,
                       today: date | None) -> bool:
    if isinstance(value, bool):
        return False
    if app.hints.has_reference is not None:
        return app.hints.has_reference(kind, value, request, state, today)
    if kind in app.item_options:
        return value in [item for _, item in app.item_options[kind](state)]
    return isinstance(value, (str, int))


def _arguments_have_evidence(app: App, tool: Tool, args: Mapping[str, object], request: str,
                             state: object | None, today: date | None) -> bool:
    """Whether every argument is backed by the request (and, with state, by the state's items)."""
    arg_by_name = {arg.name: arg for arg in tool.args}
    if set(args) - set(arg_by_name):
        return False
    for arg in tool.args:
        if arg.is_required and arg.name not in args:
            return False
    offered_dates = _offered_dates(request, today)
    for name, value in args.items():
        arg = arg_by_name[name]
        if arg.kind == "text":
            if not isinstance(value, str) or not has_phrase(request, value, app.hints):
                return False
        elif arg.kind == "date":
            day = _as_date(value)
            if day is None:
                return False
            if today is not None and day not in offered_dates:
                return False
        elif state is None:
            if not isinstance(value, (str, int)) or isinstance(value, bool):
                return False
        elif not _item_has_evidence(app, arg.kind, value, request, state, today):
            return False
    return True


def _mask_for_pronoun(clause: str, pronoun: re.Pattern[str]) -> str:
    """Mask quoted strings and unquoted new-item titles so pronouns inside them are not rewritten.

    In an add/create/make/new clause, a pronoun right after the verb ("add it with no due date",
    "make it january 9") targets the item and stays visible; otherwise the text after the verb is a
    new title ("add fix its brakes") and is masked. In a rename/retitle/change ... to clause, the
    new title after "to" is masked while the target before "to" stays visible.
    """
    masked = mask_quoted(clause)
    add = _ADD_CLAUSE.match(masked)
    if add is not None and pronoun.match(masked, add.end()) is None:
        return masked[:add.end()] + "x" * (len(masked) - add.end())
    rename = _RENAME_TO.search(masked)
    if rename is not None:
        return masked[:rename.end()] + "x" * (len(masked) - rename.end())
    return masked


def _rewrite_pronoun(clause: str, name: str, nouns: str | tuple[str, ...],
                     follow_words: tuple[str, ...]) -> str | None:
    pronoun = _pronoun(nouns, follow_words)
    masked = _mask_for_pronoun(clause, pronoun)
    if not pronoun.search(masked):
        return None
    parts: list[str] = []
    start = 0
    for match in pronoun.finditer(masked):
        parts.append(clause[start:match.start()])
        parts.append(name)
        start = match.end()
    parts.append(clause[start:])
    return "".join(parts)


def _has_pronoun(clause: str, nouns: str | tuple[str, ...], follow_words: tuple[str, ...]) -> bool:
    pronoun = _pronoun(nouns, follow_words)
    return pronoun.search(_mask_for_pronoun(clause, pronoun)) is not None


ItemNames = list[tuple[str, object]]


def _item_name(names: ItemNames, value: object) -> str | None:
    if value is None:
        return None
    return next((name for name, item in names if item == value), None)


def _item_reference(names: ItemNames, value: object) -> str | None:
    """The item's name, with its id when another item has the same name."""
    name = _item_name(names, value)
    if name is None:
        return None
    if sum(1 for other, _ in names if other == name) > 1:
        return f"{name} (id {value})"
    return name


def _item_references(names: ItemNames) -> list[tuple[str, object]]:
    references = [(_item_reference(names, value), value) for _, value in names]
    references.sort(key=lambda item: len(item[0]), reverse=True)
    return references


def _context_only_item(clause: str, names: ItemNames) -> tuple[object, bool] | None:
    """A clause that only names an item, or names it then asserts its state, as (value, is_bare).

    Duplicate names without an id stay unresolved.
    """
    cleaned = _FILLER.sub("", clause.strip()).strip().strip(" .,:;!?")
    lower = cleaned.lower()
    for reference, value in _item_references(names):
        if not lower.startswith(reference.lower()):
            continue
        end = len(reference)
        if len(cleaned) > end and (cleaned[end].isalnum() or cleaned[end] == "_"):
            continue
        rest = cleaned[end:].lstrip(" ,:;-")
        if not rest:
            return value, True
        word = rest.split(maxsplit=1)[0].strip(".,:;!?").lower()
        if word in _STATUS_STARTERS:
            return value, False
    return None


def split_request(request: str, app: App | AppSpec | str | None = None) -> list[str]:
    """Split on explicit clause boundaries outside quotes, keeping ordinary titles whole.

    app (an App, spec or registry name; None is the todo app) adds its hints.action_words to the
    verbs that open a clause.
    """
    masked = mask_quoted(request)
    parts: list[str] = []
    start = 0
    for boundary in _clause_break(effective_hints(_app_of(app)).action_words).finditer(masked):
        part = request[start:boundary.start()].strip()
        if part:
            parts.append(part)
        start = boundary.end()
    tail = request[start:].strip()
    if tail:
        parts.append(tail)
    return parts if len(parts) >= 2 else [request]


def _json_arg(value: object) -> object:
    return value.isoformat() if isinstance(value, date) else value


def _call_payload(call: Call | Mapping[str, object]) -> dict[str, object]:
    if isinstance(call, Call):
        return call.as_json()
    tool = call.get("tool")
    args = call.get("args")
    if not isinstance(tool, str) or not isinstance(args, Mapping):
        raise ValueError(f"known case call must have a string tool and object args, got {call!r}")  # noqa: TRY004
    return {"tool": tool, "args": {name: _json_arg(value) for name, value in args.items()}}


class KnownCaseStore:
    """JSON-file map from normalized request text to a saved list of tool calls.

    Exact lookup wins first. Fuzzy lookup (off by default; pass fuzzy=True or threshold) matches
    with SequenceMatcher ratio on normalized request text after requiring matching action cues,
    overlapping content words and request evidence for every saved argument. It accepts a hit only
    when the best score is at least the threshold and beats the runner-up by _FUZZY_MARGIN, so
    ambiguous near-ties fall through instead of guessing.
    """

    def __init__(self, path: Path | str, fuzzy: bool = False, threshold: float | None = None):
        self.path = Path(path)
        self.fuzzy = fuzzy or threshold is not None
        self.threshold = DEFAULT_FUZZY_THRESHOLD if threshold is None else threshold
        if not 0.0 <= self.threshold <= 1.0:
            raise ValueError(f"fuzzy threshold must be in [0, 1], got {self.threshold!r}")
        self._cases: dict[str, list[dict[str, object]]] = {}
        self.load()

    def load(self) -> None:
        if not self.path.exists():
            self._cases = {}
            return
        try:
            raw = json.loads(self.path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as error:
            raise ValueError(f"cannot load known cases from {self.path}: {error}") from error
        if not isinstance(raw, Mapping):
            raise ValueError(f"known cases in {self.path} must be a JSON object")  # noqa: TRY004
        cases: dict[str, list[dict[str, object]]] = {}
        for request, raw_calls in raw.items():
            if not isinstance(request, str) or not isinstance(raw_calls, list):
                raise ValueError(f"known cases in {self.path} must map requests to lists of calls")  # noqa: TRY004
            cases[_normalize(request)] = [self._load_call(call) for call in raw_calls]
        self._cases = cases

    def _load_call(self, raw: object) -> dict[str, object]:
        if not isinstance(raw, Mapping):
            raise ValueError(f"known case call in {self.path} must be an object")  # noqa: TRY004
        tool = raw.get("tool")
        args = raw.get("args")
        if not isinstance(tool, str) or not isinstance(args, Mapping):
            raise ValueError(f"known case call in {self.path} must have a string tool and object args")  # noqa: TRY004
        return {"tool": tool, "args": dict(args)}

    def lookup(self, request: str, *, today: date | None = None,
               app: App | AppSpec | str | None = None) -> list[Call] | None:
        self.load()
        normalized = _normalize(request)
        payloads = self._cases.get(normalized)
        if payloads is not None:
            if not self._payloads_have_evidence(payloads, request, today, app):
                return None
        elif self.fuzzy:
            payloads = self._fuzzy_lookup(request, normalized, today, app)
        if payloads is None:
            return None
        return [Call(str(call["tool"]), dict(call["args"]), 1.0) for call in payloads]

    def _payloads_have_evidence(self, payloads: list[dict[str, object]], request: str,
                                today: date | None, app: App | AppSpec | str | None) -> bool:
        resolved = _app_of(app)
        tools_by_name = {tool.name: tool for tool in resolved.tools}
        for payload in payloads:
            tool = tools_by_name.get(str(payload["tool"]))
            if tool is None:
                return False
            args = payload["args"]
            if not isinstance(args, Mapping):
                return False
            if not _arguments_have_evidence(resolved, tool, args, request, None, today):
                return False
        return True

    def _fuzzy_lookup(self, request: str, normalized: str, today: date | None,
                      app: App | AppSpec | str | None) -> list[dict[str, object]] | None:
        # shortcut: linear scan over all saved cases; upgrade to an index if the store grows large.
        resolved = _app_of(app)
        request_tools = _action_cues(resolved, request)
        request_content = _content_words(request, resolved)
        candidates = []
        for candidate, payloads in self._cases.items():
            if _action_cues(resolved, candidate) != request_tools:
                continue
            candidate_content = _content_words(candidate, resolved)
            union = request_content | candidate_content
            overlap = 1.0 if not union else len(request_content & candidate_content) / len(union)
            if overlap < _FUZZY_CONTENT_JACCARD:
                continue
            if not self._payloads_have_evidence(payloads, request, today, app):
                continue
            candidates.append((SequenceMatcher(None, normalized, candidate).ratio(), candidate))
        candidates.sort(reverse=True)
        if not candidates or candidates[0][0] < self.threshold:
            return None
        if len(candidates) > 1 and candidates[0][0] - candidates[1][0] < _FUZZY_MARGIN:
            return None
        return self._cases[candidates[0][1]]

    def __len__(self) -> int:
        self.load()
        return len(self._cases)

    def save(self, request: str, calls: Sequence[Call | Mapping[str, object]]) -> None:
        self.load()
        self._cases[_normalize(request)] = [_call_payload(call) for call in calls]
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            self.path.write_text(json.dumps(self._cases, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        except OSError as error:
            raise ValueError(f"cannot save known cases to {self.path}: {error}") from error


class ReasoningAgent:
    """Wrap an Agent with known-case replay, conservative splitting, pronoun context and plan search."""

    def __init__(self, agent: Agent, app: App | AppSpec | str | None = None,
                 known_cases: KnownCaseStore | None = None,
                 split: bool = True, search: bool = False,
                 search_depth: int = 1, search_width: int = 3):
        if search_depth < 1:
            raise ValueError(f"search_depth must be at least 1, got {search_depth!r}")
        if search_width < 1:
            raise ValueError(f"search_width must be at least 1, got {search_width!r}")
        self.agent = agent
        self.app = _app_of(app if app is not None else getattr(agent, "app", None))
        self.known_cases = known_cases
        self.split = split
        self.search = search
        self.search_depth = search_depth
        self.search_width = search_width

    def run(self, request: str, state: object, today: date) -> Result:
        known = self._run_known_case(request, state, today)
        if known is not None:
            return known
        clauses = split_request(request, self.app) if self.split else [request]
        if len(clauses) < 2:
            return self._run_agent(request, state, today)
        return self._run_clauses(clauses, state, today, request)

    def _run_agent(self, request: str, state: object, today: date) -> Result:
        result = self.agent.run(request, state, today)
        no_clear_win = "no tool clearly wins" in result.reason or "no clear tool win" in result.reason
        rejected = "rejected" in result.reason and result.pending is not None
        if self.search and result.outcome == "stuck" and (no_clear_win or rejected):
            return self._search_plan(request, result, today)
        return result

    def save_solved(self, request: str, result: Result) -> None:
        """Store a solved result as a known case; other outcomes are ignored."""
        if result.outcome != "done" or self.known_cases is None:
            return
        self.known_cases.save(request, result.calls)

    def _run_known_case(self, request: str, state: object, today: date) -> Result | None:
        if self.known_cases is None:
            return None
        stored_calls = self.known_cases.lookup(request, today=today, app=self.app)
        if stored_calls is None:
            return None
        tools_by_name = {tool.name: tool for tool in self.app.tools}
        replay_state = _copy_state(state)
        calls: list[Call] = []
        try:
            for stored in stored_calls:
                call = self._with_typed_args(stored)
                tool = tools_by_name.get(call.tool)
                if tool is None:
                    return None
                if not _arguments_have_evidence(self.app, tool, call.args, request, replay_state, today):
                    return None
                replay_state = self.app.run(replay_state, call.tool, call.args)
                calls.append(call)
        except APP_REJECTIONS:
            return None
        return Result("done", replay_state, calls, reason="known case")

    def _with_typed_args(self, call: Call) -> Call:
        tool = next((tool for tool in self.app.tools if tool.name == call.tool), None)
        if tool is None:
            return call
        kind_by_arg = {arg.name: arg.kind for arg in tool.args}
        args: dict[str, object] = {}
        for name, value in call.args.items():
            if kind_by_arg.get(name) == "date" and isinstance(value, str):
                try:
                    value = date.fromisoformat(value)
                except ValueError:
                    pass
            args[name] = value
        return Call(call.tool, args, call.confidence)

    def _search_plan(self, request: str, stuck: Result, today: date) -> Result:
        backend = getattr(self.agent, "backend", None)
        if backend is None:
            return stuck
        decision = next((item for item in reversed(backend.trace) if item.question == TOOL_QUESTION), None)
        if decision is None:
            return stuck
        tool_by_label = {f"{tool.name}: {tool.description}": tool for tool in self.app.tools}
        ranked = [
            (decision.probs[index], index, tool_by_label[option])
            for index, option in enumerate(decision.options)
            if option in tool_by_label
        ]
        ranked.sort(key=lambda item: (-item[0], item[1]))
        tools = [(probability, tool) for probability, _, tool in ranked[:self.search_width]]
        rejected = stuck.pending if "rejected" in stuck.reason else None
        root_snapshot = self.app.snapshot(stuck.state)
        beam = [_Plan([], stuck.state, 0.0)]
        best: _Plan | None = None
        for _ in range(self.search_depth):
            next_beam: list[_Plan] = []
            for node in beam:
                before_snapshot = self.app.snapshot(node.state)
                model_state = self.agent._model_state(request, node.state, [*stuck.calls, *node.calls])
                for probability, tool in tools:
                    call = self._search_call(request, stuck, node, tool, probability, rejected,
                                             backend, model_state, today)
                    if call is None:
                        continue
                    try:
                        simulated = self._simulate(node.state, call)
                    except APP_REJECTIONS:
                        continue
                    after_snapshot = self.app.snapshot(simulated)
                    if after_snapshot == before_snapshot or after_snapshot == root_snapshot:
                        continue
                    plan_calls = [*node.calls, call]
                    score = backend.noul(
                        self.agent._model_state(request, simulated, [*stuck.calls, *plan_calls]),
                        DONE_QUESTION)
                    plan = _Plan(plan_calls, simulated, score)
                    next_beam.append(plan)
                    if score >= self.agent.settings.done_at and (
                            best is None or score > best.done_score):
                        best = plan
            if not next_beam:
                break
            next_beam.sort(key=lambda plan: -plan.done_score)
            beam = next_beam[:self.search_width]
        if best is None:
            return stuck
        state = stuck.state
        applied: list[Call] = []
        for call in best.calls:
            try:
                state = self.app.run(state, call.tool, call.args)
            except APP_REJECTIONS as error:
                if not applied:
                    return stuck
                # Earlier calls of the plan ran: report them, with the state they made.
                return Result("stuck", state, [*stuck.calls, *applied],
                              reason=f"the app rejected the call: {error}", pending=call)
            applied.append(call)
        return Result("done", state, [*stuck.calls, *best.calls], reason="search")

    def _simulate(self, state: object, call: Call) -> object:
        """The state after a call tried for a plan, without touching the real state or anything outside it."""
        return self.app.run(_copy_state(state), call.tool, call.args)

    def _search_call(self, request: str, stuck: Result, node: _Plan, tool: Tool, probability: float,
                     rejected: Call | None, backend: Backend, model_state: State, today: date) -> Call | None:
        prior_calls = [*stuck.calls, *node.calls]
        options_by_arg = {
            arg.name: value_options(arg, request, node.state, today, self.app.item_options, self.app.hints)
            for arg in tool.args
        }
        kind_by_arg = {arg.name: arg.kind for arg in tool.args}
        barred = {
            (name, value)
            for call in prior_calls
            if call.tool == tool.name
            for name, value in call.args.items()
            if kind_by_arg.get(name) != "date"
        }
        filled = fill(backend, model_state, options_by_arg, tool, barred, self.agent.settings.fill)
        call = Call(tool.name, filled.args, probability * filled.confidence)
        if rejected is not None and call.tool == rejected.tool and call.args == rejected.args:
            return None
        gated = self.agent._gate(tool, call, filled.missing, filled.uncertain, node.state, prior_calls)
        return None if isinstance(gated, Result) else call

    def _item_names(self, state: object) -> ItemNames:
        return self.app.hints.item_names(state)

    def _latest_item(self, calls: Sequence[Call], before: ItemNames, after: ItemNames) -> object | None:
        """The context item the last call touched: an argument of the context kind, or the item an
        add-risk call created (the one named by one of its text values, else the newest)."""
        kind = self.app.hints.context_kind
        tools_by_name = {tool.name: tool for tool in self.app.tools}
        old_values = [value for _, value in before]
        new_items = [(name, value) for name, value in after if value not in old_values]
        for call in reversed(calls):
            tool = tools_by_name.get(call.tool)
            if tool is None:
                continue
            item_arg = next((arg.name for arg in tool.args if arg.kind == kind), None)
            if item_arg is not None:
                value = call.args.get(item_arg)
                if value is not None and not isinstance(value, bool):
                    return value
            elif tool.risk == "add":
                written = {value for value in call.args.values() if isinstance(value, str)}
                matching = [item for item in new_items if item[0] in written] or new_items
                if matching:
                    return matching[-1][1]
        return None

    @staticmethod
    def _context_reference(names: ItemNames, value: object, context_name: str | None) -> str | None:
        if value is not None:
            return _item_reference(names, value)
        if context_name is None:
            return None
        matches = [item for name, item in names if name.strip().lower() == context_name.strip().lower()]
        if len(matches) > 1:
            return None
        if len(matches) == 1:
            return _item_reference(names, matches[0])
        return context_name

    def _run_clauses(self, clauses: list[str], state: object, today: date, request: str) -> Result:
        """Run each clause on the state the one before left and return the whole plan; a plan that
        pauses for the user returns state as it came in, with no calls."""
        hints = effective_hints(self.app)
        noun = hints.context_kind
        tracks_items = noun is not None and hints.item_names is not None
        nouns = _pronoun_nouns(noun, hints.item_nouns) if tracks_items else ()
        proposed: list[Call] = []
        needs_confirm = False
        # App.run returns a new state, so clauses run on state itself never change it.
        current_state = state
        context_value: object | None = None
        context_name: str | None = None
        restated: tuple[object, str] | None = None  # (item, tool) of a call a pronoun clause may repeat
        last_index = len(clauses) - 1
        for index, clause in enumerate(clauses):
            names = self._item_names(current_state) if tracks_items else []
            reference = self._context_reference(names, context_value, context_name) if tracks_items else None
            rewritten = (_rewrite_pronoun(clause, reference, nouns, hints.pronoun_follow_words) or clause
                         if reference is not None else clause)
            context = _context_only_item(rewritten, names) if tracks_items else None
            new_name = (hints.new_item_name(rewritten)
                        if tracks_items and hints.new_item_name is not None
                        and context is None and context_name is None else None)
            if (
                index == 0
                and index < last_index
                and context is None
                and new_name is None
                and not _action_word(hints.action_words).search(clause)
                and re.search(re.escape(clause) + r",\s*so\s+", request, re.IGNORECASE)
            ):
                continue
            if context is not None and context[1] and index < last_index:
                context_value = context[0]
                context_name = None
                continue
            if new_name is not None and index < last_index:
                context_value = None
                context_name = new_name
                continue
            if (
                restated is not None
                and restated[0] == context_value
                and _has_pronoun(clause, nouns, hints.pronoun_follow_words)
                and hints.restatements[restated[1]](clause)
            ):
                continue
            result = self._run_agent(rewritten, current_state, today)
            if result.outcome == "ask" and result.pending is not None:
                paused = self._pause(result, proposed, state, tuple(clauses[index + 1:]))
                if paused is not None:
                    return paused
                simulated = self._simulate_pending(result)
                if simulated is None:
                    # The app would refuse the call: stop at this ask, still applying nothing.
                    return Result("ask", state, [], reason=result.reason, ask_for=list(result.ask_for),
                                  pending=result.pending, planned_calls=[*proposed, *result.calls],
                                  remaining_clauses=tuple(clauses[index + 1:]))
                result = simulated
                needs_confirm = True
            elif result.outcome != "done":
                return self._run_unsplit(request, state, today)
            proposed.extend(result.calls)
            if result.calls and tracks_items:
                after = self._item_names(result.state)
                value = self._latest_item(result.calls, names, after)
                last_tool = result.calls[-1].tool
                if value is not None and _item_name(after, value) is not None:
                    context_value = value
                    context_name = None
                    restated = (value, last_tool) if last_tool in hints.restatements else None
                elif value is not None:
                    context_value = None
                    context_name = None
                    restated = None
            elif context is not None:
                context_value = context[0]
                context_name = None
                restated = None
            elif new_name is not None:
                context_value = None
                context_name = new_name
                restated = None
            current_state = result.state
        if needs_confirm:
            return Result("ask", state, [], reason="not sure enough for this risk", pending=proposed[0],
                          planned_calls=proposed)
        return Result("done", current_state, proposed, reason="split")

    @staticmethod
    def _pause(result: Result, proposed: list[Call], state: object,
               remaining: tuple[str, ...]) -> Result | None:
        """The ask that pauses the plan when the clause misses a required value, else None."""
        if not [name for name in result.ask_for if name not in result.pending.args]:
            return None
        return Result("ask", state, [], reason=result.reason, ask_for=list(result.ask_for),
                      pending=result.pending, planned_calls=[*proposed, *result.calls],
                      remaining_clauses=remaining)

    def _simulate_pending(self, result: Result) -> Result | None:
        """The clause's result with its pending call simulated on a copy, or None if the app rejects it."""
        try:
            after = self.app.run(_copy_state(result.state), result.pending.tool, result.pending.args)
        except APP_REJECTIONS:
            return None
        return Result("done", after, [*result.calls, result.pending], reason=result.reason)

    def _run_unsplit(self, request: str, state: object, today: date) -> Result:
        """A clause that relies on context from the full sentence: run the original request instead."""
        fallback = self._run_agent(request, state, today)
        if fallback.outcome == "done":
            return fallback
        # A fallback that asks or declines must not commit calls made before it stopped.
        return Result(fallback.outcome, state, [], reason=fallback.reason,
                      ask_for=fallback.ask_for, pending=fallback.pending)
