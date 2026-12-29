"""How people talk about the to-do app: the LanguageHints the shared reasoning code reads.

Moved out of reasoning.py so the shared code holds no to-do tool names or task fields.
State is read through its tasks attribute only, so a state of another app gives no tasks.
"""

from __future__ import annotations

import re
from datetime import date

from musdk.contract.schema import LanguageHints
from musdk.runtime.candidates import content_words, has_phrase, mask_quoted
from musdk.runtime.dates import date_candidates

_REOPEN = re.compile(
    r"\b(?:reopen|undo)\b|\bopen\s+(?:it\s+)?again\b|\bmark\s+it\s+open(?:\s+again)?\b"
)
_NEGATED_DONE = re.compile(
    r"\b(?:not|isn't|is not|aren't|are not|wasn't|was not)\s+(?:done|finished|complete|completed)\b"
)
_RETRACTED_DONE = re.compile(
    r"\b(?:marked|ticked|checked)(?:\s+it)?\s+(?:as\s+)?(?:done|off)[^,.;]*"
    r"\b(?:too early|by mistake|accidentally)\b"
)
_DONE_BY = re.compile(r"\b(?:be\s+)?done\s+(?:by|on|at)\b")
_CLEAR_DUE_PATTERNS = (
    re.compile(r"\b(?:clear|remove|delete|drop|erase)\b(?:\s+[a-z0-9']+){0,4}\s+(?:due|deadline)\b"),
    re.compile(r"\b(?:due|deadline)\b(?:\s+[a-z0-9']+){0,4}\s+(?:clear|remove|delete|drop|erase|off)\b"),
    re.compile(r"\btake\b(?:\s+[a-z0-9']+){0,4}\s+(?:due|deadline)\b(?:\s+[a-z0-9']+){0,2}\s+off\b"),
    re.compile(r"\b(?:doesn't|does not|don't|do not|no longer)\s+needs?\s+a?\s*(?:due|deadline)\b"),
)
_ORDINAL_INDEXES = {
    "first": 0, "1st": 0, "second": 1, "2nd": 1, "third": 2, "3rd": 2,
    "fourth": 3, "4th": 3, "fifth": 4, "5th": 4,
}
_NEED_TO = re.compile(
    r"^\s*(?:(?:i|we|you)\s+)?(?:need|want|have|got)\s+to\s+(?P<title>[^,.;]+?)"
    r"(?=\s+(?:before|after|because|but|so|when|while)\b|[,.;]|$)",
    re.IGNORECASE,
)
_COMPLETION = re.compile(
    r"\btick\b.*\boff\b|\b(?:mark|check)\b.*\b(?:done|off)\b|\b(?:complete|finish)\b", re.IGNORECASE
)
_CLEAR_IT = re.compile(
    r"\b(?:clear|remove|drop|erase)\b(?:\s+[a-z0-9']+){0,3}\s+(?:it|that|this|them|its)\b", re.IGNORECASE
)


def _tasks(state: object) -> tuple:
    return tuple(getattr(state, "tasks", ()))


def task_names(state: object) -> list[tuple[str, object]]:
    """Every task as (title, id), for pronoun context."""
    return [(task.title, task.id) for task in _tasks(state)
            if isinstance(task.title, str) and task.title.strip()]


def task_has_reference(kind: str, value: object, request: str, state: object, today: date | None) -> bool:
    """Whether the request points at the task: its title, id, title words, due date or position."""
    if kind != "task" or not isinstance(value, int) or isinstance(value, bool):
        return False
    tasks = _tasks(state)
    task = next((item for item in tasks if item.id == value), None)
    if task is None:
        return False
    if isinstance(task.title, str) and has_phrase(request, task.title, HINTS):
        return True
    id_pattern = rf"(?<![\w])(?:(?:task|id|no\.?)\s*#?\s*{value}|#\s*{value})(?!\d)"
    if re.search(id_pattern, request, re.IGNORECASE):
        return True
    if isinstance(task.title, str) and (
            content_words(task.title, HINTS.command_words) & content_words(request, HINTS.command_words)):
        return True
    if isinstance(task.due, date) and today is not None and task.due in {
            day for _, day in date_candidates(request, today)}:
        return True
    position = next(index for index, item in enumerate(tasks) if item.id == value)
    unquoted = mask_quoted(request, " ").lower()
    for ordinal, index in _ORDINAL_INDEXES.items():
        if re.search(rf"\b{ordinal}\b", unquoted) and position == index:
            return True
    return bool(re.search(r"\blast\b", unquoted) and position == len(tasks) - 1)


def action_cues(request: str) -> set[str]:
    """The to-do tools the wording asks for, so fuzzy known cases keep the same action."""
    text = mask_quoted(request, " ").lower()
    tools: set[str] = set()
    has_due = re.search(r"\b(?:due|deadline)\b", text) is not None
    if _DONE_BY.search(text):
        tools.add("set_due_date")
    text = _NEGATED_DONE.sub(" ", text)
    text = _RETRACTED_DONE.sub(" ", text)
    text = _DONE_BY.sub(" ", text)
    if _REOPEN.search(text):
        tools.add("reopen_task")
        text = _REOPEN.sub(" ", text)
    cleared = False
    for pattern in _CLEAR_DUE_PATTERNS:
        if pattern.search(text):
            cleared = True
            text = pattern.sub(" ", text)
    if cleared:
        tools.add("clear_due_date")
        text = re.sub(r"\b(?:remove|drop|clear|erase)\s+(?:it|that)\b", " ", text)
    if re.search(r"\b(?:add|adding)\b", text):
        tools.add("add_task")
    if re.search(r"\b(?:complete|finish|finished|done|tick|ticked|marked|mark|check)\b", text):
        tools.add("complete_task")
    if re.search(r"\brename\b", text):
        tools.add("rename_task")
    if re.search(r"\bchange\b", text):
        tools.add("set_due_date" if has_due else "rename_task")
    if re.search(r"\b(?:set|push|postpone|move|reschedule|schedule)\b", text):
        tools.add("set_due_date")
    if re.search(r"\b(?:delete|drop|erase|remove)\b", text):
        tools.add("delete_task")
    return tools


def new_task_title(clause: str) -> str | None:
    """The title of a task a clause only announces: "I need to buy stamps"."""
    match = _NEED_TO.search(clause)
    if match is None:
        return None
    title = match.group("title").strip().strip(".,;:!?")
    return title or None


HINTS = LanguageHints(
    action_words=("book", "buy", "call", "pay", "check", "complete", "done", "finish", "mark", "postpone",
                  "push", "reopen", "schedule", "tick", "undo"),
    item_nouns=("task", "item", "todo"),
    command_words=frozenset({
        "complete", "finish", "done", "tick", "mark", "check", "reopen", "undo", "call", "push", "postpone",
        "schedule", "task", "tasks", "todo",
    }),
    pronoun_follow_words=("due", "done", "off"),
    title_boundary_words=("due",),
    title_before_blockers=("off", "tick", "mark", "marked", "complete", "completed", "delete", "deleted",
                           "reopen", "reopened", "clear", "cleared", "remove", "removed", "finish",
                           "finished", "of", "on", "rid of"),
    title_after_blockers=("is", "are", "was", "were", "has", "have", "had", "need", "needs", "should",
                          "done", "sorted", "finished", "already"),
    context_kind="task",
    item_names=task_names,
    has_reference=task_has_reference,
    action_cues=action_cues,
    new_item_name=new_task_title,
    restatements={
        "complete_task": lambda clause: _COMPLETION.search(clause) is not None,
        "clear_due_date": lambda clause: _CLEAR_IT.search(clause) is not None,
    },
)
