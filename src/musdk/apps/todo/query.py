"""Deterministic read-only answers to common natural-language questions about a to-do state.

Code recognizes a fixed set of query patterns and formats the matching tasks. Anything else returns
None so the caller can hand it to the model loop. State is never changed.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from datetime import date, timedelta

from musdk.apps.todo import Task, TodoState
from musdk.runtime.dates import date_candidates

_COMPLETED_TODAY = re.compile(
    r"\b(?:what|which|how\s+many)\b.*\b(?:did\s+i|have\s+i)\b.*"
    r"\b(?:finish|complete|check(?:ed)?\s+off|tick(?:ed)?\s+off)\w*\b"
)
_TODAY_OR_TONIGHT = re.compile(r"\b(?:today|tonight)\b")
_THIS_WEEK = re.compile(r"\bthis\s+week\b")
_NEXT_WEEK = re.compile(r"\bnext\s+week\b")

_DUE_QUERY_PATTERNS = (
    re.compile(r"\bwhat(?:'s|\s+is)\s+the\s+due\s+date\s+(?:of|for)\s+(.+?)\s*[?.!]*$", re.IGNORECASE),
    re.compile(r"\bwhat(?:'s|\s+is)\s+(.+?)['’]s\s+due\s+date\s*[?.!]*$", re.IGNORECASE),
    re.compile(r"\bwhen(?:'s|\s+is|\s+are)?\s+(.+?)\s+(?:due|due\s+date)\s*[?.!]*$", re.IGNORECASE),
    re.compile(r"\bwhen\s+(.+?)\s+is\s+due\s*[?.!]*$", re.IGNORECASE),
)
_ABOUT_QUERY = re.compile(
    r"\b(?:do\s+i\s+have|have\s+i\s+got|is\s+there|are\s+there)\s+"
    r"(?:anything|any\s+tasks?|any\s+to-?dos?|something|any)\s+"
    r"(?:about|related\s+to|for|with)\s+(.+?)\s*[?.!]*$",
    re.IGNORECASE,
)
_HOW_MANY = re.compile(r"^(?:so\s+|and\s+)?how\s+many\b")
_OPEN_WORDS = re.compile(r"\b(?:open|unfinished|incomplete|pending|remaining|undone|not\s+done)\b")
_DONE_WORDS = re.compile(r"\b(?:done|completed?|finished|closed)\b")
_ALL_WORDS = re.compile(r"\b(?:all|every|everything)\b")

_QUERY_MARKER = re.compile(
    r"\b(?:what|which|show|list|display|anything|any|do\s+i\s+have|have\s+i\s+got|"
    r"tell\s+me|give\s+me|see)\b"
)
_PLAN_RELEVANCE = re.compile(
    r"\b(?:due|planned|plan|scheduled|agenda|tasks?|to-?dos?|items?|have|anything|list)\b"
)
_MUTATION_WORD = re.compile(
    r"\b(?:add|create|delete|remove|complete|finish|rename|set|clear|mark|reopen|"
    r"move|push|postpone|schedule|tick)\b"
)
_LIST_TRIGGER = re.compile(r"\b(?:show|list|display|give\s+me|what\s+are|what's|what\s+is|which)\b")
_TASK_WORD = re.compile(r"\b(?:tasks?|to-?dos?|items?)\b")
_ALL_QUERY = (
    re.compile(r"\bwhat\s+tasks?\s+do\s+i\s+have\b"),
    re.compile(r"\b(?:show|list|display|give\s+me)\b.*\b(?:tasks?|to-?dos?|items?|list)\b"),
    re.compile(r"\bwhat(?:'s|\s+is)\s+on\s+my\s+(?:list|to-?do\s+list)\b"),
)


@dataclass(frozen=True)
class _DateScope:
    start: date
    end: date
    description: str


@dataclass(frozen=True)
class _ScopeLookup:
    scope: _DateScope | None = None
    clarification: str | None = None


def answer_query(request: str, state: TodoState, today: date) -> str | None:
    """Answer a recognized read-only question about the to-do state, or return None."""
    text = " ".join(request.split())
    if not text:
        return None
    lower = text.lower()

    if _is_completed_today(lower):
        return _answer_completed_today(state)

    due_title = _due_title(text)
    if due_title is not None:
        return _answer_when_due(state, due_title)

    about_topic = _about_topic(text)
    if about_topic is not None:
        return _answer_about(state, about_topic)

    if _HOW_MANY.match(lower):
        return _answer_count(text, lower, state, today)

    if _is_date_query(lower):
        lookup = _date_scope(text, lower, today)
        if lookup.clarification:
            return lookup.clarification
        if lookup.scope is not None:
            return _answer_due_scope(state, lookup.scope)

    list_status = _list_status(lower)
    if list_status is not None:
        return _answer_status_list(state, list_status)

    if _is_all_tasks_query(lower):
        return _answer_status_list(state, "all")

    return None


def _is_completed_today(lower: str) -> bool:
    return bool(_COMPLETED_TODAY.search(lower) and _TODAY_OR_TONIGHT.search(lower))


def _due_title(text: str) -> str | None:
    for pattern in _DUE_QUERY_PATTERNS:
        match = pattern.search(text)
        if not match:
            continue
        title = _clean_title(match.group(1))
        if title:
            return title
    return None


def _about_topic(text: str) -> str | None:
    match = _ABOUT_QUERY.search(text)
    if not match:
        return None
    topic = _clean_title(match.group(1))
    return topic or None


def _clean_title(raw: str) -> str:
    title = raw.strip().strip("'\"“”‘’").strip()
    title = re.sub(
        r"^(?:the\s+)?(?:task|todo|item)\s+(?:called\s+|titled\s+|named\s+)?",
        "",
        title,
        flags=re.IGNORECASE,
    )
    return title.strip(" ?.!'\"")


def _answer_when_due(state: TodoState, title: str) -> str:
    if title.lower() in {"it", "that", "this", "them", "one"}:
        return "Which task do you mean?"
    matches = _matching_tasks(state, title)
    if not matches:
        return f"No task matches '{title}'."
    if len(matches) > 1:
        options = "; ".join(f"{task.title} (id {task.id})" for task in matches)
        return f"Which task do you mean: {options}?"
    task = matches[0]
    if task.due is None:
        return f"{task.title} has no due date."
    return f"{task.title} is due on {task.due.isoformat()} ({task.due.strftime('%A')})."


def _matching_tasks(state: TodoState, title: str) -> list[Task]:
    needle = title.strip().lower()
    if not needle:
        return []
    exact = [task for task in state.tasks if task.title.strip().lower() == needle]
    if exact:
        return exact
    return [task for task in state.tasks if needle in task.title.lower()]


def _answer_about(state: TodoState, topic: str) -> str:
    needle = topic.strip().lower()
    matches = [task for task in state.tasks if needle in task.title.lower()]
    if not matches:
        return f"No tasks about '{topic}'."
    body = "; ".join(_describe(task) for task in matches)
    return f"Tasks about '{topic}': {body}."


def _answer_completed_today(state: TodoState) -> str:
    done = [task for task in state.tasks if task.is_done]
    lead = "Completion dates are not tracked, so I can't tell what you finished today."
    if not done:
        return f"{lead} No tasks are done."
    body = "; ".join(_describe(task) for task in done)
    return f"{lead} Done tasks: {body}."


def _answer_count(text: str, lower: str, state: TodoState, today: date) -> str:
    status = _status_from_words(lower)
    lookup = _date_scope(text, lower, today)
    if lookup.clarification:
        return lookup.clarification

    if lookup.scope is not None:
        scope = lookup.scope
        in_scope = [
            task
            for task in state.tasks
            if task.due is not None
            and scope.start <= task.due <= scope.end
            and (task.is_done if status == "done" else not task.is_done)
        ]
        kind = "done" if status == "done" else "open"
        noun = "done task" if kind == "done" else "open task"
        return f"You have {_quantity(len(in_scope), noun)} due {scope.description}."

    if status == "open":
        count = sum(not task.is_done for task in state.tasks)
        return f"You have {_quantity(count, 'open task')}."
    if status == "done":
        count = sum(task.is_done for task in state.tasks)
        return f"You have {_quantity(count, 'done task')}."
    total = len(state.tasks)
    if total == 0:
        return "You have no tasks."
    open_count = sum(not task.is_done for task in state.tasks)
    done_count = total - open_count
    return (
        f"You have {_quantity(total, 'task')} "
        f"({open_count} open, {done_count} done)."
    )


def _status_from_words(lower: str) -> str:
    if _OPEN_WORDS.search(lower):
        return "open"
    if _DONE_WORDS.search(lower):
        return "done"
    return "all"


def _answer_status_list(state: TodoState, status: str) -> str:
    if status == "open":
        tasks = [task for task in state.tasks if not task.is_done]
        label, empty = "Open tasks", "No open tasks."
    elif status == "done":
        tasks = [task for task in state.tasks if task.is_done]
        label, empty = "Done tasks", "No done tasks."
    else:
        tasks = list(state.tasks)
        label, empty = "All tasks", "No tasks."
    if not tasks:
        return empty
    body = "; ".join(_describe(task) for task in tasks)
    return f"{label}: {body}."


def _is_date_query(lower: str) -> bool:
    if not _QUERY_MARKER.search(lower) or not _PLAN_RELEVANCE.search(lower):
        return False
    return not _MUTATION_WORD.search(lower)


def _date_scope(text: str, lower: str, today: date) -> _ScopeLookup:
    if _THIS_WEEK.search(lower):
        start = today - timedelta(days=today.weekday())
        return _ScopeLookup(_week_scope("this week", start))
    if _NEXT_WEEK.search(lower):
        start = today - timedelta(days=today.weekday()) + timedelta(days=7)
        return _ScopeLookup(_week_scope("next week", start))

    candidates = date_candidates(text, today)
    if not candidates:
        return _ScopeLookup()
    if len(candidates) > 1:
        choices = "; ".join(label for label, _ in candidates)
        return _ScopeLookup(clarification=f"Which date do you mean: {choices}?")
    written, day = candidates[0]
    if written.startswith(("today", "tonight")):
        description = f"today ({day.isoformat()})"
    elif written.startswith("tomorrow"):
        description = f"tomorrow ({day.isoformat()})"
    else:
        description = f"on {day.strftime('%A')} ({day.isoformat()})"
    return _ScopeLookup(_DateScope(day, day, description))


def _week_scope(word: str, start: date) -> _DateScope:
    end = start + timedelta(days=6)
    return _DateScope(start, end, f"{word} ({start.isoformat()} to {end.isoformat()})")


def _answer_due_scope(state: TodoState, scope: _DateScope) -> str:
    tasks = [
        task
        for task in state.tasks
        if not task.is_done and task.due is not None and scope.start <= task.due <= scope.end
    ]
    if not tasks:
        return f"Nothing is due {scope.description}."
    tasks.sort(key=lambda task: (task.due, task.id))
    body = "; ".join(_describe(task) for task in tasks)
    return f"Due {scope.description}: {body}."


def _describe(task: Task) -> str:
    if task.is_done:
        return f"{task.title} (done, due {task.due.isoformat()})" if task.due else f"{task.title} (done)"
    if task.due:
        return f"{task.title} (due {task.due.isoformat()})"
    return f"{task.title} (no due date)"


def _quantity(count: int, noun: str) -> str:
    plural = f"{noun}s"
    if count == 0:
        return f"no {plural}"
    return f"{count} {noun if count == 1 else plural}"


def _list_status(lower: str) -> str | None:
    if not _LIST_TRIGGER.search(lower) or not _TASK_WORD.search(lower):
        return None
    if _MUTATION_WORD.search(lower):
        return None
    if _OPEN_WORDS.search(lower):
        return "open"
    if _DONE_WORDS.search(lower):
        return "done"
    if _ALL_WORDS.search(lower):
        return "all"
    return "all"


def _is_all_tasks_query(lower: str) -> bool:
    if _MUTATION_WORD.search(lower):
        return False
    return any(pattern.search(lower) for pattern in _ALL_QUERY)
