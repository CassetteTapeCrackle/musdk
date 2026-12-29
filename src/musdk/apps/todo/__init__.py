"""A small to-do list app: its tools, its state, and run, which applies one call to a state.

The state is immutable and run returns a new one, so simulate is the same function:
trying a call on a copy never touches the real data.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Mapping
from dataclasses import dataclass, replace
from datetime import date

from musdk.apps.todo import hints as todo_hints
from musdk.contract.schema import App, AppError, Arg, Option, Tool

TASK = Arg("task", "task", value_type="int")

TOOLS = (
    Tool("add_task", "Add a new task, optionally with a due date.", "add",
         (Arg("title", "text"), Arg("due", "date", is_required=False))),
    Tool("complete_task", "Mark an open task as done.", "edit", (TASK,)),
    Tool("reopen_task", "Mark a done task as not done.", "edit", (TASK,)),
    Tool("rename_task", "Change the title of a task.", "edit", (TASK, Arg("title", "text"))),
    Tool("set_due_date", "Set or change the due date of a task.", "edit", (TASK, Arg("due", "date"))),
    Tool("clear_due_date", "Remove the due date of a task.", "edit", (TASK,)),
    Tool("delete_task", "Delete a task for good.", "delete", (TASK,)),
)
TOOLS_BY_NAME = {tool.name: tool for tool in TOOLS}


@dataclass(frozen=True)
class Task:
    id: int
    title: str
    due: date | None = None
    is_done: bool = False


@dataclass(frozen=True)
class TodoState:
    tasks: tuple[Task, ...] = ()

    def snapshot(self) -> dict:
        """The state as plain JSON-ready data, for the model input and the logs."""
        return {"tasks": [
            {"id": t.id, "title": t.title, "due": t.due.isoformat() if t.due else None, "done": t.is_done}
            for t in self.tasks
        ]}


def state_from_snapshot(snapshot: Mapping[str, object]) -> TodoState:
    """Rebuild typed state from a snapshot written by TodoState.snapshot."""
    tasks = snapshot.get("tasks")
    if not isinstance(tasks, list):
        raise TypeError("todo snapshot has no tasks list")
    return TodoState(tuple(_task_from_snapshot(task) for task in tasks))


def _task_from_snapshot(item: object) -> Task:
    if not isinstance(item, Mapping):
        raise TypeError("todo snapshot task must be an object")
    if set(item) != {"id", "title", "due", "done"}:
        raise ValueError(f"todo snapshot task has unexpected fields {sorted(item)}")
    task_id = item["id"]
    title = item["title"]
    due = item["due"]
    done = item["done"]
    if not isinstance(task_id, int) or isinstance(task_id, bool):
        raise TypeError(f"task id must be an integer, got {task_id!r}")
    if not isinstance(title, str):
        raise TypeError(f"task title must be a string, got {title!r}")
    if due is not None:
        if not isinstance(due, str):
            raise TypeError(f"task due date must be an ISO date or null, got {due!r}")
        try:
            due = date.fromisoformat(due)
        except ValueError:
            raise ValueError(f"task due date is not an ISO date: {due!r}") from None
    if not isinstance(done, bool):
        raise TypeError(f"task done must be a boolean, got {done!r}")
    return Task(task_id, title, due=due, is_done=done)


STARTING_STATE = TodoState((
    Task(1, "buy milk", due=date(2027, 1, 4)),
    Task(2, "call the dentist", due=date(2027, 1, 5)),
    Task(3, "pay rent", is_done=True),
    Task(4, "book a haircut"),
))


def run(state: TodoState, tool_name: str, args: dict[str, object]) -> TodoState:
    """Apply one call and return the new state. Raises AppError if the app rejects it."""
    tool = _find_tool(tool_name)
    _check_args(tool, args)
    if tool_name == "add_task":
        return _add_task(state, args["title"], args.get("due"))
    task = _find_task(state, args["task"])
    if tool_name == "delete_task":
        return TodoState(tuple(t for t in state.tasks if t.id != task.id))
    return _replace_task(state, _edit_task(task, tool_name, args))


simulate = run


def _find_tool(tool_name: str) -> Tool:
    try:
        return TOOLS_BY_NAME[tool_name]
    except KeyError:
        raise AppError(f"unknown tool {tool_name!r}") from None


def _check_args(tool: Tool, args: dict[str, object]) -> None:
    expected_type_by_kind = {"text": str, "date": date, "task": int}
    names = {arg.name for arg in tool.args}
    unknown = set(args) - names
    if unknown:
        raise AppError(f"{tool.name} has no argument {sorted(unknown)}")
    for arg in tool.args:
        value = args.get(arg.name)
        if value is None:
            if arg.is_required:
                raise AppError(f"{tool.name} needs {arg.name!r}")
            continue
        expected_type = expected_type_by_kind[arg.kind]
        # bool is an int subclass, so a stray True must not pass as a task id.
        if not isinstance(value, expected_type) or isinstance(value, bool):
            raise AppError(f"{tool.name}: {arg.name!r} must be {arg.kind}, got {value!r}")
        if arg.kind == "text" and not value.strip():
            raise AppError(f"{tool.name}: {arg.name!r} is empty")


def _find_task(state: TodoState, task_id: int) -> Task:
    for task in state.tasks:
        if task.id == task_id:
            return task
    raise AppError(f"no task with id {task_id}")


def _add_task(state: TodoState, title: str, due: date | None) -> TodoState:
    next_id = max((t.id for t in state.tasks), default=0) + 1
    return TodoState((*state.tasks, Task(next_id, title.strip(), due)))


def _edit_task(task: Task, tool_name: str, args: dict[str, object]) -> Task:
    if tool_name == "complete_task":
        if task.is_done:
            raise AppError(f"task {task.id} is already done")
        return replace(task, is_done=True)
    if tool_name == "reopen_task":
        if not task.is_done:
            raise AppError(f"task {task.id} is not done")
        return replace(task, is_done=False)
    if tool_name == "rename_task":
        return replace(task, title=args["title"].strip())
    if tool_name == "set_due_date":
        return replace(task, due=args["due"])
    if task.due is None:
        raise AppError(f"task {task.id} has no due date")
    return replace(task, due=None)


def _replace_task(state: TodoState, new_task: Task) -> TodoState:
    return TodoState(tuple(new_task if t.id == new_task.id else t for t in state.tasks))


def task_options(state: TodoState) -> list[Option]:
    title_counts = Counter(t.title for t in state.tasks)
    options = []
    for task in state.tasks:
        label = task.title
        if title_counts[task.title] > 1:
            label += f" (id {task.id})"
        if task.is_done:
            label += " (done)"
        options.append((label, task.id))
    return options


APP = App(
    name="to-do list",
    description="A to-do list: add tasks, tick them off, rename them, give them due dates, delete them.",
    tools=TOOLS,
    run=run,
    snapshot=TodoState.snapshot,
    item_options={"task": task_options},
    hints=todo_hints.HINTS,
)


def option_label(kind: str, value: object, snapshot: Mapping[str, object]) -> str:
    """The task_options label of task id value, rebuilt from a TodoState snapshot."""
    if kind != "task":
        raise ValueError(f"todo app has no item kind {kind!r}")
    tasks = snapshot.get("tasks")
    if not isinstance(tasks, list):
        raise ValueError("oracle: app_state has no tasks")  # noqa: TRY004
    title_counts = Counter(task["title"] for task in tasks)
    task = next((task for task in tasks if task["id"] == value), None)
    if task is None:
        raise ValueError(f"oracle: no task with id {value!r} in app_state")
    label = task["title"]
    if title_counts[task["title"]] > 1:
        label += f" (id {task['id']})"
    if task["done"]:
        label += " (done)"
    return label


def view_state(state: TodoState) -> tuple[list[str], list[list[str]]]:
    """The tasks as a table for a UI: headers, then one row per task."""
    rows = [[t["title"], t["due"] or "", "yes" if t["done"] else "no"] for t in state.snapshot()["tasks"]]
    return ["Task", "Due", "Done"], rows


def teacher_state(state: TodoState) -> tuple[str, str]:
    """The tasks for a teacher prompt: a heading, then one line per task."""
    lines = []
    for task in state.snapshot()["tasks"]:
        status = "done" if task["done"] else "open"
        lines.append(f"{task['id']}. {task['title']} (due: {task['due'] or 'none'}, status: {status})")
    return "STARTING_STATE (task id, title, due date, status):", "\n".join(lines)
