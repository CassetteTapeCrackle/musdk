"""A small spreadsheet-like table app, used to show the App contract fits more than the to-do app.

The state is immutable and run returns a new one, so simulate is the same function.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, replace

from musdk.contract.schema import App, AppError, Arg, Option, Tool

ROW = Arg("row", "row", value_type="int")
COLUMN = Arg("column", "column", value_type="str")

TOOLS = (
    Tool("rename_column", "Change the name of a column.", "edit",
         (Arg("old", "column"), Arg("new", "text"))),
    Tool("set_cell", "Set the value of a cell in a row and column.", "edit",
         (ROW, COLUMN, Arg("value", "text"))),
    Tool("move_row", "Move a row before another row, or to the end when no row is given.", "edit",
         (ROW, Arg("before_row", "row", is_required=False, value_type="int"))),
    Tool("delete_row", "Delete a row for good.", "delete", (ROW,)),
    Tool("sort_rows", "Sort rows in ascending order by the value of a column.", "edit", (COLUMN,)),
    Tool("add_row", "Add a new row with the value in the first column and empty cells elsewhere.", "add",
         (Arg("value", "text"),)),
)
TOOLS_BY_NAME = {tool.name: tool for tool in TOOLS}


@dataclass(frozen=True)
class Row:
    id: int
    values: tuple[str, ...]


@dataclass(frozen=True)
class TableState:
    columns: tuple[str, ...] = ()
    rows: tuple[Row, ...] = ()

    def snapshot(self) -> dict:
        """The state as plain JSON-ready data, for the model input and the logs."""
        return {
            "columns": list(self.columns),
            "rows": [{"id": row.id, "cells": dict(zip(self.columns, row.values, strict=True))}
                     for row in self.rows],
        }


def state_from_snapshot(snapshot: Mapping[str, object]) -> TableState:
    """Rebuild typed state from a snapshot written by TableState.snapshot."""
    columns = snapshot.get("columns")
    rows = snapshot.get("rows")
    if not isinstance(columns, list) or not all(isinstance(column, str) for column in columns):
        raise TypeError("table snapshot columns must be a list of strings")
    if len(set(columns)) != len(columns):
        raise ValueError("table snapshot columns must be unique")
    if not isinstance(rows, list):
        raise TypeError("table snapshot rows must be a list")
    columns_tuple = tuple(columns)
    return TableState(
        columns=columns_tuple,
        rows=tuple(_row_from_snapshot(row, columns_tuple) for row in rows),
    )


def _row_from_snapshot(item: object, columns: tuple[str, ...]) -> Row:
    if not isinstance(item, Mapping):
        raise TypeError("table snapshot row must be an object")
    if set(item) != {"id", "cells"}:
        raise ValueError(f"table snapshot row has unexpected fields {sorted(item)}")
    row_id = item["id"]
    cells = item["cells"]
    if not isinstance(row_id, int) or isinstance(row_id, bool):
        raise TypeError(f"row id must be an integer, got {row_id!r}")
    if not isinstance(cells, Mapping):
        raise TypeError("table snapshot row cells must be an object")
    if set(cells) != set(columns):
        raise ValueError("table snapshot row cells must match the columns")
    values: list[str] = []
    for column in columns:
        value = cells[column]
        if not isinstance(value, str):
            raise TypeError(f"table snapshot cell {column!r} must be a string, got {value!r}")
        values.append(value)
    return Row(row_id, tuple(values))


STARTING_STATE = TableState(
    columns=("name", "role", "city"),
    rows=(
        Row(1, ("Ada", "engineer", "Paris")),
        Row(2, ("Ben", "designer", "Lyon")),
        Row(3, ("Cleo", "manager", "Nice")),
    ),
)


def run(state: TableState, tool_name: str, args: dict[str, object]) -> TableState:
    """Apply one call and return the new state. Raises AppError if the app rejects it."""
    tool = _find_tool(tool_name)
    _check_args(tool, args)
    if tool_name == "rename_column":
        return _rename_column(state, args["old"], args["new"])
    if tool_name == "set_cell":
        return _set_cell(state, args["row"], args["column"], args["value"])
    if tool_name == "move_row":
        return _move_row(state, args["row"], args.get("before_row"))
    if tool_name == "sort_rows":
        return _sort_rows(state, args["column"])
    if tool_name == "add_row":
        return _add_row(state, args["value"])
    return _delete_row(state, args["row"])


simulate = run


def _find_tool(tool_name: str) -> Tool:
    try:
        return TOOLS_BY_NAME[tool_name]
    except KeyError:
        raise AppError(f"unknown tool {tool_name!r}") from None


def _check_args(tool: Tool, args: dict[str, object]) -> None:
    expected_type_by_kind = {"text": str, "row": int, "column": str}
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
        # bool is an int subclass, so a stray True must not pass as a row id.
        if not isinstance(value, expected_type) or isinstance(value, bool):
            raise AppError(f"{tool.name}: {arg.name!r} must be {arg.kind}, got {value!r}")
        if arg.kind in ("text", "column") and not value.strip():
            raise AppError(f"{tool.name}: {arg.name!r} is empty")


def _column_index(state: TableState, column: str) -> int:
    try:
        return state.columns.index(column)
    except ValueError:
        raise AppError(f"no column {column!r}") from None


def _find_row(state: TableState, row_id: int) -> Row:
    for row in state.rows:
        if row.id == row_id:
            return row
    raise AppError(f"no row with id {row_id}")


def _rename_column(state: TableState, old: str, new: str) -> TableState:
    index = _column_index(state, old)
    new_name = new.strip()
    if new_name != old and new_name in state.columns:
        raise AppError(f"column {new_name!r} already exists")
    columns = (*state.columns[:index], new_name, *state.columns[index + 1:])
    return replace(state, columns=columns)


def _set_cell(state: TableState, row_id: int, column: str, value: str) -> TableState:
    row = _find_row(state, row_id)
    index = _column_index(state, column)
    values = (*row.values[:index], value.strip(), *row.values[index + 1:])
    return _replace_row(state, replace(row, values=values))


def _move_row(state: TableState, row_id: int, before_row_id: int | None) -> TableState:
    row = _find_row(state, row_id)
    if before_row_id is not None:
        _find_row(state, before_row_id)
        if before_row_id == row_id:
            raise AppError(f"cannot move row {row_id} before itself")
    remaining = tuple(r for r in state.rows if r.id != row_id)
    if before_row_id is None:
        return replace(state, rows=(*remaining, row))
    insert_at = next(i for i, r in enumerate(remaining) if r.id == before_row_id)
    return replace(state, rows=(*remaining[:insert_at], row, *remaining[insert_at:]))


def _delete_row(state: TableState, row_id: int) -> TableState:
    _find_row(state, row_id)
    return replace(state, rows=tuple(r for r in state.rows if r.id != row_id))


def _sort_rows(state: TableState, column: str) -> TableState:
    index = _column_index(state, column)
    return replace(state, rows=tuple(sorted(state.rows, key=lambda row: row.values[index])))


def _add_row(state: TableState, value: str) -> TableState:
    if not state.columns:
        raise AppError("cannot add a row to a table with no columns")
    next_id = max((row.id for row in state.rows), default=0) + 1
    values = (value.strip(),) + ("",) * (len(state.columns) - 1)
    return replace(state, rows=(*state.rows, Row(next_id, values)))


def _replace_row(state: TableState, new_row: Row) -> TableState:
    return replace(state, rows=tuple(new_row if r.id == new_row.id else r for r in state.rows))


def row_options(state: TableState) -> list[Option]:
    return [(f"row {row.id}: {', '.join(row.values)}", row.id) for row in state.rows]


def column_options(state: TableState) -> list[Option]:
    return [(column, column) for column in state.columns]


APP = App(
    name="table",
    description="A small table: rename columns, set cells, move, sort, add and delete rows.",
    tools=TOOLS,
    run=run,
    snapshot=TableState.snapshot,
    item_options={"row": row_options, "column": column_options},
)


def option_label(kind: str, value: object, snapshot: Mapping[str, object]) -> str:
    """The row_options or column_options label of value, rebuilt from a TableState snapshot."""
    if kind == "column":
        return str(value)
    if kind != "row":
        raise ValueError(f"table app has no item kind {kind!r}")
    rows = snapshot.get("rows")
    columns = snapshot.get("columns")
    if not isinstance(rows, list) or not isinstance(columns, list):
        raise ValueError("oracle: app_state has no table rows")  # noqa: TRY004
    row = next((row for row in rows if row["id"] == value), None)
    if row is None:
        raise ValueError(f"oracle: no row with id {value!r} in app_state")
    cells = row["cells"]
    values = ", ".join(str(cells[column]) for column in columns)
    return f"row {row['id']}: {values}"


def view_state(state: TableState) -> tuple[list[str], list[list[str]]]:
    """The table for a UI: the column names, then the cell values of each row."""
    return list(state.columns), [list(row.values) for row in state.rows]


def teacher_state(state: TableState) -> tuple[str, str]:
    """The table for a teacher prompt: a heading, the columns, then one line per row."""
    columns = ", ".join(state.columns)
    rows = "\n".join(label for label, _ in row_options(state))
    return ("STARTING_STATE (columns, then rows as row id and cell values):",
            f"columns: {columns}\nrows:\n{rows}")
