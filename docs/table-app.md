# Table app (MuSDK™)

The table app is the second connector for the shared harness. It is a small spreadsheet-like state
used to show that the `App` contract works beyond the to-do list.

## How the connector works

`musdk/apps/table/__init__.py` implements the `App` contract from `musdk/contract/schema.py`:

- `TableState` is an immutable dataclass with `columns` and `rows`. Each `Row` has an integer `id`
  and a tuple of cell values aligned with the columns.
- `run(state, tool_name, args)` checks the tool and arguments, returns a new state, and raises
  `AppError` for bad calls. It is pure (no database or file writes), which is what a connector must
  be because the reasoning layer runs it speculatively. `simulate` is the same function, so trying a
  call on a copy leaves the original state untouched.
- `TableState.snapshot()` returns plain JSON-ready data with columns and rows. The snapshot is what
  the model input and logs see. `state_from_snapshot()` rebuilds the typed state.
- `row_options` and `column_options` supply the finite option lists for the `row` and `column`
  argument kinds. The registry in `musdk/contract/registry.py` wires them into the app spec and
  rebuilds option labels from snapshots for oracle answers.

The connector uses only the existing argument kinds (`row`, `column`, `text`) and risk levels
(`add`, `edit`, `delete`). No app-specific code is needed in the agent loop, compiler or evaluation
CLI.

## Tools

Starting state: columns `name`, `role`, `city`; rows `1` (Ada, engineer, Paris), `2` (Ben,
designer, Lyon), `3` (Cleo, manager, Nice).

| Tool | Risk | Arguments | Behavior |
| --- | --- | --- | --- |
| `rename_column` | edit | `old` (column), `new` (text) | Rename a column and keep cell positions. |
| `set_cell` | edit | `row` (row), `column` (column), `value` (text) | Set one cell. |
| `move_row` | edit | `row` (row), optional `before_row` (row) | Move a row before another row, or to the end. |
| `delete_row` | delete | `row` (row) | Delete a row for good. |
| `sort_rows` | edit | `column` (column) | Sort rows ascending by that column's values. |
| `add_row` | add | `value` (text) | Append a row whose first column cell is `value`, with other cells empty. |

## Dataset

`musdk/data/table/requests.json` (`$(musdk resources data)/table/requests.json`) has 14 labelled requests with `reference_date` `2026-12-28`:

- 8 `complete_single` requests covering all six tools
- 2 `multi_step` requests
- 2 `missing_value` requests with `expected_pending` and `expected_ask_for`
- 2 `impossible` requests

All expected calls use row ids/names and column names from the table starting state. Dataset
validation replays expected calls through `table.APP` and checks that text values are candidate
spans of the request.

## CLI commands

Validate the dataset against the contract and replay it with the oracle (no model):

```sh
musdk check --app table --file "$(musdk resources data)/table/requests.json" --lexical
```

Run the word-overlap baseline, or any other backend, and fit calibration for it:

```sh
musdk eval --app table --file "$(musdk resources data)/table/requests.json" --backend lexical
musdk calibrate --app table --file "$(musdk resources data)/table/requests.json" --backend lexical --out table-calibration.json
```

The table app has no teacher batches or fine-tuned model of its own. It stops at adaptation tier 2
in [sdk-guide.md](sdk-guide.md): a general backend with calibration fitted on its dev set.

The lexical baseline is a word-overlap check and solves 0 of the 14 requests. For Tier 1 or Tier 2
calibration on CPU without PyTorch, fetch one of the two general base ONNX starters published on
`v0.1.0a2` (`laya-base-onnx-int8`, Apache-2.0, or `crivo-68m-base-onnx-int8`, CC-BY-NC-4.0) and
calibrate it on `$DATA/table/requests.json` ([models.md](models.md)). Do not use the two `v0.1.0a1`
`v2` ONNX models (`laya-v2-pruned2-onnx-int8`, `crivo-68m-v2-onnx-int8`): those are fine-tuned for
the `todo` app only. For Tier 3, fine-tune a base model (`convaiinnovations/laya` or
`tardellirs/crivo-68m`) on table data, then calibrate and gate it
([fine-tuning-guide.md](fine-tuning-guide.md)).

Run the tests for the table app from a checkout:

```sh
uv run pytest tests/test_table.py tests/test_app_registry_eval.py -q
```
