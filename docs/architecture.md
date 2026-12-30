# MuSDK™ architecture

MuSDK™ keeps the model small and the control flow in plain code. The model never writes text. It
answers one closed question at a time (a finite list of options) and returns a probability for each
option. Code builds every question and every option, decides what to do with the answer, and runs
the app.

## The loop

    request -> can the app do it? -> which tool? -> which values? -> gate: act or ask
            -> the app runs the call -> is the request fully handled? -> next step

Outcomes are `done`, `ask` (a value is missing, a call is not sure enough for its risk, or the step
limit is reached), `decline` (the app cannot do it) and `stuck` (no tool clearly wins, the app
rejects the call, or the loop repeats). The reasoning layer takes over a `stuck` run.

- **Questions and values.** For each tool argument the compiler offers finite options plus "not
  specified": phrases and quoted spans of the request for text, dates the request writes (turned
  into dates by code) and the items of the app state for item kinds. A required argument left "not
  specified" is missing, so the agent asks instead of inventing a value.
- **Risk gate.** Every tool declares a risk (`add`, `edit` or `delete`). Each risk has a probability
  bar (`act_at`). Below the bar the agent asks the user to confirm, so deletes need more confidence
  than adds.
- **Calibration.** Raw model probabilities are rescaled per question group with temperature
  scaling, and the `act_at` bars are fitted on a dev set (`musdk calibrate`).
- **Reasoning layer.** Known cases (accepted solves stored as data), splitting compound requests,
  pronoun context and a bounded plan search. See the docstring of `musdk/runtime/reasoning.py`.

## Package layout

| Package | Holds |
| --- | --- |
| `musdk.contract` | `schema.py` (App, Tool, Arg, hints), `registry.py` (app registry and plugin loading) |
| `musdk.runtime` | `agent`, `compiler`, `candidates`, `dates`, `reasoning`, `decision` (the backend contract), `chat`, `session_store`, `web` |
| `musdk.apps` | The built-in `todo` and `table` connectors |
| `musdk.backends` | Decision backends (the lexical baseline, Laya and Crivo in PyTorch and ONNX, Bekko in ONNX, GLiNER2, others) and the backend registry |
| `musdk.models` | Model adapters (per family: rows, train and ONNX build commands), artifact layouts and checksums, the manifest and the cache |
| `musdk.eval` | Evaluation, calibration, the teacher prompt and validation, training-data export, fold maps |
| `musdk.pipeline` | The recipe runner and its provenance record |
| `musdk.tools` | The tool modules the CLI and pipeline run: known cases, training mix, rows export, fine-tuning, ONNX builds, promotion gate, model staging |
| `musdk.cli` | The `musdk` command |
| `musdk.data`, `musdk.configs`, `musdk.recipes`, `musdk.examples` | Bundled datasets, calibration configs, the smoke recipe, the notes example and known-case samples (`musdk.resources` locates them) |

## Where the app code runs

The agent calls `app.run` to apply a call, and the reasoning layer calls it again on copies of the
state to try a split, a known-case replay or a search step. So `run` must be pure: no database, API
or file writes, and a state that `copy.deepcopy` can copy with a JSON-serializable `snapshot`. A real
app keeps a pure in-memory mirror for `run` and commits the calls the agent returns afterwards. The
Python embedding guide is [sdk-guide.md](sdk-guide.md) section 11.

Fixed ceilings come from the closed questions: 64 options per question, so at most 63 tools and 63
items per item kind (one slot is "none of these"), and Laya reads 512 tokens, which cuts the call
history and then the option text of a large state. Arguments are `text`, `date` or an item kind.
The agent changes state. A read-only question is answered by the app's own `query_hook` before the
agent runs.

## Extension points

All plugins load at import and fail loudly on an import error.

| Extension | Register with | Named by |
| --- | --- | --- |
| App | `register_app(AppSpec(...))` | `MUSDK_APPS` (comma separated modules) or a `musdk.apps` entry point |
| Backend | `register_backend(name, factory)` | `MUSDK_BACKENDS` or a `musdk.backends` entry point |
| Model family | `register_model_adapter(ModelAdapter(...))` | `MUSDK_MODELS` or a `musdk.models` entry point |

An `AppSpec` carries the connector, its starting state and optional hooks (option labels, read-only
queries, a state view and a teacher state). Shared code never branches on the app name. See
[sdk-guide.md](sdk-guide.md) for the contract.

## Data flow of a model build

    teacher prompt -> teacher batches (validated) -> decision examples (oracle trajectories)
        -> mix -> model rows -> fine-tune -> calibrate on dev -> eval and gate -> ONNX artifact + checksums

`musdk pipeline` runs this as one recipe and writes `provenance.json` with the exact commands, input
hashes and measured metrics of every stage. See [fine-tuning-guide.md](fine-tuning-guide.md).

## Design rules

- The contract is the source of truth: change data to match it, or change it on purpose.
- State is immutable. `run` returns a new state and raises `AppError` for a rejected call, and it is
  pure: it has no side effects, because the reasoning layer runs it speculatively.
- Weights and generated data stay out of version control.
- A sealed test set stays sealed: `ensure_not_heldout` refuses any path that names or resolves into
  a `heldout` or `held-out` folder. The CLI commands, library evaluation calls (`musdk.eval`) and
  the standalone tool modules (`build_training_mix`, `export_laya_training`,
  `export_crivo_training`, `finetune_laya`, `finetune_laya_stages`, `finetune_crivo`) all enforce
  it.
