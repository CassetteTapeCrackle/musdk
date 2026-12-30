# MuSDK™ guide: from an app contract to a shipped local agent

This guide walks one app from its contract to a calibrated, gated model artifact with the `musdk`
command line. Every step is a command you can rerun. The to-do app is the worked example. The table
app runs the same steps up to calibration, and a third app plugs in the same way. The notes app in
`musdk/examples/notes_app/` shows it without an edit to shared code.

`musdk` is one installed package: the CLI, every tool it calls, the datasets, calibration configs,
recipes and the notes example all ship inside the wheel. Nothing depends on a source checkout.
`musdk resources` prints where the bundled files live; this guide writes that as `$DATA` (the
datasets) and `$EXAMPLES`:

```sh
DATA="$(musdk resources data)"
EXAMPLES="$(musdk resources examples)"
```

Most commands take shortcuts, so the zero-flag forms need neither variable: `musdk check`, `musdk eval
table --backend lexical`, `musdk serve`, `musdk ui table --browser`, `musdk pipeline todo-smoke`. The
app is an optional positional name that defaults to `todo` (`--app` still works), `--file` accepts a
split name such as `dev` or `stress`, and `--model` accepts a manifest alias such as `laya-v2`. The
full paths shown in this guide keep working.

Relative paths in a recipe resolve from the directory you run `musdk` in. Each subcommand is a thin
wrapper over a module listed in the command reference below.

## 1. What is shared and what each app supplies

The loop, the compiler and the model never see app code. They see closed questions with options.

| Layer | Where | Who writes it |
| --- | --- | --- |
| Agent loop (capable, tool, arguments, risk gate, run, done check) | `musdk/runtime/agent.py` | Shared |
| Question compiler, text and date candidates | `musdk/runtime/` (`compiler.py`, `candidates.py`, `dates.py`) | Shared |
| Backends (Laya, Crivo, ONNX, lexical) and backend plugins | `musdk/backends/` | Shared |
| Model adapters (rows, train and ONNX build commands per model family) | `musdk/models/adapters.py` | Shared |
| Calibration, evaluation, training export, gates | `musdk/eval/`, `musdk/tools/promotion_gate.py` | Shared |
| Reasoning layer (known cases, split, plan search) | `musdk/runtime/reasoning.py` | Shared |
| Connector: state, tools, `run`, `snapshot`, item options | `musdk/apps/<app>/` or your own module | Per app |
| `AppSpec` hooks: labels, queries, views, teacher state | registered with the app registry | Per app |
| Labelled dev and stress requests | `musdk/data/<app>/` for the built-in apps, your own folder otherwise | Per app |
| Fine-tuned weights and calibration config | the model cache (`musdk models`), `musdk/configs/` | Per app, optional |

## 2. The app contract

The connector is the source of truth. `musdk/contract/schema.py` defines it:

- `App`: name, description, tools, `run(state, tool, args) -> new state`, `snapshot(state) -> dict`
  and `item_options` (for each item kind such as `task`, `row` or `column`, the labelled values).
- `Tool`: name, description, risk (`add`, `edit` or `delete`) and arguments.
- `Arg`: name, kind (`text`, `date` or an item kind), whether it is required and an optional
  `value_type` (`str`, `int` or `date`). Session saving and loading use `value_type` to encode a
  value, so an app with integer item ids (a task, a row, a note) sets `value_type="int"` on those
  arguments. Without it, `date` kinds read as dates and every other kind as strings.
- State is immutable. `run` returns a new state and raises `AppError` for a call the app rejects.

**Rules `run` and the state must follow.** The agent, the reasoning layer, `split`, known-case replay
and `--search` all call `app.run` to try a call before anything is final. `ReasoningAgent` runs it
speculatively, on copies of the state, and throws most of those runs away.

- `run` must be pure. It must not write to a database, call an API, touch a file or send anything.
  A side effect inside `run` fires once per simulated attempt, so a speculative run can duplicate or
  lose real data. An app on top of a real database keeps a pure in-memory mirror for `run` and commits
  the calls the agent returns afterwards (section 11).
- The state must survive `copy.deepcopy`, because the reasoning layer copies it before each try.
- `snapshot(state)` must return plain JSON data (strings, numbers, booleans, lists, dicts, `None`).
  Dates and `Decimal` values are turned into strings for the model, but nothing else is.
- Option lists are capped. An app has at most 63 tools and an item kind offers at most 63 items per
  question: the 64 slots of a question hold the options plus a "none of these" slot. Items past 63
  are not offered, so the agent cannot pick them.
- The only argument kinds are `text`, `date` and an item kind from `item_options`. There is no number,
  boolean or enum kind. Model such a value as an item kind (a list of allowed labels) or as `text`,
  and parse it inside `run`.
- Laya reads 512 tokens: the request, the app snapshot, the calls done so far and the options. A
  state with more than about a dozen items starts losing `done_so_far` and then option text. Keep
  `snapshot` small (the items that matter for the next request) or pick a backend with more context.
- The agent answers requests that change state. A read-only question ("how many notes do I have?")
  is answered by the `query_hook` you write (a regular expression and a function); without it the
  question goes to the agent, which has no read tool and so declines or asks.

The registry wires a connector into every shared tool. Its entry points:

- `get_app(name)` and `resolve_app(app)` return an `AppSpec`.
- `APP_NAMES` lists the registered names (`todo` and `table`, plus any plugin).
- `register_app(spec)` adds a new app, so a third app needs no edit to shared files.

An `AppSpec` carries the app, its starting state, its tools by name, `state_from_snapshot`
(a snapshot dict back to state) and four optional hooks. The shared code calls the spec methods
below and never branches on the app name. Each method uses its hook when the app sets one and a
generic fallback otherwise:

| Method | Hook field | Used by | What it returns | Fallback without the hook |
| --- | --- | --- | --- | --- |
| `spec.option_label(kind, value, snapshot)` | `label_hook(kind, value, app_snapshot)` | oracle, training export | The exact option label the compiler shows for an item value | Rebuild state with `state_from_snapshot` and read the label from `item_options` |
| `spec.answer_query(request, state, today)` | `query_hook(request, state, today)` | chat | An answer to a read-only question, or `None` to run the agent | `None`: every request goes to the agent |
| `spec.view_state(state)` | `view_hook(state)` | web demo | Column headers and rows to display | One row per item option: kind and label |
| `spec.teacher_state(state=None)` | `teacher_hook(state)` | teacher prompt | A heading and the state text written for the teacher model | The snapshot as indented JSON |

The todo app sets all four hooks (`apps/todo/__init__.py`, with read-only answers in `apps/todo/query.py`).
The table app sets every hook except `query_hook`. `resolve_app` given a bare `App` returns the
registered spec with that `App` or that name, and otherwise a spec with only the fallbacks.

**Language hints.** `App.hints` is an optional `LanguageHints` (in `contract/schema.py`) that tells the
shared compiler and reasoning layer how people talk about the app:

- `action_words`: extra verbs that split a request into clauses ("add milk and buy bread").
- `item_nouns` and `command_words`: nouns and words dropped when the compiler offers text values.
- `context_kind`, `item_names`, `new_item_name`: the item kind later clauses refer back to ("it",
  "that task"), the names people write for those items, and an item a clause only announces.
- `restatements`: per tool, a check that a later pronoun clause only repeats that call.
- `action_cues` and `has_reference`: which tools the wording asks for, and whether a request points
  at an item, both used by fuzzy known-case matching.
- `pronoun_follow_words`: words that may follow a bare "that" for it to count as a pronoun.
- `title_boundary_words`: words that end a title phrase ("due" in "add pay rent due friday").
- `title_before_blockers` and `title_after_blockers`: words before or after an item name that show
  the name is not a new title.

An app without hints gets the generic behavior: clauses split on a shared list of common verbs, no item
context or pronoun rewriting, no restatement skipping, no command words, pronoun lookahead words or
title boundary rules, and action cues read from the tool names.
It still runs every command, but it loses those specialized reasoning features. `eval` and `teacher`
pass the same hints to the compiler as the runtime agent, so a
dataset is validated against the options the agent would offer.

**Loading a third app without editing shared code.** `contract/registry.py` loads app plugins at
import, before any caller reads `APP_NAMES`, so the app appears in `musdk apps`, `--app` choices,
evaluation, the teacher and the tools. Two ways to name a plugin:

- The `MUSDK_APPS` environment variable: comma-separated module paths, each imported once
  (`MUSDK_APPS=my_pkg.sheet musdk apps`). The module calls `register_app(spec)`.
- An entry point in the `musdk.apps` group of an installed package. The registry calls
  `load()` on each one; when the loaded object is callable it is called too, so the entry point
  can name either a module that registers on import or a function that calls `register_app`.

```toml
[project.entry-points."musdk.apps"]
sheet = "my_pkg.sheet"
```

A plugin imports `musdk.contract.registry` (already in `sys.modules` while the registry loads
plugins) and calls `register_app`. It imports only the registry, the schema and its own modules
while registering: importing `eval` or the CLI at that point can miss the import-time `APP_NAMES`.
A plugin that fails to import stops the registry import with its error, so a broken plugin is not
silently skipped. `musdk/examples/notes_app/app.py` is a complete plugin:
`MUSDK_APPS=musdk.examples.notes_app.app musdk check --app notes --file $EXAMPLES/notes_app/data/requests.json --lexical`.

**Model and backend plugins.** The same pattern extends the model side:

- `MUSDK_BACKENDS` (comma-separated modules) or an `musdk.backends` entry point: a
  module calls `register_backend(name, factory)` and the name works in the `--backend` flag of
  `eval`, `calibrate`, `serve` and `doctor`. When a plugin backend has no registered artifact layout,
  `musdk doctor --backend` reports that it is registered and skips layout checks.
- `MUSDK_MODELS` or an `musdk.models` entry point: a module calls
  `register_model_adapter(ModelAdapter(...))` from `musdk/models/adapters.py`. An adapter names
  a model family and builds the argv lists for its rows export, its training run and its ONNX build.
  Laya and Crivo are the two shipped adapters. The adapter shows up in `musdk build-onnx --family`,
  in the `rows`, `train` and `build-onnx` stages and in `musdk doctor` artifact layouts.

Both kinds of plugin fail loudly on an import error.

**Data layout.** The built-in apps ship their datasets under `musdk/data/<app>/` (`musdk resources data`):

| App | Path under `$DATA` |
| --- | --- |
| `todo` | `todo/dev/` (`requests.json`, `requests_wide.json`, `requests_wider.json`, `wide_folds.json`, `wider_folds.json`) and `todo/stress/` (`requests.json`, `requests_wide.json`) |
| `table` | `table/requests.json` |
| `notes` (example) | `$EXAMPLES/notes_app/data/requests.json` |

Your own data lives wherever you keep it. Generated files (teacher batches, rows, reports, weights)
belong outside version control, for example `data/train/<app>/`, `runs/<app>/` and the model cache.

## 3. Adaptation tiers

Pick the cheapest tier that meets the gate.

1. **Contract only.** Write the connector and the dev set, then run a general backend with
   calibration fitted on your dev set. No training. This is the table app today.
2. **Calibration.** Same model, new temperatures and risk thresholds from `musdk calibrate`. Cheap,
   and it often fixes wrong actions by raising the act threshold.
3. **App fine-tune.** Teacher data, decision-example export, fine-tune, calibrate, gate, then build
   the ONNX artifact. This is the path the to-do example models took (section 7 lists them).

For tier 1 and tier 2 on a new app, fetch a general base ONNX starter (`laya-base-onnx-int8` or
`crivo-68m-base-onnx-int8`, published on `v0.1.0a2`) with `musdk models fetch crivo-base` or `laya-base` and fit
calibration on your dev set. The two `v0.1.0a1` ONNX artifacts (`laya-v2-pruned2-onnx-int8` and
`crivo-68m-v2-onnx-int8`) are example fine-tunes for the `todo` app only. For tier 3, download a
base PyTorch checkpoint from Hugging Face and install the `train` extra (section 4.1).

## 4. Command reference

### 4.1 Install extras and base models

The wheel has no dependencies. Each extra adds one capability:

| Extra | Installs | What it unlocks |
| --- | --- | --- |
| `model` | numpy, onnxruntime, tokenizers | Run an ONNX artifact: backends `laya-onnx`, `crivo-onnx`, `bekko` |
| `laya` | laya, torch, transformers | The PyTorch `laya` backend for `eval`, `calibrate` and `serve`, and `finetune_laya` |
| `gliner2` | gliner2, torch, transformers | The `gliner2` backend |
| `train` | laya, huggingface-hub, torch, transformers, onnx, safetensors, numpy | Fine-tune (`finetune_laya`, `finetune_crivo`) and `musdk build-onnx` end to end |
| `onnx` | huggingface-hub, torch, transformers, onnx, safetensors, numpy | `musdk build-onnx` from a checkpoint (no `laya` package) |
| `demo` | gradio | `musdk serve` |

`musdk doctor` prints which optional packages import (`numpy`, `onnxruntime`, `torch`, ...). It does
not decide whether an extra is complete, and it exits 0 when a package is missing, so read its
`packages` line.

A new app starts from a base model on Hugging Face, which you download once:

| Family | Base model | Backend name | Fine-tune tool |
| --- | --- | --- | --- |
| Laya (ModernBERT-large, 421M, Apache-2.0) | `convaiinnovations/laya` | `laya` | `python -m musdk.tools.finetune_laya` |
| Crivo 68M (CC-BY-NC-4.0, non-commercial) | `tardellirs/crivo-68m` | `crivo` | `python -m musdk.tools.finetune_crivo` |

```sh
python -c "from huggingface_hub import snapshot_download; snapshot_download('convaiinnovations/laya', local_dir='models/laya-base')"
python -c "from huggingface_hub import snapshot_download; snapshot_download('tardellirs/crivo-68m', local_dir='models/crivo-base')"
```

`models/laya-base` and `models/crivo-base` are the paths the examples below use for `--base`. The
`laya` and `crivo` backends pin a known revision of these repositories when they load them. For
CPU-only Tier 1 and Tier 2 runs without PyTorch, the manifest also publishes two general base ONNX
starters (`laya-base-onnx-int8`, Apache-2.0, and `crivo-68m-base-onnx-int8`, CC-BY-NC-4.0, on
`v0.1.0a2`) alongside the two `todo`-only example fine-tunes (`v0.1.0a1`). See section 7 and
[models.md](models.md). The `lexical` backend is a word-overlap baseline (it solves 0 of the 14
bundled table requests).

Exit codes: `0` success, `1` a failed check, gate or command, `2` a usage error. `--json` prints the
machine-readable report. `--out PATH` writes it to a file.

| Command | Wraps | Purpose |
| --- | --- | --- |
| `musdk apps [--json]` | `contract.registry` | List apps, their tools and risks, and the backends |
| `musdk doctor [--model DIR_OR_NAME --backend NAME --verify]` | `models.artifacts` | Python, optional packages, bundled resources, artifact layout and checksums |
| `musdk resources [data\|configs\|recipes\|examples]` | `resources` | Print where the bundled files are installed |
| `musdk models list\|fetch NAME\|path NAME [--from ARCHIVE]` | `models.manifest` | List known model artifacts, install one into the user cache with checksum verification |
| `musdk check --app A --file F [--file F2] [--lexical]` | `eval.evaluate_dataset` with the oracle | Validate datasets against the contract; fails unless the oracle scores every request with 0 wrong actions. It runs no model: `--lexical` adds a word-overlap score that is printed for information and never fails the check |
| `musdk eval --app A --file F --backend B [--model M] [flags]` | `eval.evaluate_dataset` | Run the agent on a dev or stress set; `--split NAME --out F` writes a gate-ready report |
| `musdk calibrate --app A --file F --backend B [--model M] [--max-wrong-actions N] --out F` | `eval.calibration` functions | Fit temperatures and risk thresholds; the output file is a valid `--calibration` input |
| `musdk teacher --app A --print-prompt --count N` | `eval.teacher.main` | Print the teacher prompt |
| `musdk teacher --app A --validate F` | `eval.teacher.main` | Validate a teacher batch |
| `musdk teacher --app A --generate --count N --out F --base-url U --model M` | `eval.teacher.main` | Ask an OpenAI-compatible endpoint (key in `TEACHER_API_KEY`) |
| `musdk export --app A --file F [--file F2] --out F.jsonl` | `eval.training_data.main` | Export decision examples from successful oracle trajectories. A request whose oracle trajectory fails is skipped, not an error: the command exits 0 and prints `Skipped failed trajectories: ids`, so read that line |
| `musdk known-cases --app A --file F [--file F2] --out F.json` | `tools.build_known_cases` | Build the app's known-case store from labelled datasets: each completed request becomes a request to calls entry |
| `musdk build-onnx --family NAME --checkpoint C --out D [--dry-run]` | the model adapter's ONNX build tool (`tools.build_laya_onnx`, `tools.build_crivo_onnx`) | Build the int8 artifact, then write `checksums.json`; `NAME` is any registered model adapter |
| `musdk gate --champion F --candidate F [--mode strict\|compression]` | `tools.promotion_gate` | Compare two eval reports; exit 1 on FAIL |
| `musdk serve [APP] [web flags]` | `runtime.web` | Local chat demo; `musdk serve --help` lists the flags |
| `musdk ui [APP] [--browser] [--model M]` | `ui/app.py` | Desktop demo window (needs a checkout and the `desktop` extra), or a browser tab with `--browser`; `--model` takes `crivo`, `laya`, `lexical` or a manifest alias |
| `musdk pipeline [RECIPE] [--recipe F] [--only S,S] [--skip S] [--dry-run]` | `musdk/pipeline` | Run the recipe stages in order and write provenance |

The agent flags shared by `eval` and `serve` are `--calibration`, `--reasoning`, `--known-cases`,
`--search`, `--search-depth`, `--search-width` and `--fuzzy-known-cases`. `musdk eval --help` lists
them with their defaults.

Every dataset path goes through the sealed-set guard: a path with `heldout` in it is refused (see section 10).

## 5. Walkthrough: the to-do app

```sh
# 1. Contract and data
musdk apps
musdk check --app todo --file $DATA/todo/dev/requests.json --file $DATA/todo/stress/requests.json --lexical

# 2. Teacher data (the teacher is never shown dev or stress requests)
musdk teacher --app todo --print-prompt --count 40
musdk teacher --app todo --validate data/train/todo/batch_01.json
musdk export --app todo --file data/train/todo/batch_01.json \
  --out data/train/todo/decision_examples.jsonl

# 3. Model rows, mix and fine-tune (see docs/fine-tuning-guide.md)
python -m musdk.tools.export_laya_training --input data/train/todo/decision_examples.jsonl \
  --out-dir data/train/todo/laya
python -m musdk.tools.finetune_laya --data data/train/todo/laya/train.jsonl \
  --base models/laya-base --out models/finetuned/laya-candidate --device mps
# Crivo instead: export_crivo_training, then finetune_crivo with --base models/crivo-base
#   python -m musdk.tools.finetune_crivo --data data/train/todo/crivo/train.jsonl \
#     --base models/crivo-base --out models/finetuned/crivo-candidate --device mps

# 3b. Known cases from the TRAINING batches, never from the dev or stress set you score
musdk known-cases --app todo --file data/train/todo/batch_01.json --out models/finetuned/known_cases.json

# 4. Calibrate on dev, evaluate stress (the known cases come from the training batches, so no answer leaks)
musdk calibrate --app todo --file $DATA/todo/dev/requests.json --backend laya \
  --model models/finetuned/laya-candidate --max-wrong-actions 0 --out runs/candidate/calibration.json
musdk eval --app todo --file $DATA/todo/stress/requests.json --backend laya \
  --model models/finetuned/laya-candidate --calibration runs/candidate/calibration.json \
  --reasoning --search --known-cases models/finetuned/known_cases.json --fuzzy-known-cases \
  --split stress --out runs/candidate/eval-stress.json

# 5. Gate against the champion, then build and check the artifact
musdk gate --champion runs/champion/eval-stress.json --candidate runs/candidate/eval-stress.json
musdk build-onnx --family laya --checkpoint models/finetuned/laya-candidate \
  --out models/finetuned/laya-candidate-onnx-int8
musdk doctor --model models/finetuned/laya-candidate-onnx-int8 --backend laya-onnx --verify

# 6. Demo
musdk serve --backend laya-onnx \
  --model models/finetuned/laya-candidate-onnx-int8 --calibration runs/candidate/calibration.json
```

**Table app.** The same commands take `--app table` with `$DATA/table/requests.json`. Today the table
app has no teacher batches or fine-tuned model, so it stops at tier 2: `check`, `eval` and
`calibrate` with a general backend such as a base ONNX starter (`laya-base-onnx-int8` or
`crivo-68m-base-onnx-int8`). The lexical baseline solves 0 of its 14 requests, and the two `v2`
ONNX models (`laya-v2-pruned2-onnx-int8`, `crivo-68m-v2-onnx-int8`) are fine-tuned for `todo` only.
For tier 3, fine-tune a base model on table data (section 4.1).

**A third app.** Write a module that calls `register_app(spec)` with the hooks it needs, name it in
`MUSDK_APPS` or an `musdk.apps` entry point (section 2), and add
`data/<app>/requests.json`. `musdk apps` then lists it and every command accepts
`--app <app>`: `check`, `eval`, `calibrate`, `teacher`, `export`, `known-cases`, and the tools
that take `--app`. Set `value_type` on every argument whose value is not a string or a date, and
build the known-case store from your training batches (not from the dev or stress set you score) with `musdk known-cases`. Start with
`musdk check`: it fails until labels, option labels and the contract agree.

## 6. Recipes: one command for the whole run

A recipe is a JSON file. `musdk pipeline --recipe FILE` runs its stages in this fixed order:

    check -> export -> known-cases -> mix -> rows -> train -> calibrate -> eval -> gate -> build-onnx

A stage runs only when the recipe configures it and `--only` / `--skip` select it. `check` runs
whenever the recipe names a dataset. The first failing command stops the run, and the later stages
are recorded as `not run`. `--dry-run` prints every command and runs nothing.

Each stage is a list of explicit commands. The `musdk` stages run in process with the same arguments
you would type. The `mix`, `rows` and `train` stages run subprocesses. A recipe that sets
`model_adapter` lets the adapter build the `rows` and `train` commands. A recipe without it keeps
the old behavior: `train.command` is the exact fine-tune invocation. Laya and Crivo are the shipped
adapters and the to-do recipe is the reference. Both have a bundled trainer (`finetune_laya.py` and
`finetune_laya_stages.py` for Laya, `finetune_crivo.py` for Crivo). Either adapter also accepts an
explicit `train.command` override to run any other trainer, and a missing `data`, `base` or `out`
is a clean stage error, with the provenance still written.

Schema, with every key in use:

```json
{
  "name": "todo-laya-candidate",
  "app": "todo",
  "workdir": "runs/todo-laya-candidate",
  "backend": "laya",
  "model": "models/finetuned/laya-candidate",
  "model_adapter": "laya",
  "calibration": "$MUSDK_CONFIGS/laya-v2.json",
  "export": {
    "files": ["data/train/todo/batch_01.json"],
    "out": "data/train/todo/decision_examples.jsonl"
  },
  "known_cases": {
    "files": ["data/train/todo/batch_01.json"],
    "out": "models/finetuned/known_cases.json"
  },
  "mix": {
    "input": "data/train/todo/decision_examples.jsonl",
    "out": "data/train/todo/mixed.jsonl"
  },
  "rows": {
    "input": "data/train/todo/mixed.jsonl",
    "out_dir": "data/train/todo/laya",
    "val_fraction": 0.1
  },
  "train": {
    "data": "data/train/todo/laya/train.jsonl",
    "base": "models/laya-base",
    "out": "models/finetuned/laya-candidate",
    "device": "mps"
  },
  "calibrate": {"file": "$MUSDK_DATA/todo/dev/requests.json", "max_wrong_actions": 0},
  "eval": {
    "splits": {"dev": "$MUSDK_DATA/todo/dev/requests.json", "stress": "$MUSDK_DATA/todo/stress/requests.json"},
    "reasoning": true,
    "search": true,
    "known_cases": "models/finetuned/known_cases.json",
    "fuzzy_known_cases": true
  },
  "gate": {"champion": "runs/champion/report.json", "mode": "strict"},
  "onnx": {
    "adapter": "laya",
    "checkpoint": "models/finetuned/laya-candidate",
    "out": "models/finetuned/laya-candidate-onnx-int8"
  }
}
```

| Key | Required | Meaning |
| --- | --- | --- |
| `name`, `app` | yes | Run name and registered app |
| `workdir` | no | Output folder, default `runs/<name>` (gitignored) |
| `backend`, `model` | no | Backend for calibrate and eval, default `lexical` |
| `calibration` | no | Fixed calibration config for eval; ignored when `calibrate` is set |
| `model_adapter` | for rows and train through an adapter | Registered model adapter name (`laya`, `crivo` or a plugin) |
| `export.files`, `export.out` | for export | Labelled batches in, decision-example JSONL out |
| `known_cases.files`, `known_cases.out` | for known-cases | Labelled datasets in, known-case JSON out; feed `eval.known_cases` |
| `mix.input`, `mix.out`, `mix.options` | for mix | Decision examples in, deduplicated and balanced JSONL out; `options` are extra `build_training_mix.py` flags |
| `rows.input`, `rows.out_dir`, `rows.val_fraction`, `rows.adapter` | for rows | The adapter writes its training rows; `adapter` overrides `model_adapter` |
| `train.data`, `train.base`, `train.out`, `train.device` | for train with an adapter | The adapter builds the fine-tune command (`finetune_laya`, `finetune_laya_stages` when `stage2_data` is set, or `finetune_crivo`). Laya forwards optional `epochs`, `encoder_lr`, `head_lr`, `eval_data`, `micro_batch`, `grad_accum`, `eval_batch`, `loss`, `seed`, `max_len`, `head_max_len` (or `epochs1`, `epochs2`, `lr1`, `lr2` with `stage2_data`). Crivo forwards `eval_data`, `epochs`, `batch_size`, `lr` and `seed`. Both adapters also accept `train.command` as an override; `train.outputs` lists extra outputs |
| `train.command`, `train.outputs` | for train without an adapter | Exact command list; outputs are recorded, not checked |
| `calibrate.file`, `calibrate.max_wrong_actions` | for calibrate | Writes `<workdir>/calibration.json`, which eval then uses |
| `eval.splits` | for eval | Split name to dataset; each writes `<workdir>/eval-<split>.json`, combined into `<workdir>/report.json` |
| `gate.champion`, `gate.mode`, `gate.max_accuracy_drop` | for gate | Compares the champion report with `<workdir>/report.json` |
| `onnx.adapter` (legacy `onnx.family`), `onnx.checkpoint`, `onnx.out`, `onnx.block_size`, `onnx.accuracy_level`, `onnx.keep_work` | for build-onnx | Builds the artifact and its `checksums.json`; the adapter defaults to `model_adapter` |

Name the gate's primary splits `validation` or `stress`: the gate needs at least one of them in both
reports. A split named `dev` is reported in the gate details without blocking the gate when a
`validation` or `stress` split is present. Section 9 has the rules.

A runnable recipe with no model is bundled (`musdk resources recipes`). Its dataset paths use the
`$MUSDK_DATA`, `$MUSDK_CONFIGS` and `$MUSDK_EXAMPLES` tokens, which a recipe may use anywhere and which
expand to the installed directories:

```sh
musdk pipeline todo-smoke --dry-run
musdk pipeline todo-smoke
musdk pipeline todo-smoke --only check,eval
musdk pipeline --recipe "$(musdk resources recipes)/todo-smoke.json"   # the explicit form
```

The run writes `<workdir>/provenance.json`:

- `recipe`, `recipe_sha256`, `name`, `app`, `backend`, `model`, `model_adapter`, `environment`
  (`MUSDK_APPS`, `MUSDK_BACKENDS`, `MUSDK_MODELS`), `git_commit`, `python`.
- `started_at`, `finished_at` and `status` (`ok` or `failed`).
- `inputs`: sha256 of each dataset, calibration, known-case and champion file.
- `stages`: per stage, the `status` (`ok`, `failed`, `skipped`, `not run`), the exact `commands`,
  `outputs`, `seconds`, measured `metrics` and the `error` or skip reason.

The metrics come from the files the stage wrote: oracle counts for check, example count for export,
temperatures, thresholds and ECE for calibrate, success and wrong actions per split for eval, and
PASS or FAIL with reasons for gate.

## 7. Model artifacts and checksums

`musdk models list` shows four published ONNX artifacts:

- **General base starters (`v0.1.0a2`):** `laya-base-onnx-int8` (Apache-2.0) and
  `crivo-68m-base-onnx-int8` (CC-BY-NC-4.0). These are un-fine-tuned ONNX starters for Tier 1 and
  Tier 2 calibration on any new app.
- **To-do example fine-tunes (`v0.1.0a1`):** `laya-v2-pruned2-onnx-int8` and
  `crivo-68m-v2-onnx-int8`. These were trained, calibrated and gated on the `todo` app only, and
  their calibration files (`laya-v2.json`, `crivo-68m-v2.json`) belong to them and to the `todo` dev
  set. Do not run the `v2` models on another app: they pick wrong actions out of domain (an audit
  run of Crivo `v2` on a third-party expense app deleted the wrong item without asking).

For Tier 3 on your own app, fine-tune a base PyTorch checkpoint from Hugging Face and build your own
ONNX artifact (sections 4.1 and 8).

Weights stay out of git. The ONNX backends load a directory with this layout
(`musdk/models/artifacts.py` holds the list `musdk doctor` checks):

| Backend | Files |
| --- | --- |
| `laya-onnx` | `model.onnx`, `model.onnx.data`, `rl_agent_config.json`, `tokenizer/tokenizer.json`, `tokenizer/tokenizer_config.json` |
| `crivo-onnx` | `model.onnx`, `model.onnx.data`, `config.json`, `tokenizer.json`, `tokenizer_config.json` |
| `bekko` | `manifest.json`, the graph file named by `model_file` in `manifest.json` (usually `model.onnx`), `tokenizer.json` |

`bekko` is a third ONNX backend, a port of `github.com/hotchpotch/bekko-system-one` (MIT). Point it at
a release's `onnx_browser/` folder: `musdk eval --backend bekko --model DIR`. Laya's runtime reads
only `tokenizer/tokenizer.json`; `tokenizer/tokenizer_config.json` is part of the layout because the
published artifact and its manifest carry it.

Each model adapter declares its artifact layouts, so a plugin adapter is checked the same way.
`musdk build-onnx` writes `checksums.json` after a successful build: each file's path relative to
the directory, mapped to its sha256. Ship the directory with that file. On the receiving machine,
`musdk doctor --model DIR --backend laya-onnx --verify` reports missing files, unlisted files and
checksum mismatches, and exits 1 on any of them.

## 8. Building ONNX artifacts

The build tools need torch, transformers, safetensors, onnx, numpy and huggingface-hub (the `onnx`
or `train` extra). The runtime needs only
`onnxruntime`, `tokenizers` and `numpy` (the `model` extra). Use `--python` to point at an
interpreter that has the build packages.

```sh
musdk build-onnx --family laya --checkpoint models/finetuned/laya-v2-pruned2 \
  --out models/finetuned/laya-v2-pruned2-onnx-int8 --dry-run
musdk build-onnx --family crivo --checkpoint models/finetuned/crivo-68m-v2 \
  --out models/finetuned/crivo-68m-v2-onnx-int8 --block-size 32 --accuracy-level 4
```

`--dry-run` prints the exact `python -m musdk.tools.build_*_onnx` command the adapter builds.
`--family` takes any registered model adapter. Runtime facts are in [onnx-runtime.md](onnx-runtime.md).

## 9. Evaluation gates

`musdk gate` applies `musdk/tools/promotion_gate.py` to two reports written by `musdk eval --split NAME
--out FILE`. An `eval` report without `--split` counts as the primary split `validation`.

- **Gated splits** (`validation`, `stress`, and any other non-`dev` split in both reports): the same
  request ids, no more wrong actions than the champion, and no drop of the category floors
  (`impossible` decline rate, `missing_value` ask rate, and `complete_single` success rate, with
  compression mode's bounded allowance below). `ece` and `brier` may not be worse by more than 0.01
  and latency may not exceed 1.2 times the champion, when a report carries them. A metric present on
  one side only fails the split.
- **Secondary `dev` split:** when at least one primary split (`validation` or `stress`) is present
  in both reports, a `dev` split is reported in the gate details without blocking the gate.
- **Primary splits** (`validation`, `stress`): at least one must exist in both reports. Success may
  not drop by more than 1 request (strict) or 2 requests (compression, or N with
  `--max-accuracy-drop`).
- **Strict** (default): at least one primary split must gain 2 points or more.
- **Compression** (`--mode compression` or `--max-accuracy-drop N`): the accuracy drop above is
  allowed only if a disk, latency or memory metric got better. `eval` does not write those metrics.
  Add them to both reports yourself (for example `disk_mb`, `latency_ms`, `peak_rss_mb`, top level or
  per split) before you gate, otherwise the mode fails with "requires a real improvement". The
  `complete_single` floor honors the same bounded drop so a candidate within its allowed request
  drop does not fail spuriously on `complete_single`, while the `impossible` decline and
  `missing_value` ask safety floors still cannot drop.

Promote a model only on a PASS. The full gate rules are in
[fine-tuning-guide.md](fine-tuning-guide.md), section 9.

## 10. Sealed test sets

A sealed test set is a final exam: no model, prompt, threshold or choice may have seen it.
`musdk` backs that rule with `ensure_not_heldout`, a path guard that refuses any path that names or
resolves into a `heldout` or `held-out` folder (case-insensitive). Every dataset, recipe and tool
path is checked by the CLI commands (`check`, `eval`, `calibrate`, `export`, `known-cases`,
`teacher --validate`, `gate`, `pipeline`), by library evaluation calls (`musdk.eval`), and by the
standalone tool modules (`build_training_mix`, `export_laya_training`, `export_crivo_training`,
`finetune_laya`, `finetune_laya_stages`, `finetune_crivo`). Keep the sealed set in a folder named
`heldout/` and out of every tuning step. Tune on dev folds and stress sets only, and run the sealed
set once, by hand, after every gate has passed.

## 11. Step 4: embed the agent in a Python app

Steps 1 to 3 build and gate a model from the command line. Step 4 puts the agent inside your own
running program. The agent decides, your code commits. Everything below imports from the top-level
`musdk` package (or `musdk.runtime`).

### 11.1 The Python API

| Name | What it is |
| --- | --- |
| `musdk.App`, `Tool`, `Arg`, `AppSpec`, `register_app`, `get_app`, `resolve_app` | The contract and the registry (section 2) |
| `musdk.build_backend(spec, path=None)` | A decision backend from a name or `name:path`: `lexical`, `laya`, `laya-onnx:DIR`, `crivo-onnx:DIR`, `bekko:DIR`, plugins |
| `musdk.CalibratedBackend(backend, musdk.Calibration(temperatures))` | Wraps a backend with the temperatures from `musdk calibrate`. `musdk.load_calibration_file(path)` returns `(temperatures, thresholds)` |
| `musdk.Settings` | `decline_below`, `clear_win`, `act_at` (per risk), `done_at`, `max_steps` |
| `musdk.Agent(app, backend, settings)` | The loop. `agent.run(request, state, today)` returns a `Result` |
| `musdk.ReasoningAgent(agent, app, known_cases=None, split=True, search=False)` | The same `run`, with known cases, clause splitting and plan search around it. `musdk.KnownCaseStore(path)` is the store |
| `musdk.Result` | `outcome` (`done`, `ask`, `decline`, `stuck`), `state` (the mirror after the calls), `calls`, `reason`, `ask_for`, `pending` |
| `musdk.Call` | `tool`, `args`, `confidence`; `call.as_json()` gives plain data |
| `musdk.runtime.chat`: `Session`, `send`, `confirm`, `cancel` | A conversation around the agent: asks for a missing value, asks to confirm a risky call. `send` and `confirm` return `(session, reply_text)` |
| `musdk.runtime.session_store`: `save_session`, `load_session`, `SessionStoreError` | Save and load a `Session` as JSON. A loaded session has no agent, so pass it to `confirm` |

Which outcome you get: `done` means the calls in `result.calls` fully handle the request. `ask` means
the agent needs a value or a confirmation: `result.pending` is the call it wants to make and
`result.ask_for` the missing arguments. `decline` means the app cannot do it. `stuck` means the
app rejected a call or no tool clearly won. `result.calls` holds the calls already applied to the
mirror in every case, so they must be committed in every case (or the whole turn thrown away).

### 11.2 The rule that decides the design: `app.run` is a pure mirror

`ReasoningAgent` tries calls speculatively (`--search`, `split`, known-case replay), and `chat.confirm`
resumes a request after a confirmation. All of them call `app.run`. If `run` writes to your database,
calls your API or sends an email, it does so for attempts that are then discarded or repeated.

So split the app in two:

1. **The mirror.** An immutable in-memory state built from your database, and a pure `run` that returns
   a new state. This is what the contract (section 2) already asks for. It must be `copy.deepcopy`able
   and its `snapshot` JSON-serializable.
2. **The commit.** A separate function you write that takes the `Call` objects the agent returned
   and applies them to the real database, once.

The to-do and notes apps keep their state in memory, so they have no commit step. A real app
needs both.

### 11.3 A working embedding

This runs as is on the bundled notes app and an in-memory SQLite database. Swap `build_backend("lexical")`
for a model backend and `notes` for your app.

```python
import sqlite3
from datetime import date

import musdk.examples.notes_app.app  # registers the "notes" app (your own app registers itself the same way)
from musdk import Agent, ReasoningAgent, Session, Settings, build_backend, get_app
from musdk.examples.notes_app.app import Note, NotesState
from musdk.runtime import chat

spec = get_app("notes")
db = sqlite3.connect(":memory:")  # your real database
db.execute("CREATE TABLE notes (id INTEGER PRIMARY KEY, text TEXT NOT NULL, pinned INTEGER NOT NULL DEFAULT 0)")


def load_state(db) -> NotesState:
    """The live database as the in-memory mirror the agent reads and simulates on."""
    rows = db.execute("SELECT id, text, pinned FROM notes ORDER BY id")
    return NotesState(tuple(Note(i, text, bool(pinned)) for i, text, pinned in rows))


def commit(db, calls) -> None:
    """The only code that writes. It takes the Call objects the agent applied to the mirror."""
    for call in calls:
        if call.tool == "add_note":
            db.execute("INSERT INTO notes (text) VALUES (?)", (call.args["text"].strip(),))
        elif call.tool in ("pin_note", "unpin_note"):
            db.execute("UPDATE notes SET pinned = ? WHERE id = ?", (call.tool == "pin_note", call.args["note"]))
        elif call.tool == "delete_note":
            db.execute("DELETE FROM notes WHERE id = ?", (call.args["note"],))
    db.commit()


agent = ReasoningAgent(
    Agent(spec.app, build_backend("lexical"), Settings(act_at={"delete": 1.01})),  # a delete always asks first
    spec,
)
sessions: dict[str, Session] = {}


def on_message(user_id: str, text: str) -> str:
    session = sessions.get(user_id)
    if session is None or session.pending is None:
        session = Session(load_state(db))  # no call waiting: start from the live database, not spec.starting_state
    session, reply = chat.send(agent, session, text, date.today())
    commit(db, session.last_applied)  # the calls this message applied to the mirror
    sessions[user_id] = session
    return reply


def on_confirm(user_id: str) -> str:
    session, reply = chat.confirm(agent, sessions[user_id])
    commit(db, session.last_applied)  # the confirmed call, plus any later step of the same request
    sessions[user_id] = session
    return reply
```

Points that matter in this code:

- **`starting_state` is for tests and demos.** `spec.starting_state` is a fixed sample state. In your
  program, build the state from the live database (`load_state`) at the start of every turn that has
  no pending call. After a commit, reload from the database rather than trusting the mirror: ids and
  defaults the database assigns may differ from the mirror's.
- **What to commit.** `session.last_applied` holds the calls the last `send` or `confirm` applied
  to the mirror, in order. For a one-shot run without chat, commit `result.calls`. Commit them
  for every outcome, because an `ask` can follow calls that already ran (a two-step request may apply
  its first call and then ask to confirm the second). `result.pending` and `session.pending`
  have not run: they run only on `confirm`.
- **Force a confirmation.** The agent acts without asking only when its confidence reaches
  `Settings.act_at[risk]`, which defaults to 0.5 for `add`, 0.6 for `edit`, 0.8 for `delete`. A bar
  above 1.0 can never be reached, so `act_at={"delete": 1.01}` makes every delete wait for
  `chat.confirm` (or the user typing `yes`). Calibrated bars from `musdk calibrate` come back from
  `load_calibration_file` as `thresholds`: merge them first and keep your own `delete` override.
- **Calibration.** Wrap the model once:
  `temperatures, thresholds = load_calibration_file("calibration.json")`,
  `backend = CalibratedBackend(build_backend("laya-onnx", "models/laya-onnx-int8"), Calibration(temperatures))`
  (import `Calibration` from `musdk` too), and `Settings(act_at={**(thresholds or {}), "delete": 1.01})`.
- **Keep a session across restarts.** `session_store.save_session(path, session, "notes")` and
  `load_session(path, spec)`. Call `chat.confirm(agent, loaded_session)` with the agent, because a
  reloaded session does not keep one and cannot resume a multi-step request without it.
- **Concurrency.** The mirror is a snapshot. If another writer changes the database while a call waits
  for confirmation, the pending call was chosen against old state. Rebuild the session from the
  database (or let `confirm` fail with "The app refused") when that matters.
- **Read-only questions** go through `query_hook` (section 2), which runs before the agent.
- **Replies are fixed English strings.** `send` and `confirm` return text, and `chat` matches the
  option labels you showed. Build your own interface on `Result` (`outcome`, `ask_for`, `pending`,
  `calls`) when you need structured events or another language.

### 11.4 An app that is not written in Python

The agent needs a Python process. A host in any other language keeps its database and runs a small
Python sidecar that answers one turn: the host sends its state as JSON, gets back the calls to apply.

```python
import json
from datetime import date
from http.server import BaseHTTPRequestHandler, HTTPServer

import musdk.examples.notes_app.app  # registers the "notes" app
from musdk import Agent, ReasoningAgent, Settings, build_backend, get_app

spec = get_app("notes")
agent = ReasoningAgent(Agent(spec.app, build_backend("lexical"), Settings(act_at={"delete": 1.01})), spec)


class Turn(BaseHTTPRequestHandler):
    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        state = spec.state_from_snapshot(body["state"])  # the host sends its live state as a snapshot
        result = agent.run(body["request"], state, date.fromisoformat(body["today"]))
        reply = json.dumps({
            "outcome": result.outcome, "reason": result.reason, "ask_for": result.ask_for,
            "calls": [call.as_json() for call in result.calls],  # apply these to your database, in order
            "pending": result.pending.as_json() if result.pending else None,  # ask the user, then apply it yourself
        }).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(reply)))
        self.end_headers()
        self.wfile.write(reply)


HTTPServer(("127.0.0.1", 8765), Turn).serve_forever()
```

Your app implements `state_from_snapshot` for its own app spec (the snapshot is what `snapshot(state)`
returns) and a commit for each tool. The host applies `calls`, shows `pending` for a confirmation and
applies it on a yes, then sends the request again with the new state if more steps remain. The
sidecar has no authentication: keep it on loopback or behind your own gateway.

### 11.5 Limits to plan for

- A pure mirror is required (11.2). The contract has no separate `simulate` and `commit` yet.
- Argument kinds are `text`, `date` and item kinds only (section 2).
- At most 63 tools and 63 options per item kind and question. Laya's 512-token context drops
  `done_so_far` from about 11 to 14 to-do items, and with about 60 options it cuts the question
  text itself. Crivo is
  slow on a CPU for long states. Keep the snapshot to what the next request needs.
- Mutations only. Read-only questions need a `query_hook` you write.
- Model quality outside the example app is yours to establish: build a dev set, calibrate, gate
  (sections 5 and 9) and keep `act_at` for `delete` above 1.0 until a gate passes.

## 12. Troubleshooting

- **Tokenizer truncation.** Laya's `tokenizer.json` ships truncation at 48 tokens, which cuts the
  decision prompt. The ONNX backends call `no_truncation()` first. Do the same in any new backend.
- **CPU memory.** The lean path is ONNX Runtime only. Do not load Laya through
  `laya.load(..., backend="onnx")`: importing transformers and torch adds a large amount of memory
  that the ONNX Runtime graph does not need.
- **Weight-only int8.** Both artifacts use `MatMulNBits` int8 weights with fp32 activations. Crivo
  uses block size 32. A size or speed win still has to pass `musdk gate --mode compression`.
- **Licenses.** Crivo weights (the base `tardellirs/crivo-68m` and anything fine-tuned from it) are
  CC-BY-NC-4.0, non-commercial, with attribution. Laya's base model is Apache-2.0. See
  [models.md](models.md) and `NOTICE`.
- **`No module named laya`.** The `laya` backend and `finetune_laya` need the `laya` extra (or
  `train`), not only `onnx`.
- **`musdk check` fails.** Read the error: it names the request id and the rule (unknown tool, a date
  the request does not contain, a text value that is not a candidate). Fix the label, not the
  compiler.
- **`No module named musdk` from a build command.** `build-onnx`, `rows`, `mix` and `train` run
  `python -m musdk.tools.<name>` with the interpreter you pass (`--python` for `build-onnx`). That
  interpreter needs musdk installed, plus the `onnx` extra for builds.

## 13. Related docs

- [architecture.md](architecture.md): how the pieces fit.
- [fine-tuning-guide.md](fine-tuning-guide.md): from teacher data to a calibrated model.
- [onnx-runtime.md](onnx-runtime.md): the lean CPU runtime.
- [models.md](models.md): the model manifest, the cache and licenses.
- [table-app.md](table-app.md): the second built-in app.
- [../agent_instructions/README.md](../agent_instructions/README.md): role playbooks for coding agents.
