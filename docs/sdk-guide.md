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
  module calls `register_backend(name, factory)` and the name works in `--backend` everywhere.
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
   the ONNX artifact. This is the to-do app's Laya v2 and Crivo 68M v2 path.

## 4. Command reference

Exit codes: `0` success, `1` a failed check, gate or command, `2` a usage error. `--json` prints the
machine-readable report. `--out PATH` writes it to a file.

| Command | Wraps | Purpose |
| --- | --- | --- |
| `musdk apps [--json]` | `contract.registry` | List apps, their tools and risks, and the backends |
| `musdk doctor [--model DIR_OR_NAME --backend NAME --verify]` | `models.artifacts` | Python, optional packages, bundled resources, artifact layout and checksums |
| `musdk resources [data\|configs\|recipes\|examples]` | `resources` | Print where the bundled files are installed |
| `musdk models list\|fetch NAME\|path NAME [--from ARCHIVE]` | `models.manifest` | List known model artifacts, install one into the user cache with checksum verification |
| `musdk check --app A --file F [--file F2] [--lexical]` | `eval.evaluate_dataset` with the oracle | Validate datasets against the contract; fails unless the oracle scores every request with 0 wrong actions |
| `musdk eval --app A --file F --backend B [--model M] [flags]` | `eval.evaluate_dataset` | Run the agent on a dev or stress set; `--split NAME --out F` writes a gate-ready report |
| `musdk calibrate --app A --file F --backend B [--model M] [--max-wrong-actions N] --out F` | `eval.calibration` functions | Fit temperatures and risk thresholds; the output file is a valid `--calibration` input |
| `musdk teacher --app A --print-prompt --count N` | `eval.teacher.main` | Print the teacher prompt |
| `musdk teacher --app A --validate F` | `eval.teacher.main` | Validate a teacher batch |
| `musdk teacher --app A --generate --count N --out F --base-url U --model M` | `eval.teacher.main` | Ask an OpenAI-compatible endpoint (key in `TEACHER_API_KEY`) |
| `musdk export --app A --file F [--file F2] --out F.jsonl` | `eval.training_data.main` | Export decision examples from successful oracle trajectories |
| `musdk known-cases --app A --file F [--file F2] --out F.json` | `tools.build_known_cases` | Build the app's known-case store from labelled datasets: each completed request becomes a request to calls entry |
| `musdk build-onnx --family NAME --checkpoint C --out D [--dry-run]` | the model adapter's ONNX build tool (`tools.build_laya_onnx`, `tools.build_crivo_onnx`) | Build the int8 artifact, then write `checksums.json`; `NAME` is any registered model adapter |
| `musdk gate --champion F --candidate F [--mode strict\|compression]` | `tools.promotion_gate` | Compare two eval reports; exit 1 on FAIL |
| `musdk serve [web flags]` | `runtime.web` | Local chat demo; `musdk serve --help` lists the flags |
| `musdk pipeline --recipe F [--only S,S] [--skip S] [--dry-run]` | `musdk/pipeline` | Run the recipe stages in order and write provenance |

The agent flags shared by `eval` and `serve` are `--calibration`, `--reasoning`, `--known-cases`,
`--search`, `--search-depth`, `--search-width` and `--fuzzy-known-cases`. They mean the same thing
as in `python -m musdk.eval`.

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

# 3b. Known cases from the app's own labelled data
musdk known-cases --app todo --file $DATA/todo/dev/requests.json --out models/todo/known_cases.json

# 4. Calibrate on dev, evaluate dev and stress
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
`calibrate` with a general backend.

**A third app.** Write a module that calls `register_app(spec)` with the hooks it needs, name it in
`MUSDK_APPS` or an `musdk.apps` entry point (section 2), and add
`data/<app>/requests.json`. `musdk apps` then lists it and every command accepts
`--app <app>`: `check`, `eval`, `calibrate`, `teacher`, `export`, `known-cases`, and the tools
that take `--app`. Set `value_type` on every argument whose value is not a string or a date, and
build the known-case store from the app's own labelled data with `musdk known-cases`. Start with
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
adapters and the to-do recipe is the reference. Crivo has no bundled trainer, so a Crivo recipe sets
`train.command` and a missing one is a clean stage error, with the provenance still written.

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
    "files": ["$MUSDK_DATA/todo/dev/requests.json"],
    "out": "models/todo/known_cases.json"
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
| `train.data`, `train.base`, `train.out`, `train.device` | for train with an adapter | The adapter builds the fine-tune command; `train.outputs` lists extra outputs |
| `train.command`, `train.outputs` | for train without an adapter | Exact command list; outputs are recorded, not checked |
| `calibrate.file`, `calibrate.max_wrong_actions` | for calibrate | Writes `<workdir>/calibration.json`, which eval then uses |
| `eval.splits` | for eval | Split name to dataset; each writes `<workdir>/eval-<split>.json`, combined into `<workdir>/report.json` |
| `gate.champion`, `gate.mode`, `gate.max_accuracy_drop` | for gate | Compares the champion report with `<workdir>/report.json` |
| `onnx.adapter` (legacy `onnx.family`), `onnx.checkpoint`, `onnx.out`, `onnx.block_size`, `onnx.accuracy_level`, `onnx.keep_work` | for build-onnx | Builds the artifact and its `checksums.json`; the adapter defaults to `model_adapter` |

Name the gate's primary splits `validation` or `stress`: the gate needs at least one of them in both
reports. A split named `dev` counts as old dev and is reported, not gated on.

A runnable recipe with no model is bundled (`musdk resources recipes`). Its dataset paths use the
`$MUSDK_DATA`, `$MUSDK_CONFIGS` and `$MUSDK_EXAMPLES` tokens, which a recipe may use anywhere and which
expand to the installed directories:

```sh
musdk pipeline --recipe "$(musdk resources recipes)/todo-smoke.json" --dry-run
musdk pipeline --recipe "$(musdk resources recipes)/todo-smoke.json"
musdk pipeline --recipe "$(musdk resources recipes)/todo-smoke.json" --only check,eval
```

The run writes `<workdir>/provenance.json`:

- `recipe`, `recipe_sha256`, `name`, `app`, `backend`, `model`, `git_commit`, `python`.
- `started_at`, `finished_at` and `status` (`ok` or `failed`).
- `inputs`: sha256 of each dataset, calibration, known-case and champion file.
- `stages`: per stage, the `status` (`ok`, `failed`, `skipped`, `not run`), the exact `commands`,
  `outputs`, `seconds`, measured `metrics` and the `error` or skip reason.

The metrics come from the files the stage wrote: oracle counts for check, example count for export,
temperatures, thresholds and ECE for calibrate, success and wrong actions per split for eval, and
PASS or FAIL with reasons for gate.

## 7. Model artifacts and checksums

Weights stay out of git. The ONNX backends load a directory with this layout
(`musdk/models/artifacts.py` holds the list `musdk doctor` checks):

| Backend | Files |
| --- | --- |
| `laya-onnx` | `model.onnx`, `model.onnx.data`, `rl_agent_config.json`, `tokenizer/tokenizer.json` |
| `crivo-onnx` | `model.onnx`, `model.onnx.data`, `config.json`, `tokenizer.json`, `tokenizer_config.json` |
| `bekko` | `manifest.json`, `model.onnx`, `tokenizer.json` |

Each model adapter declares its artifact layouts, so a plugin adapter is checked the same way.
`musdk build-onnx` writes `checksums.json` after a successful build: each file's path relative to
the directory, mapped to its sha256. Ship the directory with that file. On the receiving machine,
`musdk doctor --model DIR --backend laya-onnx --verify` reports missing files, unlisted files and
checksum mismatches, and exits 1 on any of them.

## 8. Building ONNX artifacts

The build tools need torch, transformers, safetensors, onnx and numpy (the `onnx` extra). The runtime needs only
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

`musdk gate` applies `musdk/tools/promotion_gate.py`:

- **Strict** (default): a primary split (`validation` or `stress`) must improve task success by at
  least 2 points. Both reports must hold the same request ids. No split may lose more than 1
  request, add wrong actions or lower a category's success floor. Calibration and latency metrics,
  when present, must stay within tolerance.
- **Compression** (`--mode compression` or `--max-accuracy-drop N`): accuracy may drop by up to 2
  requests (or N) per primary split if disk, latency or memory improves.

Promote a model only on a PASS. The full gate rules are in
[fine-tuning-guide.md](fine-tuning-guide.md), section 9.

## 10. Sealed test sets

A sealed test set is a final exam: no model, prompt, threshold or choice may have seen it.
`musdk` backs that rule with a guard. Every dataset, recipe and tool path that contains a `heldout`
segment is refused by `check`, `eval`, `calibrate`, `export`, `known-cases`, `teacher --validate`,
`pipeline` and the training tools. Keep a sealed set in a folder named `heldout/` and it stays out
of every tuning step. Tune on dev folds and stress sets only, and run the sealed set once, by hand,
after every gate has passed.

## 11. Troubleshooting

- **Tokenizer truncation.** Laya's `tokenizer.json` ships truncation at 48 tokens, which cuts the
  decision prompt. The ONNX backends call `no_truncation()` first. Do the same in any new backend.
- **CPU memory.** The lean path is ONNX Runtime only. Do not load Laya through
  `laya.load(..., backend="onnx")`: importing transformers and torch adds a large amount of memory
  that the ONNX Runtime graph does not need.
- **Weight-only int8.** Both artifacts use `MatMulNBits` int8 weights with fp32 activations. Crivo
  uses block size 32. A size or speed win still has to pass `musdk gate --mode compression`.
- **Licenses.** Crivo weights are CC-BY-NC-4.0 (non-commercial). Laya's base model is Apache-2.0.
  See [models.md](models.md) and `NOTICE`.
- **`musdk check` fails.** Read the error: it names the request id and the rule (unknown tool, a date
  the request does not contain, a text value that is not a candidate). Fix the label, not the
  compiler.
- **`No module named musdk` from a build command.** `build-onnx`, `rows`, `mix` and `train` run
  `python -m musdk.tools.<name>` with the interpreter you pass (`--python` for `build-onnx`). That
  interpreter needs musdk installed, plus the `onnx` extra for builds.

## 12. Related docs

- [architecture.md](architecture.md): how the pieces fit.
- [fine-tuning-guide.md](fine-tuning-guide.md): from teacher data to a calibrated model.
- [onnx-runtime.md](onnx-runtime.md): the lean CPU runtime.
- [models.md](models.md): the model manifest, the cache and licenses.
- [table-app.md](table-app.md): the second built-in app.
- [../agent_instructions/README.md](../agent_instructions/README.md): role playbooks for coding agents.
