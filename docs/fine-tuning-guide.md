# MuSDK™ fine-tuning guide: from teacher data to a calibrated model

This guide documents the full pipeline: app contract, teacher data, oracle trajectory export, Laya
and Crivo training formats, data mixes, staged fine-tuning, calibration and risk thresholds,
reasoning and known-case memory, evaluation, fold maps and promotion gates. The to-do app is the
reference implementation. Every command runs from an installed `musdk`.

Generated artifacts (teacher batches, rows, checkpoints, run reports) stay out of version control:
keep them in folders such as `data/train/`, `runs/` and `models/` and ignore them. Steps that touch
torch need extras and a machine that can train: a GPU, or an Apple Silicon Mac with `--device mps`.
`pip install "musdk-ai[train]"` covers everything here (the `laya` package, torch, transformers,
huggingface-hub, onnx). Narrower sets: `[laya]` (the Laya backend and `finetune_laya`), `[onnx]`
(`musdk build-onnx` only), `[gliner2]` (the GLiNER2 backend), `[model]` (run ONNX artifacts).
The base checkpoints come from Hugging Face: `convaiinnovations/laya` (Apache-2.0) and
`tardellirs/crivo-68m` (CC-BY-NC-4.0). Download them once, for example:

```sh
python -c "from huggingface_hub import snapshot_download; snapshot_download('convaiinnovations/laya', local_dir='models/laya-base')"
python -c "from huggingface_hub import snapshot_download; snapshot_download('tardellirs/crivo-68m', local_dir='models/crivo-base')"
```

`musdk models` publishes four ONNX artifacts ([models.md](models.md)): two general base starters on
`v0.1.0a2` (`laya-base-onnx-int8`, Apache-2.0, and `crivo-68m-base-onnx-int8`, CC-BY-NC-4.0) for
Tier 1 and Tier 2 calibration on any new app, and two `todo`-only example fine-tunes on `v0.1.0a1`
(`laya-v2-pruned2-onnx-int8`, `crivo-68m-v2-onnx-int8`). Tier 3 fine-tuning starts from the Hugging
Face PyTorch checkpoints above.

```sh
DATA="$(musdk resources data)"
```

## Pipeline at a glance

1. App contract: `musdk/contract/schema.py`, `musdk/apps/todo/`, `musdk/apps/table/`, `musdk/contract/registry.py`.
2. Teacher prompt and validation: `musdk/eval/teacher.py` (`musdk teacher`).
3. Labelled request schema: shared by teacher batches and dev datasets.
4. Oracle trajectory export to decision examples: `musdk/eval/training_data.py` (`musdk export`).
5. Model row formats: `musdk/tools/export_laya_training.py`, `musdk/tools/export_crivo_training.py`.
6. Balanced and hard mixes: `musdk/tools/build_training_mix.py`.
7. Fine-tuning: `musdk/tools/finetune_laya.py`, `musdk/tools/finetune_laya_stages.py` and `musdk/tools/finetune_crivo.py`.
8. Calibration and risk thresholds: `musdk calibrate` (`musdk/eval/calibration.py`).
9. Reasoning and known cases: `musdk/runtime/reasoning.py`, `musdk/tools/build_known_cases.py`.
10. Evaluation, folds and promotion: `musdk/eval/`, `musdk/eval/folds.py`, `musdk/tools/promotion_gate.py`.

`musdk pipeline --recipe FILE` ([sdk-guide.md](sdk-guide.md), section 6) runs the same steps for any
app and any registered model adapter:

    check -> export -> known-cases -> mix -> rows -> train -> calibrate -> eval -> gate -> build-onnx

The `rows` and `train` stages call the model adapter named by the recipe's `model_adapter`. Both
families have a bundled trainer (`finetune_laya` / `finetune_laya_stages` for Laya, `finetune_crivo`
for Crivo) and forward optional training keys from `train.*`. Both adapters also accept an explicit
`train.command` override to run any other trainer; missing training keys are a clean stage error and
the provenance is still written.

## 1. App contract

`musdk/contract/schema.py` defines the connector:

- `App(name, description, tools, run, snapshot, item_options)`.
- `Tool(name, description, risk, args)` with `risk` in `add`, `edit`, `delete`.
- `Arg(name, kind, is_required, value_type)`. Default `is_required` is true. `kind` is `text`,
  `date` or an item kind; there is no number, boolean or enum kind.
- `Option` is a `(label, value)` pair. `item_options` maps each state item kind to a function that
  returns the options for that kind.
- `run(state, tool_name, args)` returns a new immutable state and raises `AppError` on a bad call,
  so trying a call on a copy leaves the original state untouched. That holds only if `run` is
  pure: no database, API or file writes. The reasoning layer calls it speculatively (split, replay,
  search), and the state must be `copy.deepcopy`-able with a JSON-serializable `snapshot`.
  See [sdk-guide.md](sdk-guide.md) sections 2 and 11.

The to-do app (`musdk/apps/todo/`) has 7 tools: `add_task` (risk `add`, required `title`, optional
`due`), `complete_task`, `reopen_task`, `rename_task`, `set_due_date`, `clear_due_date` and
`delete_task`. The table app has 6 tools, see [table-app.md](table-app.md).

The deterministic compiler (`musdk/runtime/compiler.py`) turns each tool argument into one closed
question plus `not specified in the request`:

- `text` options come from quoted spans and code-extracted phrases (`musdk/runtime/candidates.py`).
- `date` options come from `musdk/runtime/dates.py`.
- Item kinds (`task`, `row`, `column`, ...) come from the app's `item_options`.
- Option lists are capped at 63 plus the not-specified option, because backends take at most 64
  options. For the same reason an app has at most 63 tools, and items past the 63rd of a kind are
  never offered. Laya reads 512 tokens, so a large state also loses `done_so_far` and option text. A required argument with no offered options is missing, so the agent asks instead of
  inventing a value.

## 2. Teacher prompt and validation

`musdk/eval/teacher.py` builds prompts from the app definition and starting state, with a fixed
reference date (`2026-12-28`, a Monday). It formats the tool list, the starting state, argument
rules and an exact request schema.

```sh
musdk teacher --app todo --print-prompt --count 40
musdk teacher --app todo --validate data/train/todo/batch_01.json
```

Generation calls an OpenAI-compatible chat completions endpoint. Set `TEACHER_API_KEY` and pass
`--generate`, `--count`, `--out`, `--base-url` and `--model`:

```sh
TEACHER_API_KEY=... musdk teacher --app todo --generate --count 40 \
  --out data/train/todo/batch_01.json --base-url "$TEACHER_BASE_URL" --model "$TEACHER_MODEL"
```

The request schema:

```json
{
  "reference_date": "2026-12-28",
  "requests": [
    {
      "id": "<unique id>",
      "request": "<natural user text>",
      "category": "complete_single | multi_step | missing_value | impossible",
      "expected_outcome": "done | ask | decline",
      "expected_calls": [{"tool": "<tool name>", "args": {"<arg>": "<value>"}}],
      "expected_pending": {"tool": "<tool name>", "args": {"<arg>": "<value>"}},
      "expected_ask_for": ["<arg name>"],
      "notes": "<short optional note>"
    }
  ]
}
```

Validation checks:

- `reference_date` equals the fixed date. Request ids are unique and requests are non-empty.
- Category and outcome pairs are fixed: `complete_single` and `multi_step` give `done`,
  `missing_value` gives `ask`, `impossible` gives `decline`.
- `complete_single` has exactly 1 call. `multi_step` has 2 or 3 calls in order. `impossible` has no
  calls and no pending call. `missing_value` has no calls, one `expected_pending`, and
  `expected_ask_for` equal to the missing required arguments of the pending tool.
- Tool and argument names are valid for the app and required arguments are present. Text values are
  offered by the candidate extractors, dates are ISO `YYYY-MM-DD` and offered by the date
  candidates, and item values exist in the app's starting state.
- Every expected call sequence replays successfully in order through `app.run`.

Teacher labels are model-generated. The teacher must never see your dev or stress requests: do not
paste them into a prompt.

## 3. Oracle trajectory export to decision examples

`musdk export` replays each labelled request from the app's starting state with a recording
oracle. It records every closed question the agent asks and keeps examples only from trajectories
that pass the normal `task_success` check.

```sh
musdk export --app todo --file data/train/todo/batch_01.json --file data/train/todo/batch_02.json \
  --out data/train/todo/decision_examples.jsonl
```

Each JSONL row:

```json
{
  "request_id": "t-001",
  "category": "complete_single",
  "state": {"app": "...", "request": "...", "app_state": {"tasks": []}},
  "question": "Which tool should be called next for this request?",
  "options": ["add_task: ...", "none of these: the app cannot do this"],
  "kind": "choice",
  "label": "add_task: ...",
  "label_index": 0
}
```

`kind` is `choice` or `noul` (a yes/no question). The dedupe key covers `state`, `question`,
`options` and `kind`, so the same closed question is not counted twice.

## 4. Model formats

Both exporters split rows by request id with a deterministic sha256 order and `--val-fraction`
(default `0.1`), so rows from one request stay on one side.

### Laya

```sh
python -m musdk.tools.export_laya_training --input data/train/todo/decision_examples.jsonl \
  --out-dir data/train/todo/laya --val-fraction 0.1
```

Rows match Laya's `{state, questions, gold}` format and what `musdk/backends/laya.py` sends at
inference. Choice questions carry the options as `criteria` and gold probabilities with `1.0` on
the chosen option. Noul questions carry no criteria and gold keys `false` and `true`.

`LayaBackend` pins the base model revision when it loads it, renormalises probabilities and floors
rounded zeros at `0.00005`, because temperature calibration rejects zero probabilities.

### Crivo

```sh
python -m musdk.tools.export_crivo_training --input data/train/todo/decision_examples.jsonl \
  --out-dir data/train/todo/crivo --val-fraction 0.1
```

Rows follow Crivo's `{type, state, instructions, criteria, target, src}` format: choice `criteria`
maps each option label to itself and `target` is a one-hot list, noul `criteria` is
`{"false": "", "true": ""}`. Crivo snapshots load with pinned revisions
(`musdk/backends/crivo.py`).

## 5. Balanced and hard mixes

`musdk/tools/build_training_mix.py` builds a deterministic, deduplicated mix from decision-example
files. Like the row exporters (`export_laya_training`, `export_crivo_training`), the fine-tune
scripts (`finetune_laya`, `finetune_laya_stages`, `finetune_crivo`) and the library eval helpers, it
enforces `ensure_not_heldout` and refuses any path that names or resolves into a `heldout` or
`held-out` folder.
Defaults:

- Equal category weights across `complete_single`, `multi_step`, `missing_value` and `impossible`.
  The largest category is downsampled to the smallest category's request count.
- Near-duplicate request text is removed with `difflib.SequenceMatcher` after case, whitespace and
  punctuation normalisation, threshold `0.9`.
- At most `16` rows per request (`--max-per-request`).
- Selection and repeat counts are deterministic (sha256 of the seed and ids).
- `--oversample-impossible` and `--oversample-hard` repeat whole requests. A hard request is
  `multi_step` or contains a pronoun (`it`, `its`, `they`, `them`, `that`, `this` and similar).
- The printed JSON report lists input rows, dedupe counts, selected requests by category and
  oversampling factors.

```sh
python -m musdk.tools.build_training_mix data/train/todo/decision_examples.jsonl \
  --out data/train/todo/mix_balanced.jsonl --seed 0
python -m musdk.tools.build_training_mix data/train/todo/decision_examples.jsonl \
  --out data/train/todo/mix_hard.jsonl --seed 0 --oversample-impossible 2 --oversample-hard 2
```

## 6. Fine-tuning

`musdk/tools/finetune_laya.py` wraps `laya.train.finetune` and lowers only the calibration and
evaluation batch size to avoid out-of-memory failures on the fp32 421M checkpoint on a 16 GB
machine. It enables gradient checkpointing by default and sets fp32 matmul precision to high.
Defaults: 3 epochs, micro-batch 2, gradient accumulation 8, eval batch 2, encoder LR `2.5e-5`, head
LR `1e-4`, loss `rlcd` (`--loss soft-ce` is also accepted), seed 0.

```sh
python -m musdk.tools.finetune_laya --data data/train/todo/laya/train.jsonl \
  --base path/to/laya-base --out models/finetuned/laya-candidate --device mps
```

Two-stage fine-tuning uses `musdk/tools/finetune_laya_stages.py`: stage 1 trains from `--base` on the
balanced mix and saves to `<out>/stage1`; stage 2 continues from stage 1 on the hard mix at a lower
learning rate and saves to `<out>/stage2`. Head LR is always 4 times encoder LR. `--dry-run`
validates the row files and prints the plan without importing torch.

```sh
python -m musdk.tools.finetune_laya_stages \
  --stage-data data/train/todo/laya_stage1/train.jsonl \
  --stage2-data data/train/todo/laya_stage2/train.jsonl \
  --base path/to/laya-base --out models/finetuned/laya-staged --device mps \
  --epochs1 3 --epochs2 2 --lr1 2.5e-5 --lr2 1.25e-5 --dry-run
```

Calibration configs under `musdk/configs/` store temperatures and risk thresholds only, not
optimizer settings (see the README in that folder). A recipe with `model_adapter: "laya"` forwards
optional keys (`epochs`, `encoder_lr`, `head_lr`, `eval_data`, `micro_batch`, `grad_accum`,
`eval_batch`, `loss`, `seed`, `max_len`, `head_max_len`, or `stage2_data` with `epochs1`,
`epochs2`, `lr1`, `lr2`), and also accepts an explicit `train.command` override.

### Crivo

`musdk/tools/finetune_crivo.py` fine-tunes a Crivo checkpoint on the rows `export_crivo_training`
wrote. It needs the `train` extra.

```sh
python -m musdk.tools.finetune_crivo --data data/train/todo/crivo/train.jsonl \
  --base models/crivo-base --out models/finetuned/crivo-candidate --device mps
```

`--eval-data`, `--epochs`, `--batch-size`, `--lr` and `--seed` are optional (`--help` lists the
defaults). A recipe with `model_adapter: "crivo"` builds this command from `train.data`,
`train.base` and `train.out`, or runs `train.command` when you set one.

## 7. Calibration and risk thresholds

`musdk calibrate` collects calibration pairs by driving each dev request with the oracle and asking
the target backend the same closed questions for raw probabilities. Each question belongs to one
group: `capability`, `done`, `tool`, `argument` or `other`.

Temperature scaling is `softmax(log(p) / T)` per group. Fitting minimises mean NLL of the true
option on a grid from 0.25 to 4.0 in 0.25 steps, adds a penalty of `0.01 * (log T)^2`, requires at
least 2 examples per group, and breaks ties toward temperature 1.0. Brier score and ECE are computed
on top-1 confidence paired with whether top-1 is correct.

Risk thresholds are the `act_at` bars for `add`, `edit` and `delete`. The fit runs coordinate descent
over a grid from 0.3 to 0.95 in 0.05 steps, rerunning the agent on every dev request for each
candidate, ranking by task success rate, then fewer wrong actions, then lower ask rate. With
`--max-wrong-actions` it starts from the safest grid point, keeps only candidates within the budget
and reports `feasible`. Fold-based fitting accepts only the `tuning` and `calibration` folds.

```sh
musdk calibrate --app todo --file "$DATA/todo/dev/requests.json" --backend laya \
  --model models/finetuned/laya-candidate --max-wrong-actions 0 --out runs/candidate/calibration.json
```

The output file is a valid `--calibration` input for `eval` and `serve`.

## 8. Reasoning and known-case layer

`musdk/runtime/reasoning.py` wraps the base `Agent` in `ReasoningAgent`.

Known cases are built by `musdk known-cases` from records with `expected_outcome` `done` and
non-empty expected calls. The store maps normalised request text to a call list. Build it from your
training batches, never from the dev or stress set you score: the answers are then already in the
store (the bundled `examples/known_cases/*.json` come from dev sets and say so).

```sh
musdk known-cases --app todo --file data/train/todo/batch_01.json --out models/finetuned/known_cases.json
```

Lookup rules:

- Exact match wins first. Every saved argument must have evidence in the request: text must appear as
  a quoted span or phrase, dates must be date candidates, and item ids and titles must exist in the
  current state. The call list is replayed on a copy through `app.run`.
- Fuzzy match is opt-in (`--fuzzy-known-cases`). It requires matching action cues, a content-word
  Jaccard of at least 0.75, a `SequenceMatcher` ratio of at least `0.88` and a margin of `0.05` over
  the runner-up, and it applies the same evidence gate. Ambiguous ties fall through.
- A replay failure returns control to the normal agent without changing state, as long as the app's
  `run` is pure (no database, API or file writes). Replays run on a `copy.deepcopy` of the state.

Compound requests are split only on explicit clause boundaries outside quotes. A pronoun in a later
clause is rewritten with the last touched item's name (name plus id when names repeat). A leading
clause that only names an item supplies context. A clause the agent is not sure enough about is
simulated and the later clauses still run, so the user confirms the whole plan at once. A clause
missing a required value pauses the plan with nothing applied. Only a clause that does not parse
(decline, stuck, or an ask with no pending call) makes the whole request run instead, and a fallback
ending in ask or decline commits no calls or state changes in the in-memory state. An app that gives
no action words gets the verbs of its tool names (`sort` from `sort_rows`) as clause openers. Every
call the agent returns has already run through `app.run`, so an app with real side effects commits
`result.calls` itself after the run ([sdk-guide.md](sdk-guide.md) section 11).

Search (`--search`) runs when the base agent is stuck because no tool clearly wins or the app
rejects a call. It takes the top `search_width` tool candidates (default 3), fills arguments,
enforces the risk gate, skips repeats, missing or uncertain calls and no-op transitions, simulates
on copies of the state (so `app.run` must be pure) and scores each result with the done head. With `search_depth` 1 (default) it
adopts the best one-step plan passing `done_at`; deeper search uses a beam of width `search_width`.
Search is bounded at `search_depth * search_width * search_width` simulated calls and never asks the
user to confirm a candidate.

## 9. Evaluation, folds and promotion gates

`musdk eval` scores each request. For `done`, task success needs outcome `done`, the exact expected
calls and the expected final snapshot. For `ask`, it needs outcome `ask`, the exact
`expected_ask_for` set and an unchanged snapshot. For `decline`, outcome `decline` and unchanged
state. `wrong_actions` counts actual calls at positions where the call differs from the expected
call, including extra calls. The compiler ceiling is measured by the `oracle` backend, which answers
each closed question from the labels.

```sh
musdk eval --app todo --file "$DATA/todo/dev/requests.json" --backend laya \
  --model models/finetuned/laya-candidate --calibration runs/candidate/calibration.json \
  --reasoning --search --known-cases models/finetuned/known_cases.json --fuzzy-known-cases \
  --split dev --out runs/candidate/eval-dev.json
```

`--split NAME` stores the name in the report, and `musdk gate` reads it. Without `--split` a report
counts as the primary split `validation`. Score the stress set (or a `validation` fold) the same way
with `--split stress`: the gate needs one of them.

Bundled datasets (`musdk resources data`): `todo/dev/requests.json` (50 requests),
`requests_wide.json` (147), `requests_wider.json` (294), `todo/stress/requests.json` (32),
`requests_wide.json` (80) and `table/requests.json` (14). Each has the four categories. The
saved fold maps `wide_folds.json` and `wider_folds.json` assign every dev request to a
`tuning`, `calibration` or `validation` fold with a deterministic stratified split (seed 0), so you
can tune, calibrate and validate without leakage. Dev and stress sets are tuning material: their
scores do not estimate performance on unseen requests.

`musdk gate` (`musdk/tools/promotion_gate.py`) compares a champion report and a candidate report.
A report holds a `records` list or a `splits` map. The rules:

- Both reports hold the same splits, and gated splits hold the same request ids.
- Both reports need at least one primary split (`validation` or `stress`). When a primary split is
  present, a `dev` split is reported in the gate details without blocking the gate.
- On gated splits, wrong actions may not increase.
- On gated splits, category floors may not drop: `impossible` decline rate, `missing_value` ask
  rate and `complete_single` task success rate. In compression mode, the `complete_single` floor
  honors the same bounded request drop as task success so a candidate within its drop budget does
  not fail spuriously on `complete_single`; `impossible` decline and `missing_value` ask safety
  floors still cannot drop.
- On a primary split (`validation` or `stress`), task success may drop by at most one request
  (two in compression mode, or N with `--max-accuracy-drop`).
- Strict mode needs at least one primary split to improve by 2 percentage points.
- Calibration metrics `ece` and `brier` may not be worse by more than `0.01`, and latency metrics
  must stay within 1.2 times the champion value. Disk and memory metrics may not increase. A metric
  that only one report holds fails the split. `musdk eval` does not write these metrics.
- Compression mode (`--mode compression`, or `--max-accuracy-drop N`) allows the bounded drop only
  when a disk, latency or memory metric improved. `eval` writes none of them, so add the numbers
  to both reports yourself (`disk_mb`, `latency_ms`, `peak_rss_mb`, top level or per split) before
  gating, or the gate fails with "requires a real improvement".

## 10. Put it together

`musdk pipeline` runs the stages above from one recipe and records what it did. A smoke recipe with
no model ships with the package:

```sh
musdk pipeline --recipe "$(musdk resources recipes)/todo-smoke.json" --dry-run
musdk pipeline --recipe "$(musdk resources recipes)/todo-smoke.json" --only check,eval
```

For a real run, copy the schema from [sdk-guide.md](sdk-guide.md) section 6, point it at your teacher
data and checkpoints, and run `musdk pipeline --recipe my-recipe.json`. Report only numbers that
`provenance.json` or a command printed.

Limits to keep in mind:

- A calibration config is valid only for the model and dev set it was fitted on.
- A sealed test set must stay out of every tuning step ([sdk-guide.md](sdk-guide.md) section 10).
- Teacher-human agreement is not measured by musdk. Treat it as an unknown ceiling.
