# Tuning and evaluation

You own fine-tune runs, calibration configs, eval reports and the promotion decision input.

## Steps

1. Write a recipe (schema in `docs/sdk-guide.md`, section 6). Set `"model_adapter": "laya"` or
   `"model_adapter": "crivo"` so the adapter builds the rows, train and ONNX commands.
   - `laya`: fill `train.data`, `train.base`, `train.out` and optional settings (`device`, `epochs`,
     `encoder_lr`, `head_lr`, `eval_data`, `micro_batch`, `grad_accum`, `eval_batch`, `loss`,
     `seed`, `max_len`, `head_max_len`). Set `train.stage2_data` (with `epochs1`, `epochs2`, `lr1`,
     `lr2`) to run two-stage fine-tuning (`musdk.tools.finetune_laya_stages`). You can also set an
     explicit `train.command` (a non-empty list of strings) to override the bundled trainer.
   - `crivo`: fill `train.data`, `train.base`, `train.out` and optional settings (`device`,
     `eval_data`, `epochs`, `batch_size`, `lr`, `seed`) to run the bundled PyTorch trainer
     (`musdk.tools.finetune_crivo`), or set an explicit `train.command` override (a non-empty list
     of strings) to run another trainer.
   - A recipe without `model_adapter` still runs `train.command` as a legacy fallback. Prefer an
     adapter.
2. For a third-party app, export `MUSDK_APPS=<module>` (or install the package with its
   `musdk.apps` entry point) before any command below. Without it every command exits `2` with
   `invalid choice`. `musdk pipeline` passes the variable on to its subprocesses.
3. Dry-run the recipe and read every command.
4. Run it. Read `<workdir>/provenance.json`: every stage `ok`, metrics present.
5. If the gate fails, change one thing (data mix, epochs, calibration budget), rerun, compare.

## Commands

```sh
musdk doctor
musdk pipeline --recipe recipes/<run>.json --dry-run
musdk pipeline --recipe recipes/<run>.json
musdk pipeline --recipe recipes/<run>.json --only calibrate,eval,gate
musdk gate --champion runs/champion/report.json --candidate runs/<run>/report.json
```

Fold-isolated calibration (fit on one fold, gate on another) uses a fold map and one fold name:

```sh
musdk calibrate --app <app> --file data/<app>/dev/requests.json --backend <backend> --model <path> \
  --folds data/<app>/dev/folds.json --fold calibration --out runs/<run>/calibration.json
```

`--fold` accepts only `tuning` and `calibration`. Check `musdk calibrate --help` for the exact flags
in your installed version.

## Rules

- Tune and calibrate on dev folds and stress only. `musdk` refuses heldout paths. Do not work
  around the guard.
- Fit calibration on a different split from the one you gate on when folds exist: fit on the
  `calibration` fold, gate on `validation` or `stress`.
- Name the gate's primary splits `validation` or `stress`: the gate needs at least one in both
  reports, and only a primary split can show the required win. When a `validation` or `stress` split
  is present, a `dev` split is reported in the gate details without blocking the gate (and cannot
  carry the promotion by itself).
- In compression mode (`--mode compression` or `--max-accuracy-drop N`), the `complete_single`
  category floor honors the bounded accuracy drop so a candidate within its drop budget does not
  fail spuriously on `complete_single`, while `impossible` decline and `missing_value` ask floors
  remain strict. Add a real disk, latency or memory metric to both reports before gating.
- A run that fails the gate is a result. Record it, do not delete it.
- Before a long run (fine-tune, ONNX build), say how long and how much memory it needs, and wait
  for a go.
