# Tuning and evaluation

You own fine-tune runs, calibration configs, eval reports and the promotion decision input.

## Steps

1. Write a recipe (schema in `docs/sdk-guide.md`, section 6). Put the exact fine-tune command in
   `train.command`.
2. Dry-run it and read every command.
3. Run it. Read `<workdir>/provenance.json`: every stage `ok`, metrics present.
4. If the gate fails, change one thing (data mix, epochs, calibration budget), rerun, compare.

## Commands

```sh
musdk doctor
musdk pipeline --recipe recipes/<run>.json --dry-run
musdk pipeline --recipe recipes/<run>.json
musdk pipeline --recipe recipes/<run>.json --only calibrate,eval,gate
musdk gate --champion runs/champion/report.json --candidate runs/<run>/report.json
```

## Rules

- Tune and calibrate on dev folds and stress only. `musdk` refuses heldout paths. Do not work
  around the guard.
- Fit calibration on a different split from the one you gate on when folds exist.
- Name gate splits `validation` or `stress`. A split named `dev` is reported, not gated.
- A run that fails the gate is a result. Record it, do not delete it.
- Before a long run (fine-tune, ONNX build), say how long and how much memory it needs, and wait
  for a go.
