"""Two-stage Laya fine-tuning runner that reuses musdk.tools.finetune_laya.

Stage 1 trains on the balanced mix and saves to <out>/stage1. Stage 2 continues from that
checkpoint on the hard/oversampled mix at a lower learning rate and saves to <out>/stage2.
`--dry-run` validates and counts the Laya row files and prints the planned stages without
importing torch or laya.

Build the mixes and export Laya rows first (never from heldout):

    python -m musdk.tools.build_training_mix data/train/decision_examples_v3.jsonl \
        --out data/train/mix_balanced_v3.jsonl --seed 0
    python -m musdk.tools.build_training_mix data/train/decision_examples_v3.jsonl \
        --out data/train/mix_hard_v3.jsonl --seed 0 \
        --oversample-impossible 2 --oversample-hard 2
    python -m musdk.tools.export_laya_training --input data/train/mix_balanced_v3.jsonl \
        --out-dir data/train/laya_stage1 --val-fraction 0.1
    python -m musdk.tools.export_laya_training --input data/train/mix_hard_v3.jsonl \
        --out-dir data/train/laya_stage2 --val-fraction 0.1

Plan or run the stages:

    python -m musdk.tools.finetune_laya_stages \
        --stage-data data/train/laya_stage1/train.jsonl \
        --stage2-data data/train/laya_stage2/train.jsonl \
        --base models/laya-base --out models/finetuned/laya-v3-staged --device mps \
        --epochs1 3 --epochs2 2 --lr1 2.5e-5 --lr2 1.25e-5 --dry-run

After training, fit calibration on dev with `musdk calibrate` and evaluate with `musdk eval`.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path

FINETUNE_MODULE = "musdk.tools.finetune_laya"
# Matches the default head/encoder learning rate ratio in finetune_laya.py (1e-4 / 2.5e-5).
HEAD_LR_MULTIPLIER = 4.0


@dataclass(frozen=True)
class CommonSettings:
    device: str
    micro_batch: int
    grad_accum: int
    eval_batch: int
    loss: str
    seed: int
    log_every: int
    max_len: int | None
    head_max_len: int | None


@dataclass(frozen=True)
class StagePlan:
    stage: int
    data: Path
    rows: int
    base: Path
    out: Path
    epochs: int
    encoder_lr: float
    head_lr: float


def validate_laya_rows(path: Path) -> int:
    if not path.is_file():
        raise ValueError(f"{path}: row file not found")
    count = 0
    with path.open(encoding="utf-8") as file:
        for line_number, line in enumerate(file, start=1):
            if not line.strip():
                continue
            where = f"{path}:{line_number}"
            try:
                row = json.loads(line)
            except json.JSONDecodeError as error:
                raise ValueError(f"{where}: invalid JSON: {error}") from None
            _validate_row(row, where)
            count += 1
    if count == 0:
        raise ValueError(f"{path}: row file has no rows")
    return count


def _validate_row(row: object, where: str) -> None:
    if not isinstance(row, dict):
        raise TypeError(f"{where}: row must be an object")
    for key in ("state", "questions", "gold"):
        if not isinstance(row.get(key), dict):
            raise TypeError(f"{where}: {key} must be an object")
    questions = row["questions"]
    gold = row["gold"]
    if not questions:
        raise ValueError(f"{where}: questions must not be empty")
    if set(gold) != set(questions):
        raise ValueError(f"{where}: gold keys must match questions keys")
    for name, question in questions.items():
        if not isinstance(question, dict) or question.get("type") not in ("choice", "noul"):
            raise ValueError(f"{where}: question {name!r} needs a choice or noul type")
        gold_entry = gold[name]
        if not isinstance(gold_entry, dict) or not isinstance(gold_entry.get("probabilities"), dict):
            raise TypeError(f"{where}: gold {name!r} needs probabilities")


def build_plan(
    args: argparse.Namespace, stage1_rows: int, stage2_rows: int
) -> list[StagePlan]:
    stage1_out = args.out / "stage1"
    stage2_out = args.out / "stage2"
    return [
        StagePlan(
            stage=1,
            data=args.stage_data,
            rows=stage1_rows,
            base=args.base,
            out=stage1_out,
            epochs=args.epochs1,
            encoder_lr=args.lr1,
            head_lr=args.lr1 * HEAD_LR_MULTIPLIER,
        ),
        StagePlan(
            stage=2,
            data=args.stage2_data,
            rows=stage2_rows,
            base=stage1_out,
            out=stage2_out,
            epochs=args.epochs2,
            encoder_lr=args.lr2,
            head_lr=args.lr2 * HEAD_LR_MULTIPLIER,
        ),
    ]


def stage_command(stage: StagePlan, settings: CommonSettings) -> list[str]:
    command = [
        sys.executable,
        "-m",
        FINETUNE_MODULE,
        "--data", str(stage.data),
        "--base", str(stage.base),
        "--out", str(stage.out),
        "--device", settings.device,
        "--epochs", str(stage.epochs),
        "--encoder-lr", f"{stage.encoder_lr:g}",
        "--head-lr", f"{stage.head_lr:g}",
        "--micro-batch", str(settings.micro_batch),
        "--grad-accum", str(settings.grad_accum),
        "--eval-batch", str(settings.eval_batch),
        "--loss", settings.loss,
        "--seed", str(settings.seed),
        "--log-every", str(settings.log_every),
    ]
    if settings.max_len is not None:
        command.extend(["--max-len", str(settings.max_len)])
    if settings.head_max_len is not None:
        command.extend(["--head-max-len", str(settings.head_max_len)])
    return command


def plan_report(
    stages: list[StagePlan], settings: CommonSettings, is_dry_run: bool
) -> dict[str, object]:
    return {
        "dry_run": is_dry_run,
        "device": settings.device,
        "stages": [
            {
                "stage": stage.stage,
                "data": str(stage.data),
                "rows": stage.rows,
                "base": str(stage.base),
                "out": str(stage.out),
                "epochs": stage.epochs,
                "encoder_lr": stage.encoder_lr,
                "head_lr": stage.head_lr,
                "command": stage_command(stage, settings),
            }
            for stage in stages
        ],
    }


def _reject_heldout_paths(paths: list[Path], parser: argparse.ArgumentParser) -> None:
    for path in paths:
        if "heldout" in path.parts:
            parser.error(f"refusing to use heldout path {path}")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run two-stage Laya fine-tuning.")
    parser.add_argument("--stage-data", type=Path, required=True, help="stage 1 Laya JSONL rows")
    parser.add_argument("--stage2-data", type=Path, required=True, help="stage 2 Laya JSONL rows")
    parser.add_argument("--base", type=Path, default=Path("models/laya-base"))
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--epochs1", type=int, default=3)
    parser.add_argument("--epochs2", type=int, default=2)
    parser.add_argument("--lr1", type=float, default=2.5e-5)
    parser.add_argument("--lr2", type=float, default=1.25e-5)
    parser.add_argument("--micro-batch", type=int, default=2)
    parser.add_argument("--grad-accum", type=int, default=8)
    parser.add_argument("--eval-batch", type=int, default=2)
    parser.add_argument("--loss", choices=["rlcd", "soft-ce"], default="rlcd")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--max-len", type=int)
    parser.add_argument("--head-max-len", type=int)
    parser.add_argument("--log-every", type=int, default=100)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args(argv)

    _reject_heldout_paths(
        [args.stage_data, args.stage2_data, args.base, args.out], parser
    )
    if args.epochs1 < 1 or args.epochs2 < 1:
        parser.error("--epochs1 and --epochs2 must be at least 1")
    if args.lr1 <= 0 or args.lr2 <= 0:
        parser.error("--lr1 and --lr2 must be positive")
    if args.micro_batch < 1 or args.grad_accum < 1 or args.eval_batch < 1 or args.log_every < 1:
        parser.error("batch and log sizes must be positive")
    return args


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    try:
        stage1_rows = validate_laya_rows(args.stage_data)
        stage2_rows = validate_laya_rows(args.stage2_data)
    except (OSError, ValueError, TypeError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 1
    settings = CommonSettings(
        device=args.device,
        micro_batch=args.micro_batch,
        grad_accum=args.grad_accum,
        eval_batch=args.eval_batch,
        loss=args.loss,
        seed=args.seed,
        log_every=args.log_every,
        max_len=args.max_len,
        head_max_len=args.head_max_len,
    )
    stages = build_plan(args, stage1_rows, stage2_rows)
    print(json.dumps(plan_report(stages, settings, args.dry_run), indent=2))
    if args.dry_run:
        return 0
    if not args.base.exists():
        print(f"error: base model path {args.base} not found", file=sys.stderr)
        return 1
    for stage in stages:
        completed = subprocess.run(stage_command(stage, settings), check=False)
        if completed.returncode != 0:
            print(
                f"error: stage {stage.stage} failed with exit code {completed.returncode}",
                file=sys.stderr,
            )
            return completed.returncode or 1
        if not stage.out.exists():
            print(f"error: stage {stage.stage} did not create {stage.out}", file=sys.stderr)
            return 1
    print(f"final checkpoint: {stages[-1].out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
