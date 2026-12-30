"""Fine-tune Laya on one device with a bounded evaluation/calibration batch size.

`laya.train.finetune` scores the base and fine-tuned checkpoints with `calibration_records` at
batch size 16, which runs out of memory for the fp32 421M checkpoint on a 16 GB Mac. This wrapper
calls the same `finetune` and lowers only that batch size, with gradient checkpointing available
to bound training activation memory.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from musdk.eval.folds import ensure_not_heldout

INSTALL_HINT = "install the training extra first: pip install 'musdk-ai[train]'"


def clamp_eval_batch(batch_size: int, limit: int) -> int:
    return min(batch_size, limit)


def run_finetune(args: argparse.Namespace) -> dict[str, object]:
    for path in (args.data, args.eval_data, args.base, args.out):
        if path is not None:
            ensure_not_heldout(path)
    try:
        import torch
        from laya import train as laya_train
    except ImportError as error:
        raise ImportError(f"{error.name or 'torch'} is not installed; {INSTALL_HINT}") from error

    torch.set_float32_matmul_precision("high")
    original = laya_train.calibration_records

    def calibration_records(model, tok, items, device, max_len, head_max_len,
                            batch_size: int = 16, parallel: bool = False):
        return original(model, tok, items, device, max_len, head_max_len,
                        batch_size=clamp_eval_batch(batch_size, args.eval_batch), parallel=parallel)

    laya_train.calibration_records = calibration_records
    try:
        config = laya_train.TrainConfig(
            epochs=args.epochs,
            micro_batch=args.micro_batch,
            grad_accum=args.grad_accum,
            encoder_lr=args.encoder_lr,
            head_lr=args.head_lr,
            loss=args.loss,
            eval_data=None if args.eval_data is None else str(args.eval_data),
            gradient_checkpointing=args.gradient_checkpointing,
            amp=False,
            seed=args.seed,
            max_len=args.max_len,
            head_max_len=args.head_max_len,
            log_every=args.log_every,
        )
        return laya_train.finetune(
            data=str(args.data),
            model_dir=str(args.base),
            output_dir=str(args.out),
            config=config,
            device=args.device,
        )
    finally:
        laya_train.calibration_records = original


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Fine-tune Laya with bounded eval/calibration batches.")
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--base", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--eval-data", type=Path)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--micro-batch", type=int, default=2)
    parser.add_argument("--grad-accum", type=int, default=8)
    parser.add_argument("--eval-batch", type=int, default=2)
    parser.add_argument("--encoder-lr", type=float, default=2.5e-5)
    parser.add_argument("--head-lr", type=float, default=1e-4)
    parser.add_argument("--loss", choices=["rlcd", "soft-ce"], default="rlcd")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--max-len", type=int)
    parser.add_argument("--head-max-len", type=int)
    parser.add_argument("--log-every", type=int, default=100)
    parser.add_argument("--no-checkpointing", dest="gradient_checkpointing", action="store_false")
    parser.set_defaults(gradient_checkpointing=True)
    args = parser.parse_args(argv)
    try:
        for path in (args.data, args.eval_data, args.base, args.out):
            if path is not None:
                ensure_not_heldout(path)
    except ValueError as error:
        parser.error(str(error))

    try:
        summary = run_finetune(args)
    except ImportError as error:
        print(f"error: {error}", file=sys.stderr)
        return 1
    print(f"train items: {summary['train_items']}, calibration items: {summary['calibration_items']}, "
          f"eval items: {summary['eval_items']}, skipped: {summary['skipped']}")
    print(f"epoch loss: {[round(value, 4) for value in summary['epoch_loss']]}")
    print(f"temperature: {[round(value, 4) for value in summary['temperature']]}")
    print(f"model saved to {summary['output_dir']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
