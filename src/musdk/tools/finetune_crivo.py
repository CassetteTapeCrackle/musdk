"""Fine-tune a Crivo checkpoint (tardellirs/crivo-17m or crivo-68m layout) on typed-decision rows.

Rows are the JSONL that `export_crivo_training` writes: {type, state, instructions, criteria, target, src}.
Each row becomes one sequence, laid out exactly as `crivo_onnx.encode_question` lays it out at inference:

    [CLS] instructions [SEP] state [SEP] [OPT] option_1 [OPT] option_2 ...

The loss is soft cross-entropy between the softmax over the option scores and the row's target. The
base state is truncated to fit `--max-length`, as in Crivo's own trainer. `--out` is a full checkpoint
(model.safetensors, config.json, model.py, crivo.py, tokenizer files): `CrivoBackend` loads it and
`musdk build-onnx --family crivo` converts it.

    python -m musdk.tools.export_crivo_training --input data/train/decision_examples.jsonl \
        --out-dir data/train/crivo
    python -m musdk.tools.finetune_crivo --data data/train/crivo/train.jsonl \
        --eval-data data/train/crivo/val.jsonl --base models/crivo-17m --out models/finetuned/crivo \
        --device cuda --dry-run

`--dry-run` validates the rows and the base directory and prints the plan without importing torch.
Never train on or point this tool at heldout data.
"""

from __future__ import annotations

import argparse
import json
import math
import random
import shutil
import sys
from collections import Counter
from collections.abc import Callable
from pathlib import Path
from typing import Any, Protocol

from musdk.eval.folds import ensure_not_heldout

EncodedItem = tuple[list[int], list[int], int, list[float]]


class TokenizerLike(Protocol):
    cls_token_id: int
    sep_token_id: int
    opt_id: int

    def encode(self, text: str) -> list[int]: ...

INSTALL_HINT = "install the training extra first: pip install 'musdk-ai[train]'"
QUESTION_TYPES = {"noul": 0, "choice": 1}
NOUL_FALSE = "No."
NOUL_TRUE = "Yes."
REQUIRED_BASE_FILES = ("model.safetensors", "config.json", "model.py", "tokenizer.json", "tokenizer_config.json")
COPIED_FILES = ("config.json", "model.py", "crivo.py", "tokenizer.json", "tokenizer_config.json")
MIN_STATE_TOKENS = 16  # a row whose options and question leave less room than this is skipped
HEAD_LR_MULTIPLIER = 5.0  # the scorer head learns faster than the pretrained encoder
WARMUP_FRACTION = 0.03
GRAD_CLIP = 1.0


# ---------------------------------------------------------------------------------------------
# Rows and encoding (pure Python: no torch, no tokenizers)
# ---------------------------------------------------------------------------------------------

def render(content: object) -> str:
    if content is None:
        return ""
    if isinstance(content, str):
        return content.strip()
    return json.dumps(content, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def option_texts(qtype: str, criteria: object) -> list[str]:
    """Option texts in target order; identical to crivo_onnx.option_texts."""
    if qtype == "choice":
        if not isinstance(criteria, dict) or not criteria:
            raise TypeError("choice criteria must be a non-empty mapping")
        texts = []
        for key, value in criteria.items():
            detail = render(value)
            texts.append(f"{key}: {detail}" if detail and detail != key else str(key))
        return texts
    if qtype == "noul":
        crit = criteria if isinstance(criteria, dict) else {}
        false, true = render(crit.get("false")), render(crit.get("true"))
        return [f"false: {false}" if false else NOUL_FALSE, f"true: {true}" if true else NOUL_TRUE]
    raise ValueError(f"unsupported question type {qtype!r} (use choice or noul)")


def validate_row(row: object, where: str) -> dict[str, object]:
    """Check one training row and return it with a normalised target (sums to one)."""
    if not isinstance(row, dict):
        raise TypeError(f"{where}: row must be an object")
    for key in ("type", "state", "instructions", "criteria", "target"):
        if key not in row:
            raise ValueError(f"{where}: missing {key!r}")
    try:
        texts = option_texts(row["type"], row["criteria"])
    except (TypeError, ValueError) as error:
        raise ValueError(f"{where}: {error}") from None
    target = row["target"]
    if not isinstance(target, list) or len(target) != len(texts):
        raise ValueError(f"{where}: target needs {len(texts)} values, one per option")
    if not all(isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v) and v >= 0
               for v in target):
        raise ValueError(f"{where}: target values must be finite and non-negative numbers")
    total = float(sum(target))
    if total <= 0:
        raise ValueError(f"{where}: target must have a positive sum")
    return {**row, "target": [float(v) / total for v in target]}


def load_rows(path: Path) -> list[dict[str, object]]:
    """Read and validate a Crivo training JSONL file; raises ValueError naming file and line."""
    if not path.is_file():
        raise ValueError(f"{path}: row file not found")
    rows = []
    with path.open(encoding="utf-8") as file:
        for line_number, line in enumerate(file, start=1):
            if not line.strip():
                continue
            where = f"{path}:{line_number}"
            try:
                row = json.loads(line)
            except json.JSONDecodeError as error:
                raise ValueError(f"{where}: invalid JSON: {error}") from None
            rows.append(validate_row(row, where))
    if not rows:
        raise ValueError(f"{path}: row file has no rows")
    return rows


def encode_row(tok: TokenizerLike, row: dict[str, object], max_length: int) -> EncodedItem | None:
    """Token ids, option marker positions, question type id and target; None if the row cannot fit.

    Same layout as crivo_onnx.encode_question. Only the state is cut when the sequence is too long.
    """
    options = [tok.encode(text) for text in option_texts(str(row["type"]), row["criteria"])]
    instructions = tok.encode(render(row["instructions"]))
    budget = max_length - 3 - len(instructions) - sum(len(option) + 1 for option in options)
    if budget < MIN_STATE_TOKENS:
        return None
    state = tok.encode(render(row["state"]))[:budget]
    ids = [tok.cls_token_id, *instructions, tok.sep_token_id, *state, tok.sep_token_id]
    positions = []
    for option in options:
        positions.append(len(ids))
        ids += [tok.opt_id, *option]
    return ids, positions, QUESTION_TYPES[str(row["type"])], list(row["target"])


def encode_rows(tok: TokenizerLike, rows: list[dict[str, object]],
                max_length: int) -> tuple[list[EncodedItem], int]:
    """Encode every row that fits; returns the items and how many rows were skipped."""
    items = [item for item in (encode_row(tok, row, max_length) for row in rows) if item is not None]
    return items, len(rows) - len(items)


def check_base(base: Path) -> dict[str, object]:
    """Verify the base checkpoint directory and return its config.json."""
    if not base.is_dir():
        raise ValueError(f"{base}: base checkpoint directory not found")
    missing = [name for name in REQUIRED_BASE_FILES if not (base / name).is_file()]
    if missing:
        raise ValueError(f"{base}: base checkpoint is missing {', '.join(missing)}")
    try:
        config = json.loads((base / "config.json").read_text(encoding="utf-8"))
    except json.JSONDecodeError as error:
        raise ValueError(f"{base / 'config.json'}: invalid JSON: {error}") from None
    if not isinstance(config, dict):
        raise TypeError(f"{base / 'config.json'}: config must be a JSON object")
    if config.get("hidden_size") is None:
        raise ValueError(f"{base / 'config.json'}: not a Crivo encoder config (no hidden_size)")
    return config


def effective_max_length(requested: int, config: dict[str, object]) -> int:
    """The requested length, capped at the encoder's max_position_embeddings."""
    positions = config.get("max_position_embeddings")
    return min(requested, int(positions)) if isinstance(positions, int) and positions > 0 else requested


def learning_rate_factor(step: int, total: int) -> float:
    """Linear warmup over WARMUP_FRACTION of the steps, then linear decay towards zero."""
    warmup = max(1, int(total * WARMUP_FRACTION))
    if step < warmup:
        return (step + 1) / warmup
    return max(0.0, (total - step) / max(1, total - warmup))


def plan_report(args: argparse.Namespace, train_rows: list[dict[str, object]],
                eval_rows: list[dict[str, object]] | None,
                config: dict[str, object]) -> dict[str, object]:
    micro = math.ceil(len(train_rows) / args.batch_size) * args.epochs
    return {
        "dry_run": args.dry_run,
        "device": args.device,
        "base": str(args.base),
        "out": str(args.out),
        "data": str(args.data),
        "train_rows": len(train_rows),
        "train_types": dict(sorted(Counter(str(row["type"]) for row in train_rows).items())),
        "eval_data": None if args.eval_data is None else str(args.eval_data),
        "eval_rows": None if eval_rows is None else len(eval_rows),
        "epochs": args.epochs,
        "batch_size": args.batch_size,
        "grad_accum": args.grad_accum,
        "optimizer_steps": math.ceil(micro / args.grad_accum),
        "lr": args.lr,
        "head_lr": args.lr * HEAD_LR_MULTIPLIER,
        "seed": args.seed,
        "max_length": effective_max_length(args.max_length, config),
        "gradient_checkpointing": args.gradient_checkpointing,
    }


# ---------------------------------------------------------------------------------------------
# Training (imports torch lazily)
# ---------------------------------------------------------------------------------------------

def import_training_stack() -> tuple[Any, Callable[..., Any], Callable[..., Any], Any]:
    """torch, safetensors load/save and the tokenizers class, or ImportError with an install hint."""
    try:
        import torch
        from safetensors.torch import load_file, save_file
        from tokenizers import Tokenizer
    except ImportError as error:
        raise ImportError(f"{error.name or 'torch'} is not installed; {INSTALL_HINT}") from error
    return torch, load_file, save_file, Tokenizer


class CrivoTokenizer:
    """[CLS]/[SEP]/[OPT] ids and plain encoding, matching crivo_onnx._Tok."""

    def __init__(self, tokenizer_cls: Any, base: Path, decision: dict[str, object]) -> None:
        self._tok = tokenizer_cls.from_file(str(base / "tokenizer.json"))
        self._tok.no_truncation()
        self.cls_token_id = self._tok.token_to_id("[CLS]")
        self.sep_token_id = self._tok.token_to_id("[SEP]")
        self.pad_token_id = self._tok.token_to_id("[PAD]")
        self.opt_id = self._tok.token_to_id(str(decision.get("opt_token", "[OPT]")))
        if self.opt_id is None:
            self.opt_id = int(decision.get("opt_token_id", -1))
        missing = [name for name, value in (("[CLS]", self.cls_token_id), ("[SEP]", self.sep_token_id),
                                            ("[PAD]", self.pad_token_id), ("[OPT]", self.opt_id))
                   if value is None or value < 0]
        if missing:
            raise ValueError(f"{base / 'tokenizer.json'}: no token id for {', '.join(missing)}")

    def encode(self, text: str) -> list[int]:
        return self._tok.encode(text, add_special_tokens=False).ids if text else []


def load_base_model(torch: Any, load_file: Callable[[str], dict[str, Any]], base: Path,
                    config: dict[str, object]) -> Any:
    """The base DecisionModel (from the checkpoint's own model.py) with its weights loaded."""
    from transformers import ModernBertConfig, ModernBertModel

    sys.path.insert(0, str(base))
    sys.modules.pop("model", None)  # another checkpoint's model.py may already be cached
    try:
        import model as crivo_model
    finally:
        sys.path.remove(str(base))
    encoder_config = {key: value for key, value in config.items() if key not in ("decision", "architectures")}
    modern = ModernBertConfig(**encoder_config)
    modern._attn_implementation = "sdpa"
    model = crivo_model.DecisionModel(ModernBertModel(modern), modern.hidden_size)
    model.load_state_dict(load_file(str(base / "model.safetensors")), strict=True)
    return model


def collate(torch: Any, items: list[EncodedItem], pad_id: int,
            pad_multiple: int = 16) -> dict[str, Any]:
    """Pad encoded items into the tensors DecisionModel.forward takes, plus the target."""
    count = len(items)
    length = -(-max(len(ids) for ids, *_ in items) // pad_multiple) * pad_multiple
    width = max(len(positions) for _, positions, *_ in items)
    input_ids = torch.full((count, length), pad_id, dtype=torch.long)
    attention = torch.zeros((count, length), dtype=torch.long)
    positions_t = torch.zeros((count, width), dtype=torch.long)
    option_mask = torch.zeros((count, width), dtype=torch.bool)
    target = torch.zeros((count, width), dtype=torch.float)
    for row, (ids, positions, _, goal) in enumerate(items):
        input_ids[row, :len(ids)] = torch.tensor(ids)
        attention[row, :len(ids)] = 1
        positions_t[row, :len(positions)] = torch.tensor(positions)
        option_mask[row, :len(positions)] = True
        target[row, :len(goal)] = torch.tensor(goal)
    qtype = torch.tensor([item[2] for item in items], dtype=torch.long)
    return {"input_ids": input_ids, "attention_mask": attention, "opt_positions": positions_t,
            "opt_mask": option_mask, "qtype": qtype, "target": target}


def soft_cross_entropy(torch: Any, logits: Any, target: Any, mask: Any) -> Any:
    """Per-row cross-entropy of the option softmax against a soft target."""
    log_probs = logits.log_softmax(-1)
    return -(target * torch.where(mask, log_probs, torch.zeros_like(log_probs))).sum(-1)


def _forward(model: Any, batch: dict[str, Any]) -> Any:
    return model(batch["input_ids"], batch["attention_mask"], batch["opt_positions"],
                 batch["opt_mask"], batch["qtype"])


def evaluate(torch: Any, model: Any, items: list[EncodedItem], pad_id: int, device: str,
             batch_size: int) -> dict[str, float]:
    """Mean soft cross-entropy and top-1 accuracy (argmax against the target's argmax)."""
    model.eval()
    loss_sum, hits = 0.0, 0
    with torch.no_grad():
        for start in range(0, len(items), batch_size):
            batch = {k: v.to(device) for k, v in collate(torch, items[start:start + batch_size], pad_id).items()}
            logits = _forward(model, batch)
            loss_sum += float(soft_cross_entropy(torch, logits, batch["target"], batch["opt_mask"]).sum())
            hits += int((logits.argmax(-1) == batch["target"].argmax(-1)).sum())
    model.train()
    return {"loss": loss_sum / len(items), "accuracy": hits / len(items)}


def fit(torch: Any, model: Any, train_items: list[EncodedItem],
        eval_items: list[EncodedItem] | None, *, pad_id: int, device: str,
        epochs: int, batch_size: int, grad_accum: int, lr: float, seed: int, log_every: int = 50,
        log: Callable[[str], None] = print) -> dict[str, object]:
    """AdamW with gradient accumulation, linear warmup/decay and gradient clipping."""
    encoder = [p for name, p in model.named_parameters() if name.startswith("encoder.")]
    head = [p for name, p in model.named_parameters() if not name.startswith("encoder.")]
    groups = [{"params": encoder, "lr": lr, "weight_decay": 0.01},
              {"params": head, "lr": lr * HEAD_LR_MULTIPLIER, "weight_decay": 0.0}]
    optimizer = torch.optim.AdamW(groups, betas=(0.9, 0.98), eps=1e-6)
    base_lrs = [group["lr"] for group in optimizer.param_groups]
    micro_per_epoch = math.ceil(len(train_items) / batch_size)
    total_micro = micro_per_epoch * epochs
    total_steps = math.ceil(total_micro / grad_accum)
    use_autocast = device.startswith("cuda")
    model.to(device).train()
    step = micro = 0
    epoch_loss: list[float] = []
    eval_history: list[dict[str, float]] = []
    for epoch in range(epochs):
        order = list(range(len(train_items)))
        random.Random(seed + epoch).shuffle(order)
        running, batches = 0.0, 0
        for start in range(0, len(order), batch_size):
            chunk = [train_items[i] for i in order[start:start + batch_size]]
            batch = {k: v.to(device) for k, v in collate(torch, chunk, pad_id).items()}
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=use_autocast):
                logits = _forward(model, batch)
            loss = soft_cross_entropy(torch, logits.float(), batch["target"], batch["opt_mask"]).mean()
            (loss / grad_accum).backward()
            running += loss.item()
            batches += 1
            micro += 1
            if micro % grad_accum and micro != total_micro:
                continue
            factor = learning_rate_factor(step, total_steps)
            for group, base_lr in zip(optimizer.param_groups, base_lrs, strict=True):
                group["lr"] = base_lr * factor
            torch.nn.utils.clip_grad_norm_(model.parameters(), GRAD_CLIP)
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
            step += 1
            if step % log_every == 0:
                log(f"step {step}/{total_steps} loss {running / batches:.4f}")
        epoch_loss.append(running / max(1, batches))
        log(f"epoch {epoch + 1}/{epochs} train loss {epoch_loss[-1]:.4f}")
        if eval_items:
            eval_history.append(evaluate(torch, model, eval_items, pad_id, device, batch_size))
            log(f"epoch {epoch + 1}/{epochs} eval loss {eval_history[-1]['loss']:.4f} "
                f"accuracy {eval_history[-1]['accuracy']:.4f}")
    return {"steps": step, "epoch_loss": epoch_loss, "eval": eval_history}


def save_checkpoint(torch: Any, save_file: Callable[[dict[str, Any], str], None], model: Any,
                    base: Path, out: Path) -> None:
    """Write model.safetensors and copy the files `CrivoBackend` and `musdk build-onnx` read."""
    out.mkdir(parents=True, exist_ok=True)
    state = {name: tensor.detach().to(torch.float32).contiguous().cpu()
             for name, tensor in model.state_dict().items()}
    save_file(state, str(out / "model.safetensors"))
    for name in COPIED_FILES:
        if (base / name).is_file():
            shutil.copy2(base / name, out / name)


def resolve_device(torch: Any, requested: str) -> str:
    if requested != "auto":
        return requested
    if torch.cuda.is_available():
        return "cuda"
    if getattr(torch.backends, "mps", None) is not None and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def run_finetune(args: argparse.Namespace, train_rows: list[dict[str, object]],
                 eval_rows: list[dict[str, object]] | None,
                 config: dict[str, object]) -> dict[str, object]:
    for path in (args.data, args.eval_data, args.base, args.out):
        if path is not None:
            ensure_not_heldout(path)
    torch, load_file, save_file, tokenizer_cls = import_training_stack()
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = resolve_device(torch, args.device)
    tok = CrivoTokenizer(tokenizer_cls, args.base, config.get("decision") or {})
    max_length = effective_max_length(args.max_length, config)
    train_items, skipped = encode_rows(tok, train_rows, max_length)
    eval_items, eval_skipped = encode_rows(tok, eval_rows, max_length) if eval_rows else (None, 0)
    if not train_items:
        raise ValueError(f"no training row fits max_length={max_length}")
    model = load_base_model(torch, load_file, args.base, config)
    if args.gradient_checkpointing:
        model.encoder.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    summary = fit(torch, model, train_items, eval_items, pad_id=tok.pad_token_id, device=device,
                  epochs=args.epochs, batch_size=args.batch_size, grad_accum=args.grad_accum, lr=args.lr,
                  seed=args.seed, log_every=args.log_every)
    save_checkpoint(torch, save_file, model, args.base, args.out)
    return {**summary, "device": device, "train_items": len(train_items), "skipped": skipped,
            "eval_items": 0 if eval_items is None else len(eval_items), "eval_skipped": eval_skipped,
            "output_dir": str(args.out)}


# ---------------------------------------------------------------------------------------------
# Command line
# ---------------------------------------------------------------------------------------------

def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Fine-tune a Crivo checkpoint on exported decision rows.")
    parser.add_argument("--data", type=Path, required=True, help="training JSONL from export_crivo_training")
    parser.add_argument("--base", type=Path, required=True, help="Crivo checkpoint directory to start from")
    parser.add_argument("--out", type=Path, required=True, help="output checkpoint directory")
    parser.add_argument("--eval-data", type=Path, help="validation JSONL scored after every epoch")
    parser.add_argument("--device", default="auto", help="auto, cpu, cuda or mps")
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--grad-accum", type=int, default=1)
    parser.add_argument("--lr", type=float, default=2e-5, help="encoder learning rate")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--max-length", type=int, default=2048, help="tokens per sequence (state is cut)")
    parser.add_argument("--log-every", type=int, default=50, help="optimizer steps between log lines")
    parser.add_argument("--no-checkpointing", dest="gradient_checkpointing", action="store_false")
    parser.set_defaults(gradient_checkpointing=True)
    parser.add_argument("--dry-run", action="store_true", help="validate and print the plan, no torch")
    args = parser.parse_args(argv)
    try:
        for path in (args.data, args.eval_data, args.base, args.out):
            if path is not None:
                ensure_not_heldout(path)
    except ValueError as error:
        parser.error(str(error))
    if min(args.epochs, args.batch_size, args.grad_accum, args.log_every) < 1:
        parser.error("--epochs, --batch-size, --grad-accum and --log-every must be at least 1")
    if args.lr <= 0:
        parser.error("--lr must be positive")
    if args.max_length < 64:
        parser.error("--max-length must be at least 64")
    if args.out.resolve() == args.base.resolve():
        parser.error("--out must differ from --base")
    return args


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    try:
        config = check_base(args.base)
        train_rows = load_rows(args.data)
        eval_rows = None if args.eval_data is None else load_rows(args.eval_data)
    except (OSError, TypeError, ValueError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 1
    print(json.dumps(plan_report(args, train_rows, eval_rows, config), indent=2))
    if args.dry_run:
        return 0
    try:
        summary = run_finetune(args, train_rows, eval_rows, config)
    except (ImportError, OSError, ValueError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 1
    print(f"train items: {summary['train_items']}, skipped: {summary['skipped']}, "
          f"eval items: {summary['eval_items']}, optimizer steps: {summary['steps']}")
    print(f"epoch loss: {[round(value, 4) for value in summary['epoch_loss']]}")
    print(f"model saved to {summary['output_dir']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
