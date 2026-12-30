"""Build a weight-only int8 ONNX artifact from a fine-tuned Crivo checkpoint.

Output layout mirrors the Laya ONNX artifact: model.onnx + model.onnx.data, config.json,
tokenizer.json and tokenizer_config.json. Encoder MatMul weights become MatMulNBits int8
blocks; the scorer stays fp32.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import tempfile
from pathlib import Path
from typing import Any

from musdk.tools.build_laya_onnx import INSTALL_HINT, save_artifact

DEFAULT_BLOCK_SIZE = 32
REQUIRED = ("model.safetensors", "config.json", "model.py", "tokenizer.json", "tokenizer_config.json")


def _import(name: str) -> Any:
    """Import a build dependency lazily, so `--help` works without the onnx extra."""
    import importlib

    os.environ.setdefault("PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION", "python")
    try:
        return importlib.import_module(name)
    except ImportError as error:
        raise ImportError(f"{error.name or name} is not installed; {INSTALL_HINT}") from error


def check_checkpoint(checkpoint: Path) -> None:
    """Raise FileNotFoundError naming every file a Crivo checkpoint is missing."""
    missing = [name for name in REQUIRED if not (checkpoint / name).is_file()]
    if missing:
        raise FileNotFoundError(f"checkpoint {checkpoint} is missing: {', '.join(missing)}")


def load_model(checkpoint: Path) -> Any:
    load_file = _import("safetensors.torch").load_file
    transformers = _import("transformers")
    ModernBertConfig, ModernBertModel = transformers.ModernBertConfig, transformers.ModernBertModel
    sys.path.insert(0, str(checkpoint))
    sys.modules.pop("model", None)  # another checkpoint's model.py may already be cached
    try:
        import model as crivo_model
    finally:
        sys.path.remove(str(checkpoint))

    cfg = json.loads((checkpoint / "config.json").read_text())
    cfg.pop("decision", None)
    mc = ModernBertConfig(**{k: v for k, v in cfg.items() if k not in ("architectures",)})
    mc._attn_implementation = "eager"
    model = crivo_model.DecisionModel(ModernBertModel(mc), mc.hidden_size)
    model.load_state_dict(load_file(str(checkpoint / "model.safetensors")), strict=True)
    return model.eval()


def export_wrapper(model: Any) -> Any:
    torch = _import("torch")

    class ExportWrapper(torch.nn.Module):
        def __init__(self, model: Any) -> None:
            super().__init__()
            self.model = model

        def forward(self, input_ids: Any, attention_mask: Any, opt_positions: Any,
                    opt_mask: Any, qtype: Any) -> Any:
            return self.model(input_ids, attention_mask, opt_positions, opt_mask, qtype, head_fp32=True)

    return ExportWrapper(model)


def export_fp32(checkpoint: Path, out_path: Path) -> None:
    torch = _import("torch")
    model = export_wrapper(load_model(checkpoint))
    torch.backends.mha.set_fastpath_enabled(False)
    batch, seq, options = 2, 64, 3
    args = (
        torch.randint(0, 1000, (batch, seq), dtype=torch.long),
        torch.ones((batch, seq), dtype=torch.long),
        torch.tensor([[1, 10, 20], [1, 10, 20]], dtype=torch.long)[:, :options],
        torch.ones((batch, options), dtype=torch.bool),
        torch.tensor([0, 1], dtype=torch.long),
    )
    dynamic_axes = {
        "input_ids": {0: "batch", 1: "sequence"},
        "attention_mask": {0: "batch", 1: "sequence"},
        "opt_positions": {0: "batch", 1: "options"},
        "opt_mask": {0: "batch", 1: "options"},
        "qtype": {0: "batch"},
        "logits": {0: "batch", 1: "options"},
    }
    with torch.no_grad():
        torch.onnx.export(
            model, args, str(out_path),
            input_names=["input_ids", "attention_mask", "opt_positions", "opt_mask", "qtype"],
            output_names=["logits"], dynamic_axes=dynamic_axes, opset_version=17, dynamo=False,
        )


def _quantize_weight(weight: Any, block_size: int) -> tuple[Any, Any]:
    np = _import("numpy")
    k, n = weight.shape
    blocks = (k + block_size - 1) // block_size
    padded = np.zeros((n, blocks * block_size), dtype=np.float32)
    padded[:, :k] = weight.T
    grouped = padded.reshape(n, blocks, block_size)
    scales = np.abs(grouped).max(axis=-1) / 127.0
    scales[scales == 0] = 1.0
    packed = (np.clip(np.rint(grouped / scales[:, :, None]), -127, 127) + 128).astype(np.uint8)
    restored = (packed.astype(np.float32) - 128) * scales[:, :, None]
    assert np.all(np.abs(restored - grouped) <= scales[:, :, None] * 0.501 + 1e-6)
    return packed, scales


def quantize_weights(source: Path, destination: Path, block_size: int = DEFAULT_BLOCK_SIZE,
                     accuracy_level: int = 4) -> int:
    np = _import("numpy")
    onnx = _import("onnx")
    helper, numpy_helper = onnx.helper, onnx.numpy_helper
    model = onnx.load(str(source))
    initializers = {w.name: w for w in model.graph.initializer}
    removed: set[str] = set()
    added = []
    count = 0
    for node in model.graph.node:
        if node.op_type != "MatMul" or node.input[1] not in initializers:
            continue
        module_parts = node.name.strip("/").split("/")
        if "scorer" in module_parts:
            continue
        weight_name = node.input[1]
        weight = numpy_helper.to_array(initializers[weight_name]).astype(np.float32)
        if weight.ndim != 2 or not np.isfinite(weight).all():
            raise ValueError(f"{node.name}: unsupported weight shape or values")
        k, n = weight.shape
        packed, scales = _quantize_weight(weight, block_size)
        qname, sname = weight_name + "_q8", weight_name + "_scales"
        added.extend([numpy_helper.from_array(packed, qname), numpy_helper.from_array(scales, sname)])
        node.CopyFrom(helper.make_node(
            "MatMulNBits", [node.input[0], qname, sname], list(node.output),
            name=node.name + "_Q8", domain="com.microsoft", K=k, N=n, bits=8,
            block_size=block_size, accuracy_level=accuracy_level,
        ))
        removed.add(weight_name)
        count += 1
    kept = [tensor for tensor in model.graph.initializer if tensor.name not in removed]
    del model.graph.initializer[:]
    model.graph.initializer.extend(kept + added)
    if not any(item.domain == "com.microsoft" for item in model.opset_import):
        model.opset_import.append(helper.make_opsetid("com.microsoft", 1))
    onnx.save(model, str(destination))
    onnx.checker.check_model(str(destination))
    return count


def build(checkpoint: Path, out_dir: Path, block_size: int = DEFAULT_BLOCK_SIZE,
          accuracy_level: int = 4) -> None:
    if block_size < 1:
        raise ValueError(f"block_size must be positive, got {block_size}")
    checkpoint = checkpoint.resolve()
    check_checkpoint(checkpoint)
    onnx = _import("onnx")
    out_dir = out_dir.resolve()
    with tempfile.TemporaryDirectory(prefix="crivo-onnx-build-") as temp:
        temp_dir = Path(temp)
        fp32 = temp_dir / "model_fp32.onnx"
        quantized = temp_dir / "model_int8.onnx"
        export_fp32(checkpoint, fp32)
        count = quantize_weights(fp32, quantized, block_size, accuracy_level)
        save_artifact(onnx.load(str(quantized)), out_dir)
    for name in ("config.json", "tokenizer.json", "tokenizer_config.json"):
        shutil.copy2(checkpoint / name, out_dir / name)
    print(f"Quantized {count} MatMul weights; wrote {out_dir}")
    for path in (out_dir / "model.onnx", out_dir / "model.onnx.data"):
        print(f"{path.name}: {path.stat().st_size / (1024 * 1024):.1f} MiB")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--block-size", type=int, default=DEFAULT_BLOCK_SIZE)
    parser.add_argument("--accuracy-level", type=int, default=4)
    args = parser.parse_args(argv)
    if args.block_size < 1:
        parser.error("--block-size must be positive")
    try:
        build(args.checkpoint, args.out, args.block_size, args.accuracy_level)
    except (ImportError, OSError, ValueError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
