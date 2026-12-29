"""Build a weight-only int8 ONNX artifact directory from a Laya checkpoint.

The export and MatMulNBits quantization scripts are vendored from github.com/gqgs/laya-onnx
(Apache-2.0; see musdk/tools/laya_onnx/LICENSE). Output directory layout:

    model.onnx + model.onnx.data   quantized graph and external weights
    rl_agent_config.json           Laya config and default temperatures
    tokenizer/                     Laya tokenizer files
"""

from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import onnx

HERE = Path(__file__).resolve().parent / "laya_onnx"


def build(checkpoint: Path, out_dir: Path, keep_work: bool = False) -> None:
    checkpoint = checkpoint.resolve()
    if not (checkpoint / "model.safetensors").is_file():
        raise FileNotFoundError(f"missing checkpoint weights under {checkpoint}")
    work = Path(tempfile.mkdtemp(prefix="laya-onnx-build-"))
    try:
        source = work / "source"
        source.mkdir(parents=True)
        shutil.copy2(HERE / "rl_common.py", source / "rl_common.py")
        shutil.copy2(checkpoint / "rl_agent_config.json", source / "rl_agent_config.json")
        shutil.copytree(checkpoint / "encoder", source / "encoder")
        shutil.copytree(checkpoint / "tokenizer", source / "tokenizer")
        (work / "model.safetensors").symlink_to(checkpoint / "model.safetensors")
        shutil.copy2(HERE / "export_onnx.py", work / "export_onnx.py")
        shutil.copy2(HERE / "quantize_weights.py", work / "quantize_weights.py")
        shutil.copy2(HERE / "verify_weights.py", work / "verify_weights.py")

        subprocess.run([sys.executable, "export_onnx.py", "export"], cwd=work, check=True)
        subprocess.run([sys.executable, "quantize_weights.py"], cwd=work, check=True)
        quantized = work / "web" / "public" / "models" / "model_int8.onnx"
        if not quantized.is_file():
            raise FileNotFoundError(f"quantizer did not write {quantized}")
        out_dir = out_dir.resolve()
        out_dir.mkdir(parents=True, exist_ok=True)
        model = onnx.load(str(quantized))
        onnx.save_model(model, str(out_dir / "model.onnx"), save_as_external_data=True,
                        all_tensors_to_one_file=True, location="model.onnx.data", size_threshold=0,
                        convert_attribute=False)
        shutil.copy2(checkpoint / "rl_agent_config.json", out_dir / "rl_agent_config.json")
        target_tokenizer = out_dir / "tokenizer"
        if target_tokenizer.exists():
            shutil.rmtree(target_tokenizer)
        shutil.copytree(checkpoint / "tokenizer", target_tokenizer)
        for path in (out_dir / "model.onnx", out_dir / "model.onnx.data"):
            print(f"{path.name}: {path.stat().st_size / (1024 * 1024):.1f} MiB")
    finally:
        if not keep_work:
            shutil.rmtree(work, ignore_errors=True)
        else:
            print(f"work directory kept: {work}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path, help="artifact output directory")
    parser.add_argument("--keep-work", action="store_true", help="keep the temporary fp32 ONNX build")
    args = parser.parse_args(argv)
    build(args.checkpoint, args.out, args.keep_work)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
