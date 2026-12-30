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

HERE = Path(__file__).resolve().parent / "laya_onnx"
INSTALL_HINT = "install the build extra first: pip install 'musdk-ai[onnx]'"
REQUIRED = ("model.safetensors", "rl_agent_config.json", "encoder", "tokenizer")
ARTIFACT_FILES = ("model.onnx", "model.onnx.data")


def check_checkpoint(checkpoint: Path) -> None:
    """Raise FileNotFoundError naming every file or folder a Laya checkpoint is missing."""
    missing = [name for name in REQUIRED
               if not ((checkpoint / name).is_dir() if name in ("encoder", "tokenizer")
                       else (checkpoint / name).is_file())]
    if missing:
        raise FileNotFoundError(f"checkpoint {checkpoint} is missing: {', '.join(missing)}")


def link_or_copy(source: Path, destination: Path) -> None:
    """Symlink the (large) weights, falling back to a copy where symlinks are not allowed."""
    try:
        destination.symlink_to(source)
    except OSError:
        shutil.copy2(source, destination)


def save_artifact(model: object, out_dir: Path) -> None:
    """Write model.onnx and its one external data file into out_dir, replacing any earlier build.

    onnx.save_model appends to an existing model.onnx.data, so the graph is saved into a clean
    staging directory first and only the two artifact files are replaced in out_dir.
    """
    import onnx

    out_dir.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="onnx-stage-", dir=out_dir) as staging:
        stage = Path(staging)
        onnx.save_model(model, str(stage / "model.onnx"), save_as_external_data=True,
                        all_tensors_to_one_file=True, location="model.onnx.data", size_threshold=0,
                        convert_attribute=False)
        for name in ARTIFACT_FILES:
            (out_dir / name).unlink(missing_ok=True)
            shutil.move(str(stage / name), str(out_dir / name))


def build(checkpoint: Path, out_dir: Path, keep_work: bool = False) -> None:
    checkpoint = checkpoint.resolve()
    check_checkpoint(checkpoint)
    try:
        import onnx
    except ImportError as error:
        raise ImportError(f"{error.name or 'onnx'} is not installed; {INSTALL_HINT}") from error
    work = Path(tempfile.mkdtemp(prefix="laya-onnx-build-"))
    try:
        source = work / "source"
        source.mkdir(parents=True)
        shutil.copy2(HERE / "rl_common.py", source / "rl_common.py")
        shutil.copy2(checkpoint / "rl_agent_config.json", source / "rl_agent_config.json")
        shutil.copytree(checkpoint / "encoder", source / "encoder")
        shutil.copytree(checkpoint / "tokenizer", source / "tokenizer")
        link_or_copy(checkpoint / "model.safetensors", work / "model.safetensors")
        shutil.copy2(HERE / "export_onnx.py", work / "export_onnx.py")
        shutil.copy2(HERE / "quantize_weights.py", work / "quantize_weights.py")
        shutil.copy2(HERE / "verify_weights.py", work / "verify_weights.py")

        subprocess.run([sys.executable, "export_onnx.py", "export"], cwd=work, check=True)
        subprocess.run([sys.executable, "quantize_weights.py"], cwd=work, check=True)
        quantized = work / "web" / "public" / "models" / "model_int8.onnx"
        if not quantized.is_file():
            raise FileNotFoundError(f"quantizer did not write {quantized}")
        out_dir = out_dir.resolve()
        save_artifact(onnx.load(str(quantized)), out_dir)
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
    try:
        build(args.checkpoint, args.out, args.keep_work)
    except (ImportError, OSError, ValueError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
