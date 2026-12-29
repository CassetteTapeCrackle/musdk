"""Model adapter registry tests: built-in command lists and plugin loading in a fresh interpreter."""

from __future__ import annotations

import subprocess
import sys
import textwrap
from pathlib import Path

import pytest

from musdk.models import adapters, artifacts

ROOT = Path(__file__).resolve().parents[1]


def test_built_in_adapters_are_registered():
    assert {"laya", "crivo"} <= set(adapters.model_adapter_names())
    assert adapters.get_model_adapter("laya").name == "laya"
    with pytest.raises(ValueError, match="unknown model adapter 'nope'"):
        adapters.get_model_adapter("nope")


def test_artifact_layouts_come_from_the_adapters_and_keep_their_keys():
    assert artifacts.ARTIFACT_LAYOUTS["laya-onnx"] == (
        "model.onnx", "model.onnx.data", "rl_agent_config.json", "tokenizer/tokenizer.json")
    assert artifacts.ARTIFACT_LAYOUTS["crivo-onnx"][2] == "config.json"
    assert "bekko" in artifacts.ARTIFACT_LAYOUTS


def test_laya_commands():
    laya = adapters.get_model_adapter("laya")
    assert laya.rows_command(Path("ex.jsonl"), Path("rows"), 0.1, "py") == [
        "py", "-m", "musdk.tools.export_laya_training", "--input", "ex.jsonl", "--out-dir", "rows",
        "--val-fraction", "0.1"]
    train = {"data": "rows", "base": "base", "out": "ck"}
    assert laya.train_command(train, "py") == [
        "py", "-m", "musdk.tools.finetune_laya", "--data", "rows", "--base", "base", "--out", "ck"]
    assert laya.train_command({**train, "device": "cpu"}, "py")[-2:] == ["--device", "cpu"]
    assert laya.build_onnx_command(Path("ck"), Path("art"), {"keep_work": True}, "py") == [
        "py", "-m", "musdk.tools.build_laya_onnx", "--checkpoint", "ck", "--out", "art", "--keep-work"]
    assert "--keep-work" not in laya.build_onnx_command(Path("ck"), Path("art"), {}, "py")


def test_laya_train_names_the_missing_key():
    with pytest.raises(ValueError, match=r"train\.base"):
        adapters.get_model_adapter("laya").train_command({"data": "rows", "out": "ck"}, "py")


def test_crivo_commands():
    crivo = adapters.get_model_adapter("crivo")
    assert crivo.rows_command(Path("ex.jsonl"), Path("rows"), 0.2, "py")[1:3] == [
        "-m", "musdk.tools.export_crivo_training"]
    assert crivo.build_onnx_command(Path("ck"), Path("art"), {}, "py") == [
        "py", "-m", "musdk.tools.build_crivo_onnx", "--checkpoint", "ck", "--out", "art",
        "--block-size", "32", "--accuracy-level", "4"]
    assert crivo.build_onnx_command(Path("ck"), Path("art"), {"block_size": 64, "accuracy_level": 2},
                                    "py")[-4:] == ["--block-size", "64", "--accuracy-level", "2"]
    assert crivo.train_command({"command": ["train", "--x"]}, "py") == ["train", "--x"]


def test_crivo_train_without_a_command_raises():
    with pytest.raises(ValueError, match=r"train\.command"):
        adapters.get_model_adapter("crivo").train_command({}, "py")


def test_duplicate_adapter_name_raises():
    existing = adapters.get_model_adapter("laya")
    from dataclasses import replace

    with pytest.raises(ValueError, match="already registered"):
        adapters.register_model_adapter(replace(existing, backends=("hijacked",)))


FAKE_PLUGIN = textwrap.dedent("""
    from musdk.models.adapters import ModelAdapter, register_model_adapter

    register_model_adapter(ModelAdapter(
        name="fake", backends=("fake-onnx",), artifact_layouts={"fake-onnx": ("model.onnx",)},
        rows_command=lambda examples, out_dir, val, py: [py, "fake-rows", str(examples), str(out_dir)],
        train_command=lambda train, py: [py, "fake-train"],
        build_onnx_command=lambda ck, out, options, py: [py, "fake-build", str(ck), str(out)]))
""")


def _musdk(tmp_path: Path, *args: str, env_models: str | None) -> subprocess.CompletedProcess[str]:
    env = {"PATH": "", "PYTHONPATH": f"{tmp_path}:{ROOT}"}
    if env_models is not None:
        env["MUSDK_MODELS"] = env_models
    return subprocess.run([sys.executable, "-m", "musdk.cli", *args], cwd=tmp_path, env=env,
                          capture_output=True, text=True, check=False)


def test_a_plugin_adapter_appears_in_build_onnx_in_a_fresh_interpreter(tmp_path):
    (tmp_path / "fake_model_plugin.py").write_text(FAKE_PLUGIN, encoding="utf-8")
    result = _musdk(tmp_path, "build-onnx", "--family", "fake", "--checkpoint", "ck", "--out", "art",
                    "--dry-run", env_models="fake_model_plugin")
    assert result.returncode == 0, result.stderr
    assert "fake-build ck art" in result.stdout
    assert not (tmp_path / "art").exists()


def test_a_plugin_that_fails_to_import_stops_the_cli_loudly(tmp_path):
    result = _musdk(tmp_path, "apps", env_models="no_such_model_plugin")
    assert result.returncode != 0
    assert "no_such_model_plugin" in result.stderr
