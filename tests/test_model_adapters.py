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
        "model.onnx", "model.onnx.data", "rl_agent_config.json", "tokenizer/tokenizer.json",
        "tokenizer/tokenizer_config.json")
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


def test_laya_layout_matches_the_shipped_manifest_entry():
    from musdk.models import manifest

    entry = manifest.load_manifest()["laya-v2-pruned2-onnx-int8"]
    assert set(artifacts.ARTIFACT_LAYOUTS["laya-onnx"]) == set(entry.files)


def test_laya_train_forwards_the_optional_recipe_keys():
    laya = adapters.get_model_adapter("laya")
    train = {"data": "rows", "base": "base", "out": "ck", "epochs": 5, "micro_batch": 4, "grad_accum": 2,
             "eval_batch": 8, "encoder_lr": 1e-5, "head_lr": 2e-4, "loss": "soft-ce", "eval_data": "val",
             "seed": 7, "max_len": 256, "head_max_len": 64, "device": "cpu"}
    command = laya.train_command(train, "py")
    assert command[:8] == ["py", "-m", "musdk.tools.finetune_laya", "--data", "rows", "--base", "base", "--out"]
    flags = dict(zip(command[9::2], command[10::2], strict=True))
    assert flags == {"--eval-data": "val", "--device": "cpu", "--epochs": "5", "--micro-batch": "4",
                     "--grad-accum": "2", "--eval-batch": "8", "--encoder-lr": "1e-05", "--head-lr": "0.0002",
                     "--loss": "soft-ce", "--seed": "7", "--max-len": "256", "--head-max-len": "64"}


def test_laya_train_with_stage2_data_runs_the_two_stage_tool():
    laya = adapters.get_model_adapter("laya")
    train = {"data": "s1", "stage2_data": "s2", "base": "base", "out": "ck", "epochs1": 2, "lr2": 1e-5,
             "micro_batch": 4, "seed": 3}
    assert laya.train_command(train, "py") == [
        "py", "-m", "musdk.tools.finetune_laya_stages", "--stage-data", "s1", "--stage2-data", "s2",
        "--base", "base", "--out", "ck", "--epochs1", "2", "--lr2", "1e-05", "--micro-batch", "4", "--seed", "3"]
    with pytest.raises(ValueError, match=r"train\.epochs"):
        laya.train_command({**train, "epochs": 3}, "py")


def test_laya_train_names_the_missing_key():
    with pytest.raises(ValueError, match=r"train\.base"):
        adapters.get_model_adapter("laya").train_command({"data": "rows", "out": "ck"}, "py")


def test_laya_train_allows_explicit_command_override_and_rejects_bad_command():
    laya = adapters.get_model_adapter("laya")
    assert laya.train_command({"command": ["train", "--x"]}, "py") == ["train", "--x"]
    assert laya.train_command({"data": "rows", "base": "base", "out": "ck", "command": ["mine"]},
                              "py") == ["mine"]
    with pytest.raises(ValueError, match=r"train\.command"):
        laya.train_command({"command": "train"}, "py")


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


def test_crivo_train_without_a_command_uses_the_bundled_trainer():
    crivo = adapters.get_model_adapter("crivo")
    train = {"data": "rows", "base": "base", "out": "ck"}
    assert crivo.train_command(train, "py") == [
        "py", "-m", "musdk.tools.finetune_crivo", "--data", "rows", "--base", "base", "--out", "ck"]
    full = {**train, "eval_data": "val", "device": "cpu", "epochs": 4, "batch_size": 16, "lr": 3e-5, "seed": 1}
    assert crivo.train_command(full, "py")[9:] == [
        "--eval-data", "val", "--device", "cpu", "--epochs", "4", "--batch-size", "16", "--lr", "3e-05",
        "--seed", "1"]
    assert crivo.train_command({**train, "command": ["mine"]}, "py") == ["mine"]


def test_crivo_train_names_the_missing_key_and_rejects_a_bad_command():
    crivo = adapters.get_model_adapter("crivo")
    with pytest.raises(ValueError, match=r"train\.data"):
        crivo.train_command({}, "py")
    with pytest.raises(ValueError, match=r"train\.command"):
        crivo.train_command({"command": "train"}, "py")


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


def test_a_plugin_that_fails_to_import_is_named_in_a_plugin_load_error(tmp_path, monkeypatch):
    from musdk.contract.registry import PluginLoadError

    assert adapters.PluginLoadError is PluginLoadError
    assert issubclass(PluginLoadError, RuntimeError)
    result = _musdk(tmp_path, "apps", env_models="no_such_model_plugin")
    assert result.returncode != 0
    assert "MUSDK_MODELS" in result.stderr and "'no_such_model_plugin'" in result.stderr
    monkeypatch.setenv("MUSDK_MODELS", "no_such_model_plugin")
    with pytest.raises(PluginLoadError, match="MUSDK_MODELS.*'no_such_model_plugin'"):
        adapters._load_plugins()


def test_a_failing_entry_point_plugin_names_the_entry_point(monkeypatch):
    import importlib.metadata

    from musdk.contract.registry import PluginLoadError

    class Broken:
        name = "broken-plugin"
        value = "broken_pkg.models:register"

        def load(self):
            raise ImportError("boom")

    monkeypatch.setattr(importlib.metadata, "entry_points", lambda group: [Broken()])
    with pytest.raises(PluginLoadError, match=r"'broken-plugin'.*'broken_pkg\.models:register'.*boom"):
        adapters._load_plugins()
