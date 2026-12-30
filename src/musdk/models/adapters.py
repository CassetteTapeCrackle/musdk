"""Model adapters: the commands that turn decision examples into a trained model and an ONNX artifact.

An adapter names one model family and builds the argv lists for its rows export, its training run and
its ONNX build. Laya and Crivo are registered here. Another family registers its own adapter with
``register_model_adapter`` from a module listed in MUSDK_MODELS (comma separated) or from an
"musdk.models" entry point. A plugin that fails to load stops the load with a PluginLoadError that
names the plugin source and module.
"""

from __future__ import annotations

import importlib
import os
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from pathlib import Path

from musdk.contract.registry import PluginLoadError

_DEFAULT_BLOCK_SIZE = 32
_DEFAULT_ACCURACY_LEVEL = 4


@dataclass(frozen=True)
class ModelAdapter:
    """Command builders take the interpreter as their last argument and return an argv list."""

    name: str
    backends: tuple[str, ...]
    artifact_layouts: Mapping[str, tuple[str, ...]]
    rows_command: Callable[[Path, Path, float, str], list[str]]
    train_command: Callable[[Mapping[str, object], str], list[str]]
    build_onnx_command: Callable[[Path, Path, Mapping[str, object], str], list[str]]


_ADAPTERS: dict[str, ModelAdapter] = {}


def register_model_adapter(adapter: ModelAdapter) -> None:
    """Register an adapter. Registering the same adapter again is a no-op; another one under a taken
    name raises ValueError."""
    existing = _ADAPTERS.get(adapter.name)
    if existing is not None and existing != adapter:
        raise ValueError(f"a model adapter named {adapter.name!r} is already registered")
    _ADAPTERS[adapter.name] = adapter


def get_model_adapter(name: str) -> ModelAdapter:
    if name not in _ADAPTERS:
        raise ValueError(f"unknown model adapter {name!r}; choose from {', '.join(_ADAPTERS)}")
    return _ADAPTERS[name]


def model_adapter_names() -> tuple[str, ...]:
    return tuple(_ADAPTERS)


def _tool(name: str) -> list[str]:
    """The ``-m`` arguments that run a bundled tool module; its interpreter needs musdk installed."""
    return ["-m", f"musdk.tools.{name}"]


def _rows_command(script: str) -> Callable[[Path, Path, float, str], list[str]]:
    def build(examples: Path, out_dir: Path, val_fraction: float, python: str) -> list[str]:
        return [python, *_tool(script), "--input", str(examples), "--out-dir", str(out_dir),
                "--val-fraction", str(val_fraction)]

    return build


def _require_keys(family: str, train: Mapping[str, object], alternative: str = "") -> None:
    for key in ("data", "base", "out"):
        if train.get(key) is None:
            raise ValueError(f"{family} training needs train.{key}{alternative}")


def _forward(train: Mapping[str, object], flags: Mapping[str, str]) -> list[str]:
    """``--flag value`` pairs for the recipe keys that are present, in the order of flags."""
    command: list[str] = []
    for key, flag in flags.items():
        if train.get(key) is not None:
            command += [flag, str(train[key])]
    return command


_LAYA_TRAIN_FLAGS = {
    "eval_data": "--eval-data", "device": "--device", "epochs": "--epochs", "micro_batch": "--micro-batch",
    "grad_accum": "--grad-accum", "eval_batch": "--eval-batch", "encoder_lr": "--encoder-lr",
    "head_lr": "--head-lr", "loss": "--loss", "seed": "--seed", "max_len": "--max-len",
    "head_max_len": "--head-max-len",
}
_LAYA_STAGES_FLAGS = {
    "device": "--device", "epochs1": "--epochs1", "epochs2": "--epochs2", "lr1": "--lr1", "lr2": "--lr2",
    "micro_batch": "--micro-batch", "grad_accum": "--grad-accum", "eval_batch": "--eval-batch",
    "loss": "--loss", "seed": "--seed", "max_len": "--max-len", "head_max_len": "--head-max-len",
}
_LAYA_SINGLE_STAGE_ONLY = ("epochs", "encoder_lr", "head_lr", "eval_data")


def _explicit_train_command(train: Mapping[str, object]) -> list[str] | None:
    command = train.get("command")
    if command is None:
        return None
    if not isinstance(command, list) or not command or not all(isinstance(part, str) for part in command):
        raise ValueError("train.command must be a non-empty list of strings")
    return list(command)


def _laya_train_command(train: Mapping[str, object], python: str) -> list[str]:
    """An explicit train.command wins; otherwise finetune_laya, or finetune_laya_stages when stage2_data is set."""
    explicit = _explicit_train_command(train)
    if explicit is not None:
        return explicit
    _require_keys("laya", train, " (or set train.command to your own trainer)")
    if train.get("stage2_data") is None:
        return [python, *_tool("finetune_laya"), "--data", str(train["data"]), "--base", str(train["base"]),
                "--out", str(train["out"]), *_forward(train, _LAYA_TRAIN_FLAGS)]
    unsupported = [key for key in _LAYA_SINGLE_STAGE_ONLY if train.get(key) is not None]
    if unsupported:
        raise ValueError(f"laya two-stage training (train.stage2_data) does not take train.{', train.'.join(unsupported)}; "
                         "use epochs1, epochs2, lr1 and lr2")
    return [python, *_tool("finetune_laya_stages"), "--stage-data", str(train["data"]),
            "--stage2-data", str(train["stage2_data"]), "--base", str(train["base"]), "--out", str(train["out"]),
            *_forward(train, _LAYA_STAGES_FLAGS)]


_CRIVO_TRAIN_FLAGS = {
    "eval_data": "--eval-data", "device": "--device", "epochs": "--epochs", "batch_size": "--batch-size",
    "lr": "--lr", "seed": "--seed",
}


def _crivo_train_command(train: Mapping[str, object], python: str) -> list[str]:
    """An explicit train.command wins (its own interpreter); otherwise the bundled finetune_crivo."""
    explicit = _explicit_train_command(train)
    if explicit is not None:
        return explicit
    _require_keys("crivo", train, " (or set train.command to your own trainer)")
    return [python, *_tool("finetune_crivo"), "--data", str(train["data"]), "--base", str(train["base"]),
            "--out", str(train["out"]), *_forward(train, _CRIVO_TRAIN_FLAGS)]


def _laya_onnx_command(checkpoint: Path, out: Path, options: Mapping[str, object], python: str) -> list[str]:
    command = [python, *_tool("build_laya_onnx"), "--checkpoint", str(checkpoint), "--out", str(out)]
    if options.get("keep_work"):
        command.append("--keep-work")
    return command


def _crivo_onnx_command(checkpoint: Path, out: Path, options: Mapping[str, object], python: str) -> list[str]:
    return [python, *_tool("build_crivo_onnx"), "--checkpoint", str(checkpoint), "--out", str(out),
            "--block-size", str(options.get("block_size", _DEFAULT_BLOCK_SIZE)),
            "--accuracy-level", str(options.get("accuracy_level", _DEFAULT_ACCURACY_LEVEL))]


register_model_adapter(ModelAdapter(
    name="laya",
    backends=("laya", "laya-onnx"),
    artifact_layouts={
        "laya-onnx": ("model.onnx", "model.onnx.data", "rl_agent_config.json", "tokenizer/tokenizer.json",
                      "tokenizer/tokenizer_config.json"),
    },
    rows_command=_rows_command("export_laya_training"),
    train_command=_laya_train_command,
    build_onnx_command=_laya_onnx_command,
))
register_model_adapter(ModelAdapter(
    name="crivo",
    backends=("crivo", "crivo-onnx"),
    artifact_layouts={
        "crivo-onnx": ("model.onnx", "model.onnx.data", "config.json", "tokenizer.json", "tokenizer_config.json"),
    },
    rows_command=_rows_command("export_crivo_training"),
    train_command=_crivo_train_command,
    build_onnx_command=_crivo_onnx_command,
))


def _load_plugins() -> None:
    """Import the modules named in MUSDK_MODELS and load the "musdk.models" entry points;
    each registers its adapter with register_model_adapter. A loaded entry point that is callable is called.
    A plugin that fails raises a PluginLoadError naming where it came from."""
    for module in filter(None, (name.strip() for name in os.environ.get("MUSDK_MODELS", "").split(","))):
        try:
            importlib.import_module(module)
        except Exception as error:
            raise PluginLoadError(f"model plugin from MUSDK_MODELS failed to load: module {module!r}: "
                                  f"{type(error).__name__}: {error}") from error
    from importlib.metadata import entry_points

    for plugin in entry_points(group="musdk.models"):
        try:
            loaded = plugin.load()
            if callable(loaded):
                loaded()
        except Exception as error:
            raise PluginLoadError(
                f"model plugin from the 'musdk.models' entry point {plugin.name!r} failed to load: "
                f"module {plugin.value!r}: {type(error).__name__}: {error}"
            ) from error


_load_plugins()
