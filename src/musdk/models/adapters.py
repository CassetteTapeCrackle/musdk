"""Model adapters: the commands that turn decision examples into a trained model and an ONNX artifact.

An adapter names one model family and builds the argv lists for its rows export, its training run and
its ONNX build. Laya and Crivo are registered here. Another family registers its own adapter with
``register_model_adapter`` from a module listed in MUSDK_MODELS (comma separated) or from an
"musdk.models" entry point. A plugin that fails to import stops the load with its own error.
"""

from __future__ import annotations

import importlib
import os
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from pathlib import Path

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


def _laya_train_command(train: Mapping[str, object], python: str) -> list[str]:
    for key in ("data", "base", "out"):
        if train.get(key) is None:
            raise ValueError(f"laya training needs train.{key}")
    command = [python, *_tool("finetune_laya"), "--data", str(train["data"]), "--base", str(train["base"]),
               "--out", str(train["out"])]
    if train.get("device") is not None:
        command += ["--device", str(train["device"])]
    return command


def _crivo_train_command(train: Mapping[str, object], python: str) -> list[str]:
    del python  # the recipe's own command names its interpreter
    command = train.get("command")
    if not isinstance(command, list) or not command or not all(isinstance(part, str) for part in command):
        raise ValueError("crivo has no bundled trainer: set train.command to a non-empty list of strings")
    return list(command)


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
        "laya-onnx": ("model.onnx", "model.onnx.data", "rl_agent_config.json", "tokenizer/tokenizer.json"),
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
    each registers its adapter with register_model_adapter. A loaded entry point that is callable is called."""
    for module in filter(None, (name.strip() for name in os.environ.get("MUSDK_MODELS", "").split(","))):
        importlib.import_module(module)
    from importlib.metadata import entry_points

    for plugin in entry_points(group="musdk.models"):
        loaded = plugin.load()
        if callable(loaded):
            loaded()


_load_plugins()
