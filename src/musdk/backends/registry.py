"""Lazy backend registry and factory for evaluation, web demo and final test runs.

Supported specs (the optional path can also be passed as the ``path`` argument instead of
``name:path``):

  lexical                      LexicalBackend, no model path allowed
  bekko:/path/to/onnx-dir      BekkoOnnx, path is required
  crivo[:path-or-hf-id]        CrivoBackend, path is a snapshot directory or Hugging Face repo id
  crivo-onnx:artifact-dir      CrivoOnnxBackend, path holds model.onnx, config and tokenizer
  laya[:checkpoint]            LayaBackend, path is the model checkpoint or repo id (or pass agent=...)
  laya-onnx:artifact-dir       LayaOnnxBackend, path holds model.onnx, config and tokenizer
  gliner2[:path-or-hf-id]      GLiNER2Backend
  tiny-jev[:path-or-hf-id]     TinyJev
  decision-kai[:path-or-hf-id] DecisionKai
  qwen[:path-or-hf-id]         QwenBackend

Extra keyword arguments such as device= and dtype= are forwarded to the backend constructor.
Each backend module is imported only when that backend is built, so core tests need no model packages.

Plugins add backends without editing this file: call register_backend(name, factory) from a module
listed in MUSDK_BACKENDS (comma separated) or from an "musdk.backends" entry point.
The plugins load at import, before any parser reads backend_names(). The factory is called as
factory(path, **kwargs) with the model path (or None) and the extra keyword arguments.
"""

from __future__ import annotations

import importlib
import os
from collections.abc import Callable
from pathlib import Path

from musdk.contract.registry import PluginLoadError
from musdk.runtime.decision import Backend

BACKEND_NAMES = (
    "lexical",
    "bekko",
    "crivo",
    "crivo-onnx",
    "laya",
    "laya-onnx",
    "gliner2",
    "tiny-jev",
    "decision-kai",
    "qwen",
)


_PLUGINS: dict[str, Callable[..., Backend]] = {}


def register_backend(name: str, factory: Callable[..., Backend]) -> None:
    """Add a backend plugin. ``factory(path, **kwargs)`` builds it. Registering the same
    (name, factory) pair again is a no-op; a taken name with another factory raises ValueError."""
    if not name or ":" in name:
        raise ValueError(f"backend name {name!r} must be non-empty and contain no ':'")
    if name in _PLUGINS and _PLUGINS[name] is factory:
        return
    if name == "oracle" or name in BACKEND_NAMES or name in _PLUGINS:
        raise ValueError(f"backend {name!r} is already registered")
    _PLUGINS[name] = factory


def backend_names() -> tuple[str, ...]:
    """Built-in backend names followed by the registered plugins. Call it when building a parser."""
    return (*BACKEND_NAMES, *_PLUGINS)


def _split_spec(spec: str) -> tuple[str, str | None]:
    name, separator, spec_path = spec.partition(":")
    if not name:
        raise ValueError(f"backend spec {spec!r} is missing a backend name")
    if separator and not spec_path:
        raise ValueError(f"backend spec {spec!r} has an empty path after ':'")
    return name, spec_path if separator else None


def build_backend(spec: str, path: str | None = None, **kwargs: object) -> Backend:
    """Build a backend from a registry name or ``name:path`` spec.

    ``path`` fills the same slot as the suffix of ``name:path``; passing both is an error.
    Backend-specific keyword arguments (for example ``device=`` or ``dtype=``) pass through.
    """
    name, spec_path = _split_spec(spec)
    if spec_path is not None and path is not None:
        raise ValueError(f"backend {name!r} got a path both in spec {spec!r} and as an argument")
    model_path = spec_path if spec_path is not None else path

    if name in _PLUGINS:
        return _PLUGINS[name](model_path, **kwargs)
    if name == "lexical":
        from musdk.backends.lexical import LexicalBackend

        if model_path is not None:
            raise ValueError("lexical backend takes no model path")
        return LexicalBackend(**kwargs)
    if name == "bekko":
        if model_path is None:
            raise ValueError("bekko backend requires a path to an ONNX model directory")
        from musdk.backends.bekko_onnx import BekkoOnnx

        return BekkoOnnx(Path(model_path), **kwargs)
    if name == "crivo":
        from musdk.backends.crivo import CrivoBackend

        if model_path is None:
            return CrivoBackend(**kwargs)
        return CrivoBackend(model_path_or_id=model_path, **kwargs)
    if name == "crivo-onnx":
        if model_path is None:
            raise ValueError("crivo-onnx backend requires a path to an ONNX artifact directory")
        from musdk.backends.crivo_onnx import CrivoOnnxBackend

        return CrivoOnnxBackend(model_path, **kwargs)
    if name == "laya":
        from musdk.backends.laya import LayaBackend

        if model_path is None:
            return LayaBackend(**kwargs)
        return LayaBackend(model_id=model_path, **kwargs)
    if name == "laya-onnx":
        if model_path is None:
            raise ValueError("laya-onnx backend requires a path to an ONNX artifact directory")
        from musdk.backends.laya_onnx import LayaOnnxBackend

        return LayaOnnxBackend(model_path, **kwargs)
    if name == "gliner2":
        from musdk.backends.gliner2 import GLiNER2Backend

        if model_path is None:
            return GLiNER2Backend(**kwargs)
        return GLiNER2Backend(model_id=model_path, **kwargs)
    if name == "tiny-jev":
        from musdk.backends.tiny_jev import TinyJev

        if model_path is None:
            return TinyJev(**kwargs)
        return TinyJev(model_id=model_path, **kwargs)
    if name == "decision-kai":
        from musdk.backends.decision_kai import DecisionKai

        if model_path is None:
            return DecisionKai(**kwargs)
        return DecisionKai(model_id=model_path, **kwargs)
    if name == "qwen":
        from musdk.backends.qwen import QwenBackend

        if model_path is None:
            return QwenBackend(**kwargs)
        return QwenBackend(model_id=model_path, **kwargs)
    raise ValueError(f"unknown backend {name!r}; choose from {', '.join(backend_names())}")


def _load_plugins() -> None:
    """Import the modules named in MUSDK_BACKENDS and load the "musdk.backends" entry
    points; each registers its backend with register_backend. A loaded entry point that is callable is called.
    A failure raises PluginLoadError naming the source and plugin."""
    modules = (name.strip() for name in os.environ.get("MUSDK_BACKENDS", "").split(","))
    for module in dict.fromkeys(filter(None, modules)):
        try:
            importlib.import_module(module)
        except Exception as exc:
            raise _plugin_error("MUSDK_BACKENDS", module, exc) from exc
    from importlib.metadata import entry_points

    for plugin in entry_points(group="musdk.backends"):
        dist = getattr(plugin, "dist", None)
        source = f"the musdk.backends entry point {plugin.value!r}, distribution {getattr(dist, 'name', 'unknown')!r}"
        try:
            loaded = plugin.load()
            if callable(loaded):
                loaded()
        except Exception as exc:
            raise _plugin_error(source, plugin.name, exc) from exc


def _plugin_error(source: str, name: str, exc: Exception) -> PluginLoadError:
    return PluginLoadError(f"backend plugin {name!r} from {source} failed to load: {type(exc).__name__}: {exc}")


_load_plugins()
