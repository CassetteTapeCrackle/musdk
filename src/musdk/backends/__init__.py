"""Evaluation backends. The registry names load on first use, so importing a backend module
does not run the backend plugins."""

from __future__ import annotations

from importlib import import_module

_REGISTRY_NAMES = ("PluginLoadError", "backend_names", "build_backend", "register_backend")
__all__ = ["PluginLoadError", "backend_names", "build_backend", "register_backend"]


def __getattr__(name: str) -> object:
    if name in _REGISTRY_NAMES:
        return getattr(import_module("musdk.backends.registry"), name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
