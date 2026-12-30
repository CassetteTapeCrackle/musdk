"""The app contract: schema types, and the registry names, loaded on first use.

The registry imports the built-in apps, which import the schema, so it is not imported here.
"""

from __future__ import annotations

from importlib import import_module

from musdk.contract.schema import App, AppError, Arg, LanguageHints, Option, Tool

_REGISTRY_NAMES = (
    "AppSpec", "PluginLoadError", "app_names", "get_app", "register_app", "resolve_app",
)
__all__ = [
    "App",
    "AppError",
    "AppSpec",
    "Arg",
    "LanguageHints",
    "Option",
    "PluginLoadError",
    "Tool",
    "app_names",
    "get_app",
    "register_app",
    "resolve_app",
]


def __getattr__(name: str) -> object:
    if name in _REGISTRY_NAMES:
        return getattr(import_module("musdk.contract.registry"), name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
