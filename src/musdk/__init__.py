"""MuSDK: a small agent harness where code owns the control flow and a model answers closed questions.

The public API is importable from here (`from musdk import Agent, App, Tool`). Names load on first use,
so `import musdk` stays fast and pulls in no backend, model runtime or web library.
"""

from __future__ import annotations

from importlib import import_module
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from musdk.backends.registry import build_backend
    from musdk.contract.registry import AppSpec, get_app, register_app, resolve_app
    from musdk.contract.schema import App, AppError, Arg, LanguageHints, Option, Tool
    from musdk.eval.calibration import CalibratedBackend, Calibration, load_calibration_file
    from musdk.runtime.agent import Agent, Call, Result, Settings
    from musdk.runtime.chat import Session
    from musdk.runtime.reasoning import KnownCaseStore, ReasoningAgent

_EXPORTS = {
    "App": "musdk.contract.schema",
    "AppError": "musdk.contract.schema",
    "Arg": "musdk.contract.schema",
    "LanguageHints": "musdk.contract.schema",
    "Option": "musdk.contract.schema",
    "Tool": "musdk.contract.schema",
    "AppSpec": "musdk.contract.registry",
    "get_app": "musdk.contract.registry",
    "register_app": "musdk.contract.registry",
    "resolve_app": "musdk.contract.registry",
    "Agent": "musdk.runtime.agent",
    "Call": "musdk.runtime.agent",
    "Result": "musdk.runtime.agent",
    "Settings": "musdk.runtime.agent",
    "ReasoningAgent": "musdk.runtime.reasoning",
    "KnownCaseStore": "musdk.runtime.reasoning",
    "Session": "musdk.runtime.chat",
    "build_backend": "musdk.backends.registry",
    "CalibratedBackend": "musdk.eval.calibration",
    "Calibration": "musdk.eval.calibration",
    "load_calibration_file": "musdk.eval.calibration",
}

__all__ = [
    "Agent",
    "App",
    "AppError",
    "AppSpec",
    "Arg",
    "CalibratedBackend",
    "Calibration",
    "Call",
    "KnownCaseStore",
    "LanguageHints",
    "Option",
    "ReasoningAgent",
    "Result",
    "Session",
    "Settings",
    "Tool",
    "__version__",
    "build_backend",
    "get_app",
    "load_calibration_file",
    "register_app",
    "resolve_app",
]


def _installed_version() -> str:
    from importlib.metadata import PackageNotFoundError, version

    try:
        return version("musdk-ai")
    except PackageNotFoundError:
        return "0+unknown"


def __getattr__(name: str) -> object:
    if name == "__version__":
        value: object = _installed_version()
    elif name in _EXPORTS:
        value = getattr(import_module(_EXPORTS[name]), name)
    else:
        raise AttributeError(f"module 'musdk' has no attribute {name!r}")
    globals()[name] = value
    return value


def __dir__() -> list[str]:
    return sorted([*globals(), *__all__])
