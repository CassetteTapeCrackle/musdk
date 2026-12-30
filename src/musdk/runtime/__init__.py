"""The runtime: the agent loop, the reasoning layer, chat sessions and the web page.

Names load on first use, so importing this package stays light.
"""

from __future__ import annotations

from importlib import import_module
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from musdk.runtime.agent import Agent, Call, Result, Settings
    from musdk.runtime.chat import Session
    from musdk.runtime.reasoning import KnownCaseStore, ReasoningAgent, split_request

_EXPORTS = {
    "Agent": "musdk.runtime.agent",
    "Call": "musdk.runtime.agent",
    "Result": "musdk.runtime.agent",
    "Settings": "musdk.runtime.agent",
    "ReasoningAgent": "musdk.runtime.reasoning",
    "KnownCaseStore": "musdk.runtime.reasoning",
    "split_request": "musdk.runtime.reasoning",
    "Session": "musdk.runtime.chat",
}

__all__ = [
    "Agent",
    "Call",
    "KnownCaseStore",
    "ReasoningAgent",
    "Result",
    "Session",
    "Settings",
    "split_request",
]


def __getattr__(name: str) -> object:
    if name not in _EXPORTS:
        raise AttributeError(f"module 'musdk.runtime' has no attribute {name!r}")
    value = getattr(import_module(_EXPORTS[name]), name)
    globals()[name] = value
    return value


def __dir__() -> list[str]:
    return sorted([*globals(), *__all__])
