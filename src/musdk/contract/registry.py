"""App specs: the per-app wiring the chat, evaluation, teacher and training-data plumbing needs.

Each app supplies its own hooks; shared code calls the AppSpec methods and never names an app.
Adding an app is one register_app call with no edit to shared code. A third-party app module
is loaded at import, before any caller reads APP_NAMES: list it in MUSDK_APPS
(comma-separated module paths) or expose it as an entry point in the "musdk.apps" group.
"""

from __future__ import annotations

import importlib
import json
import os
import warnings
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from datetime import date

from musdk.apps import table, todo
from musdk.apps.todo import query as todo_query
from musdk.contract.schema import App, Tool


class PluginLoadError(RuntimeError):
    """A plugin could not be loaded. The message names the source (an environment variable or an
    entry point and its distribution), the module and the underlying error."""


def _app_snapshot(snapshot: Mapping[str, object]) -> Mapping[str, object]:
    app_state = snapshot.get("app_state")
    return app_state if isinstance(app_state, Mapping) else snapshot


def _no_state_from_snapshot(snapshot: Mapping[str, object]) -> object:
    raise ValueError("this app has no state_from_snapshot")


@dataclass(frozen=True)
class AppSpec:
    """An app and its hooks. Every hook is optional; the methods below fall back to generic code.

    label_hook(kind, value, app_snapshot) -> str: the option label of an item in a snapshot.
    query_hook(request, state, today) -> str | None: a read-only answer, or None to run the agent.
    view_hook(state) -> (headers, rows): the state as a table for a UI.
    teacher_hook(state) -> (heading, text): the state for a teacher prompt.
    """

    name: str
    app: App
    starting_state: object
    tools_by_name: Mapping[str, Tool]
    state_from_snapshot: Callable[[Mapping[str, object]], object]
    label_hook: Callable[[str, object, Mapping[str, object]], str] | None = None
    query_hook: Callable[[str, object, date], str | None] | None = None
    view_hook: Callable[[object], tuple[list[str], list[list[str]]]] | None = None
    teacher_hook: Callable[[object], tuple[str, str]] | None = None

    def item_values(self, kind: str, state: object) -> list[object]:
        """The valid values for an item argument kind, from the app's item options."""
        return [value for _, value in self.app.item_options[kind](state)]

    def option_label(self, kind: str, value: object, model_state_snapshot: Mapping[str, object]) -> str:
        """Rebuild the option label for value from the model's snapshot, for oracle answers.

        model_state_snapshot is the app snapshot or a model state holding it under "app_state".
        Without label_hook the snapshot is rebuilt into state and read through item_options.
        Raises ValueError for an unknown kind or a value the snapshot does not hold.
        """
        snapshot = _app_snapshot(model_state_snapshot)
        if self.label_hook is not None:
            return self.label_hook(kind, value, snapshot)
        if kind not in self.app.item_options:
            raise ValueError(f"{self.name} app has no item kind {kind!r}")
        state = self.state_from_snapshot(snapshot)
        label = next((label for label, item in self.app.item_options[kind](state) if item == value), None)
        if label is None:
            raise ValueError(f"oracle: no {kind} {value!r} in app_state")
        return label

    def answer_query(self, request: str, state: object, today: date) -> str | None:
        """A deterministic answer to a read-only question about state, or None for the agent."""
        return None if self.query_hook is None else self.query_hook(request, state, today)

    def view_state(self, state: object) -> tuple[list[str], list[list[str]]]:
        """The state as a table: headers, then rows of strings. Fallback: one row per item option."""
        if self.view_hook is not None:
            return self.view_hook(state)
        rows = [[kind, label] for kind, options in self.app.item_options.items() for label, _ in options(state)]
        return ["Kind", "Item"], rows

    def teacher_state(self, state: object = None) -> tuple[str, str]:
        """The state (the starting state when None) for a teacher prompt: heading, formatted text.
        Fallback: the snapshot as indented JSON."""
        state = self.starting_state if state is None else state
        if self.teacher_hook is not None:
            return self.teacher_hook(state)
        snapshot = None if state is None else self.app.snapshot(state)
        return "STARTING_STATE:", json.dumps(snapshot, indent=2, sort_keys=True)


APPS_BY_NAME: dict[str, AppSpec] = {}
APP_NAMES: tuple[str, ...] = ()  # kept for callers that bound it; app_names() is always live


def register_app(spec: AppSpec) -> None:
    """Add an app to the registry. Registering the same spec again is a no-op; another spec
    under a taken name raises ValueError."""
    global APP_NAMES
    existing = APPS_BY_NAME.get(spec.name)
    if existing is not None and existing != spec:
        raise ValueError(f"an app named {spec.name!r} is already registered")
    APPS_BY_NAME[spec.name] = spec
    APP_NAMES = tuple(APPS_BY_NAME)


register_app(AppSpec(
    "todo", todo.APP, todo.STARTING_STATE, todo.TOOLS_BY_NAME, todo.state_from_snapshot,
    label_hook=todo.option_label, query_hook=todo_query.answer_query,
    view_hook=todo.view_state, teacher_hook=todo.teacher_state,
))
register_app(AppSpec(
    "table", table.APP, table.STARTING_STATE, table.TOOLS_BY_NAME, table.state_from_snapshot,
    label_hook=table.option_label, view_hook=table.view_state, teacher_hook=table.teacher_state,
))


def app_names() -> tuple[str, ...]:
    """The names of the registered apps now, plugins included. Call it when building a parser."""
    return tuple(APPS_BY_NAME)


def get_app(name: str) -> AppSpec:
    try:
        return APPS_BY_NAME[name]
    except KeyError:
        raise ValueError(f"unknown app {name!r}; choose from {', '.join(app_names())}") from None


def resolve_app(app: AppSpec | App | str | None = None) -> AppSpec:
    """The spec for a spec, a registry name or None (the todo app). A bare App gets its registered
    spec (matched by identity, the spec named like the app first, then by name), or a spec with
    only generic hooks."""
    if isinstance(app, AppSpec):
        return app
    if isinstance(app, App):
        sharing = [spec for spec in APPS_BY_NAME.values() if spec.app is app]
        registered = next((spec for spec in sharing if spec.name == app.name),
                          sharing[0] if sharing else APPS_BY_NAME.get(app.name))
        if registered is not None:
            return registered
        return AppSpec(app.name, app, None, {tool.name: tool for tool in app.tools}, _no_state_from_snapshot)
    return get_app("todo" if app is None else app)


def _plugin_error(source: str, name: str, exc: Exception) -> PluginLoadError:
    return PluginLoadError(f"app plugin {name!r} from {source} failed to load: {type(exc).__name__}: {exc}")


def _register_loaded(loaded: object) -> str | None:
    """Register an AppSpec, or call a callable and register the AppSpec it returns.
    Returns what was seen when it was neither, for the "registered no app" warning."""
    if isinstance(loaded, AppSpec):
        register_app(loaded)
    elif callable(loaded):
        result = loaded()
        if isinstance(result, AppSpec):
            register_app(result)
        elif result is not None:
            return f"its callable returned {type(result).__name__}, not an AppSpec"
    return None


def _warn_if_nothing_registered(before: dict[str, AppSpec], source: str, name: str, why: str | None) -> None:
    if APPS_BY_NAME != before:
        return
    detail = f" ({why})" if why else ""
    warnings.warn(f"app plugin {name!r} from {source} registered no new app{detail}; "
                  "it must call register_app, or be or return an AppSpec", UserWarning, stacklevel=3)


def _load_plugins() -> None:
    """Import the app modules named in MUSDK_APPS and load the "musdk.apps" entry points.
    A module registers its app with register_app. An entry point may be a module, an AppSpec, or a
    callable that registers an app or returns an AppSpec. A failure raises PluginLoadError naming the
    source and plugin; a plugin that registers nothing new warns."""
    modules = (name.strip() for name in os.environ.get("MUSDK_APPS", "").split(","))
    for module in dict.fromkeys(filter(None, modules)):
        before = dict(APPS_BY_NAME)
        try:
            importlib.import_module(module)
        except Exception as exc:
            raise _plugin_error("MUSDK_APPS", module, exc) from exc
        _warn_if_nothing_registered(before, "MUSDK_APPS", module, None)
    try:
        from importlib.metadata import entry_points

        plugins = entry_points(group="musdk.apps")
    except (ImportError, TypeError):
        return
    for plugin in plugins:
        dist = getattr(plugin, "dist", None)
        source = f"the musdk.apps entry point {plugin.value!r}, distribution {getattr(dist, 'name', 'unknown')!r}"
        before = dict(APPS_BY_NAME)
        try:
            why = _register_loaded(plugin.load())
        except Exception as exc:
            raise _plugin_error(source, plugin.name, exc) from exc
        _warn_if_nothing_registered(before, source, plugin.name, why)


_load_plugins()
