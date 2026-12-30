"""Chat demo of a registered app, on this machine only: python -m musdk.runtime.web [--lexical]

An optional positional APP (or --app) picks the app (default todo). Optional --host (default 127.0.0.1) and --port
choose where the demo listens. --model takes a manifest model name or alias (laya, laya-v2) or a path; --backend NAME
chooses any backend from backends.registry. Without them the demo uses the first installed manifest model that fits the
app (when onnxruntime is installed), then bekko-v0-17m from the musdk model cache when its manifest exists, otherwise the
lexical fallback. A manifest model brings its fitted calibration unless --no-calibration is given. The reasoning layer is
on by default (--no-reasoning turns it off). Optional --calibration FILE, --known-cases PATH, --search,
--search-depth, --search-width and --fuzzy-known-cases tune calibration and reasoning; bundled names such as laya-v2 and
todo work in place of paths. Optional --session-file PATH keeps chat state across restarts.
"""

from __future__ import annotations

import argparse
import importlib.util
import os
import sys
from dataclasses import dataclass
from datetime import date
from pathlib import Path

os.environ.setdefault("GRADIO_ANALYTICS_ENABLED", "False")  # read when gradio is imported

from musdk.backends.registry import build_backend
from musdk.contract import registry
from musdk.contract.registry import AppSpec, get_app
from musdk.eval.calibration import CalibratedBackend, Calibration, load_calibration_file
from musdk.eval.folds import ensure_not_heldout
from musdk.models import manifest
from musdk.resources import RESOURCE_DIRS, models_cache_dir, resolve_calibration, resolve_known_cases
from musdk.runtime import chat
from musdk.runtime.agent import Agent, Settings
from musdk.runtime.decision import Backend
from musdk.runtime.reasoning import KnownCaseStore, ReasoningAgent
from musdk.runtime.session_store import SessionStoreError, load_session, save_session

MODEL_DIR = models_cache_dir() / "bekko-v0-17m"


@dataclass(frozen=True)
class WebOptions:
    backend_name: str
    model_path: str | None = None
    calibration: Path | None = None
    reasoning: bool = False
    known_cases: Path | None = None
    search: bool = False
    fuzzy_known_cases: bool = False
    app: str = "todo"
    search_depth: int = 1
    search_width: int = 3
    session_file: Path | None = None
    host: str = "127.0.0.1"
    port: int | None = None
    warnings: tuple[str, ...] = ()
    model_alias: str | None = None


def _onnxruntime_available() -> bool:
    return importlib.util.find_spec("onnxruntime") is not None


def choose_web_options(argv: list[str], model_dir: Path = MODEL_DIR, *,
                       models_dir: Path | None = None) -> WebOptions:
    """Parse all web CLI args; pure so tests need no gradio.

    models_dir is the cache scanned for an installed manifest model when no model flag is given. It
    defaults to the user cache only when model_dir is the default, so a custom model_dir stays isolated.
    """
    parser = argparse.ArgumentParser(prog="musdk serve", description="Chat demo for an app.")
    parser.add_argument("app_pos", nargs="?", choices=registry.APP_NAMES, metavar="APP",
                        help="app to demo (default: todo)")
    parser.add_argument("--app", choices=registry.APP_NAMES, default=None,
                        help="app to demo (default: todo)")
    parser.add_argument("--lexical", action="store_true", help="shortcut for --backend lexical")
    parser.add_argument("--backend", help="backend registry name")
    parser.add_argument("--model", help="manifest model name or alias (laya, laya-v2), or a path or id for --backend")
    parser.add_argument("--calibration", type=Path,
                        help="calibration report or temperatures JSON, or a bundled name such as laya-v2")
    parser.add_argument("--no-calibration", action="store_true",
                        help="skip the calibration a manifest model brings")
    parser.add_argument("--reasoning", action=argparse.BooleanOptionalAction, default=True,
                        help="run the reasoning layer (default: on)")
    parser.add_argument("--known-cases", type=Path,
                        help="known case JSON path or bundled name such as todo, for the reasoning layer")
    parser.add_argument("--search", action="store_true",
                        help="enable plan search in the reasoning layer (implies --reasoning)")
    parser.add_argument("--search-depth", type=int, default=1,
                        help="maximum plan steps for --search (default: 1)")
    parser.add_argument("--search-width", type=int, default=3,
                        help="tool candidate and beam width for --search (default: 3)")
    parser.add_argument("--fuzzy-known-cases", action="store_true",
                        help="use fuzzy matching for --known-cases instead of exact matching")
    parser.add_argument("--session-file", type=Path,
                        help="JSON session file to keep chat state across restarts")
    parser.add_argument("--host", default="127.0.0.1",
                        help="interface to listen on (default: 127.0.0.1, this machine only)")
    parser.add_argument("--port", type=int, help="port to listen on (default: the first free port from 7860)")
    args = parser.parse_args(argv)
    if args.app_pos and args.app and args.app_pos != args.app:
        parser.error(f"app {args.app_pos!r} conflicts with --app {args.app}")
    app = args.app_pos or args.app or "todo"
    if args.port is not None and not 0 < args.port < 65536:
        parser.error(f"--port must be between 1 and 65535, got {args.port}")
    calibration = (
        ensure_not_heldout(resolve_calibration(ensure_not_heldout(args.calibration)))
        if args.calibration is not None else None
    )
    known_cases = (
        ensure_not_heldout(resolve_known_cases(ensure_not_heldout(args.known_cases)))
        if args.known_cases is not None else None
    )
    session_file = ensure_not_heldout(args.session_file) if args.session_file is not None else None
    if known_cases is not None:
        if not (args.reasoning or args.search):
            parser.error("--known-cases only works with --reasoning or --search")
        if not known_cases.is_file():
            parser.error(f"--known-cases file not found: {known_cases}")
    if args.lexical and args.backend:
        parser.error("--lexical cannot be combined with --backend")
    if args.no_calibration:
        calibration = None
    warnings: tuple[str, ...] = ()
    alias = None
    bekko_default = (model_dir / "manifest.json").exists()
    if args.lexical:
        name, model_path = "lexical", None
    elif args.model:
        try:
            resolved = manifest.resolve_model_spec(
                args.model, args.backend, app, calibration=calibration, no_calibration=args.no_calibration)
        except manifest.ModelFetchError as error:
            parser.error(str(error))
        except ValueError as error:
            if args.backend is not None:
                parser.error(str(error))
            if not bekko_default:
                parser.error("--model needs --backend when the default bekko model is absent")
            name, model_path = "bekko", args.model
        else:
            assert resolved is not None
            name, model_path, calibration, warnings = (
                resolved.backend, resolved.model_path, resolved.calibration, resolved.warnings)
            alias = manifest.short_alias(resolved.entry) if resolved.entry else None
    elif args.backend:
        name, model_path = args.backend, None
    else:
        cache = models_dir if models_dir is not None else (models_cache_dir() if model_dir == MODEL_DIR else None)
        entry = (manifest.default_installed_model(app, cache_dir=cache)
                 if cache is not None and _onnxruntime_available() else None)
        if entry is not None:
            name, model_path, alias = entry.backend, str(manifest.model_dir(entry.name, cache)), manifest.short_alias(entry)
            if calibration is None and entry.calibration and not args.no_calibration:
                calibration = RESOURCE_DIRS["configs"] / entry.calibration
        elif bekko_default:
            name, model_path = "bekko", str(model_dir)
        else:
            name, model_path = "lexical", None
    return WebOptions(name, model_path, calibration, args.reasoning, known_cases,
                      args.search, args.fuzzy_known_cases, app,
                      args.search_depth, args.search_width, session_file,
                      args.host, args.port, warnings, alias)


def _fetch_alias(app: str) -> str:
    entries = list(manifest.load_manifest().values())
    entry = next((e for e in entries if e.app == app), None) or next((e for e in entries if e.app is None), None)
    return manifest.short_alias(entry) if entry else "<model>"


def format_startup_summary(options: WebOptions) -> str:
    """The lines `musdk serve` prints before it launches: the active app, model, calibration and reasoning."""
    model = f"{options.model_alias} ({options.backend_name})" if options.model_alias else options.backend_name
    if options.search:
        reasoning = f"on, plan search (depth {options.search_depth}, width {options.search_width})"
    else:
        reasoning = "on" if options.reasoning else "off"
    lines = [
        f"app: {options.app}",
        f"model: {model}",
        f"calibration: {options.calibration.name if options.calibration else 'none'}",
        f"reasoning: {reasoning}",
    ]
    if options.known_cases:
        lines.append(f"known cases: {options.known_cases.name}")
    if options.backend_name == "lexical":
        lines.append(f"tip: the lexical fallback is a keyword baseline; run `musdk models fetch {_fetch_alias(options.app)}` "
                     "for a trained model")
    return "\n".join(lines)


def choose_backend_request(argv: list[str], model_dir: Path = MODEL_DIR) -> tuple[str, str | None]:
    """Parse web CLI args into (registry name, model path); pure so tests need no gradio."""
    options = choose_web_options(argv, model_dir)
    return options.backend_name, options.model_path


def load_backend(name: str | None = None, model_path: str | None = None) -> Backend:
    if name is None:
        if not (MODEL_DIR / "manifest.json").exists():
            return build_backend("lexical")
        name, model_path = "bekko", str(MODEL_DIR)
    return build_backend(name, model_path)


def prepare_agent(options: WebOptions) -> Agent | ReasoningAgent:
    backend = load_backend(options.backend_name, options.model_path)
    settings = None
    if options.calibration is not None:
        temperatures, thresholds = load_calibration_file(options.calibration)
        backend = CalibratedBackend(backend, Calibration(temperatures))
        if thresholds is not None:
            settings = Settings(act_at={**Settings().act_at, **thresholds})
    spec = get_app(options.app)
    agent = Agent(spec.app, backend, settings)
    agent.app_spec = spec
    if not options.reasoning and not options.search:
        return agent
    store = (KnownCaseStore(options.known_cases, fuzzy=options.fuzzy_known_cases)
             if options.known_cases else None)
    search_options = {}
    if options.search_depth != 1 or options.search_width != 3:
        search_options = {"search_depth": options.search_depth, "search_width": options.search_width}
    reasoning = ReasoningAgent(agent, app=spec.app, known_cases=store, split=True,
                               search=options.search, **search_options)
    reasoning.app_spec = spec
    return reasoning


def _registered_specs() -> list[AppSpec]:
    return [get_app(name) for name in registry.APP_NAMES]


def state_rows(state: object, app_spec: AppSpec | None = None) -> list[list[str]]:
    """The rows the demo shows for state; without app_spec, the one registered app whose state type matches."""
    if app_spec is not None:
        return app_spec.view_state(state)[1]
    matches = [spec for spec in _registered_specs() if type(spec.starting_state) is type(state)]
    if not matches:
        raise ValueError(f"no registered app has state type {type(state).__name__}")
    if len(matches) > 1:
        names = ", ".join(spec.name for spec in matches)
        raise ValueError(f"apps {names} share state type {type(state).__name__}; pass app_spec to choose")
    return matches[0].view_state(state)[1]


task_rows = state_rows  # compatibility alias for the old name


def _spec_for(agent: Agent | ReasoningAgent, app_spec: AppSpec | None = None) -> AppSpec:
    """The spec the page shows: the one passed, else the one prepare_agent recorded on the agent,
    else the single registered spec whose App is the agent's."""
    if app_spec is not None:
        return app_spec
    recorded = getattr(agent, "app_spec", None)
    if recorded is not None:
        return recorded
    base_agent = getattr(agent, "agent", agent)
    app = getattr(base_agent, "app", None) or getattr(agent, "app", None)
    matches = [spec for spec in _registered_specs() if spec.app is app]
    if len(matches) > 1:
        names = ", ".join(spec.name for spec in matches)
        raise ValueError(f"apps {names} share one App; pass app_spec to choose")
    if not matches:
        raise ValueError(f"web demo has no starting state for app {getattr(app, 'name', app)!r}")
    return matches[0]


def load_startup_session(app_spec: AppSpec, session_file: Path | None) -> chat.Session:
    if session_file is None or not session_file.exists():
        return chat.Session(app_spec.starting_state)
    return load_session(session_file, app_spec)


def persist_chat_session(session_file: Path | None, session: chat.Session, app_name: str,
                         app_spec: AppSpec | None = None) -> None:
    if session_file is not None:
        save_session(session_file, session, app_name, app_spec=app_spec)


def launch_kwargs(options: WebOptions) -> dict[str, object]:
    """The keyword arguments for Blocks.launch that carry --host and --port."""
    kwargs: dict[str, object] = {"server_name": options.host}
    if options.port is not None:
        kwargs["server_port"] = options.port
    return kwargs


def build(agent: Agent | ReasoningAgent, session_file: Path | None = None,
          app_spec: AppSpec | None = None) -> gr.Blocks:
    import gradio as gr

    app_spec = _spec_for(agent, app_spec)
    base_agent = getattr(agent, "agent", agent)
    initial = load_startup_session(app_spec, session_file)

    def show(reply: tuple[chat.Session, str], history: list):
        session, answer = reply
        history = [*history, {"role": "assistant", "content": answer}]
        buttons = [gr.update(visible=session.can_confirm), gr.update(visible=session.pending is not None)]
        return session, history, state_rows(session.state, app_spec), *buttons

    def on_send(message: str, session: chat.Session, history: list):
        if not message.strip():
            return "", session, history, state_rows(session.state, app_spec), gr.update(), gr.update()
        history = [*history, {"role": "user", "content": message}]
        reply = chat.send(agent, session, message, date.today())
        persist_chat_session(session_file, reply[0], app_spec.name, app_spec)
        return "", *show(reply, history)

    def on_confirm(session: chat.Session, history: list):
        reply = chat.confirm(agent, session)
        persist_chat_session(session_file, reply[0], app_spec.name, app_spec)
        return show(reply, history)

    def on_cancel(session: chat.Session, history: list):
        reply = chat.cancel(session)
        persist_chat_session(session_file, reply[0], app_spec.name, app_spec)
        return show(reply, history)

    def on_load(session: chat.Session):
        return (state_rows(session.state, app_spec), gr.update(visible=session.can_confirm),
                gr.update(visible=session.pending is not None))

    headers, rows = app_spec.view_state(initial.state)
    with gr.Blocks(title=f"MuSDK: {app_spec.name}") as page:
        session = gr.State(lambda: load_startup_session(app_spec, session_file))  # fresh per page load
        gr.Markdown(f"## {app_spec.app.name.capitalize()}\nModel: `{base_agent.backend.name}`")
        tasks = gr.Dataframe(headers=headers, value=rows, interactive=False)
        history = gr.Chatbot(label="Chat")
        message = gr.Textbox(label="Request", placeholder="describe a change")
        with gr.Row():
            confirm_button = gr.Button("Confirm", variant="primary", visible=initial.can_confirm)
            cancel_button = gr.Button("Cancel", visible=initial.pending is not None)
        outputs = [session, history, tasks, confirm_button, cancel_button]
        message.submit(on_send, [message, session, history], [message, *outputs])
        confirm_button.click(on_confirm, [session, history], outputs)
        cancel_button.click(on_cancel, [session, history], outputs)
        page.load(on_load, [session], [tasks, confirm_button, cancel_button])
    return page


if __name__ == "__main__":
    options = choose_web_options(sys.argv[1:])
    for warning in options.warnings:
        print(f"warning: {warning}", file=sys.stderr)
    print(format_startup_summary(options))
    agent = prepare_agent(options)
    import gradio as gr

    # Gradio's default theme fetches Google Fonts: system fonts keep the demo offline.
    theme = gr.themes.Default(font=["system-ui", "sans-serif"], font_mono=["ui-monospace", "monospace"])
    try:
        page = build(agent, options.session_file)
    except SessionStoreError as error:
        raise SystemExit(f"Could not load session file: {error}") from error
    page.launch(theme=theme, **launch_kwargs(options))
