"""Chat demo of a registered app, on this machine only: python -m musdk.runtime.web [--lexical]

Optional --backend NAME and --model PATH choose any backend from backends.registry. Without them the
demo uses bekko-v0-17m from the musdk model cache when its manifest exists, otherwise the lexical fallback. Optional
--calibration FILE, --reasoning, --known-cases PATH, --search, --search-depth, --search-width and
--fuzzy-known-cases enable calibration and the reasoning layer. Optional --session-file PATH keeps
chat state across restarts.
"""

from __future__ import annotations

import argparse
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
from musdk.resources import models_cache_dir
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


def choose_web_options(argv: list[str], model_dir: Path = MODEL_DIR) -> WebOptions:
    """Parse all web CLI args; pure so tests need no gradio."""
    parser = argparse.ArgumentParser(prog="musdk serve", description="Chat demo for an app.")
    parser.add_argument("--app", choices=registry.APP_NAMES, default="todo",
                        help="app to demo (default: todo)")
    parser.add_argument("--lexical", action="store_true", help="shortcut for --backend lexical")
    parser.add_argument("--backend", help="backend registry name")
    parser.add_argument("--model", help="model path or id passed to the backend")
    parser.add_argument("--calibration", type=Path, help="calibration report or temperatures JSON")
    parser.add_argument("--reasoning", action="store_true", help="run the reasoning layer")
    parser.add_argument("--known-cases", type=Path, help="known case JSON path for --reasoning")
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
    args = parser.parse_args(argv)
    if args.lexical and args.backend:
        parser.error("--lexical cannot be combined with --backend")
    if args.lexical:
        name, model_path = "lexical", None
    elif args.backend:
        name, model_path = args.backend, args.model
    elif (model_dir / "manifest.json").exists():
        name, model_path = "bekko", args.model or str(model_dir)
    elif args.model:
        parser.error("--model needs --backend when the default bekko model is absent")
    else:
        name, model_path = "lexical", None
    return WebOptions(name, model_path, args.calibration, args.reasoning, args.known_cases,
                      args.search, args.fuzzy_known_cases, args.app,
                      args.search_depth, args.search_width, args.session_file)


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
    if not options.reasoning and not options.search:
        return agent
    store = (KnownCaseStore(options.known_cases, fuzzy=options.fuzzy_known_cases)
             if options.known_cases else None)
    search_options = {}
    if options.search_depth != 1 or options.search_width != 3:
        search_options = {"search_depth": options.search_depth, "search_width": options.search_width}
    return ReasoningAgent(agent, app=spec.app, known_cases=store, split=True, search=options.search,
                          **search_options)


def _registered_specs() -> list[AppSpec]:
    return [get_app(name) for name in registry.APP_NAMES]


def state_rows(state: object, app_spec: AppSpec | None = None) -> list[list[str]]:
    """The rows the demo shows for state; without app_spec, the registered app whose state type matches."""
    spec = app_spec or next((spec for spec in _registered_specs()
                             if type(spec.starting_state) is type(state)), None)
    if spec is None:
        raise ValueError(f"no registered app has state type {type(state).__name__}")
    return spec.view_state(state)[1]


task_rows = state_rows  # compatibility alias for the old name


def _spec_for(agent: Agent | ReasoningAgent) -> AppSpec:
    base_agent = getattr(agent, "agent", agent)
    app = getattr(base_agent, "app", None) or getattr(agent, "app", None)
    spec = next((spec for spec in _registered_specs() if spec.app is app), None)
    if spec is None:
        raise ValueError(f"web demo has no starting state for app {getattr(app, 'name', app)!r}")
    return spec


def load_startup_session(app_spec: AppSpec, session_file: Path | None) -> chat.Session:
    if session_file is None or not session_file.exists():
        return chat.Session(app_spec.starting_state)
    return load_session(session_file, app_spec)


def persist_chat_session(session_file: Path | None, session: chat.Session, app_name: str) -> None:
    if session_file is not None:
        save_session(session_file, session, app_name)


def build(agent: Agent | ReasoningAgent, session_file: Path | None = None) -> gr.Blocks:
    import gradio as gr

    app_spec = _spec_for(agent)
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
        persist_chat_session(session_file, reply[0], app_spec.name)
        return "", *show(reply, history)

    def on_confirm(session: chat.Session, history: list):
        reply = chat.confirm(agent, session)
        persist_chat_session(session_file, reply[0], app_spec.name)
        return show(reply, history)

    def on_cancel(session: chat.Session, history: list):
        reply = chat.cancel(session)
        persist_chat_session(session_file, reply[0], app_spec.name)
        return show(reply, history)

    headers, rows = app_spec.view_state(initial.state)
    with gr.Blocks(title=f"MuSDK: {app_spec.name}") as page:
        session = gr.State(initial)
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
    return page


if __name__ == "__main__":
    options = choose_web_options(sys.argv[1:])
    agent = prepare_agent(options)
    import gradio as gr

    # Gradio's default theme fetches Google Fonts: system fonts keep the demo offline.
    theme = gr.themes.Default(font=["system-ui", "sans-serif"], font_mono=["ui-monospace", "monospace"])
    try:
        page = build(agent, options.session_file)
    except SessionStoreError as error:
        raise SystemExit(f"Could not load session file: {error}") from error
    page.launch(theme=theme)
