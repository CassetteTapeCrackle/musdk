#!/usr/bin/env python3
"""Desktop demo of a registered app: a pywebview window (or a browser tab) over the MuSDK runtime.

DesktopController holds one chat session, the active model and live memory telemetry. It returns
plain dicts, so the same methods serve window.pywebview.api (DesktopBridge) and the local JSON
endpoints of start_ui_server (the --browser mode, which needs no pywebview).

    musdk ui                      # the to-do app in a window
    musdk ui table --browser      # the table app in a browser tab
    uv run python ui/app.py --app todo --model lexical
"""

from __future__ import annotations

import argparse
import gc
import importlib.util
import json
import os
import subprocess
import sys
import threading
import time
import webbrowser
from collections import deque
from dataclasses import asdict, dataclass
from datetime import date
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import ClassVar

try:
    import resource
except ImportError:  # Windows has no resource module
    resource = None  # type: ignore[assignment]

from musdk.backends.registry import build_backend
from musdk.contract import registry
from musdk.eval.calibration import CalibratedBackend, Calibration, load_calibration_file
from musdk.eval.folds import ensure_not_heldout
from musdk.models import manifest
from musdk.resources import RESOURCE_DIRS, resolve_known_cases
from musdk.runtime import chat
from musdk.runtime.agent import TOOL_QUESTION, Agent, Settings
from musdk.runtime.decision import Backend
from musdk.runtime.reasoning import KnownCaseStore, ReasoningAgent
from musdk.runtime.web import load_startup_session, persist_chat_session

UI_DIR = Path(__file__).resolve().parent
MODEL_ORDER = ("crivo", "laya", "lexical")
GLASS_MODES = ("clear", "white")
SAMPLES = {
    "todo": ["mark buy milk done", "delete call the dentist", "add water plants due Friday", "add a task"],
    "table": ["sort rows by city", "delete Ben", "set Ada's city to Bordeaux", "add row Dana"],
}
_KIB_PER_MIB = 1024.0
NO_KNOWN_CASES = "No known-cases file is available for this app."


def bundled_known_cases(app_name: str) -> Path | None:
    """The known-cases file shipped for app_name, or None when the package has none."""
    path = RESOURCE_DIRS["examples"] / "known_cases" / f"{app_name}.json"
    return path if path.is_file() else None


def read_process_memory_mib() -> tuple[float, float]:
    """(current RSS, OS peak RSS) of this process in MiB, with peak >= current > 0."""
    current = peak = 0.0
    if sys.platform == "darwin":
        try:
            out = subprocess.run(["ps", "-o", "rss=", "-p", str(os.getpid())], capture_output=True,
                                 text=True, check=True).stdout
            current = float(out.strip()) / _KIB_PER_MIB
        except (OSError, ValueError, subprocess.CalledProcessError):
            current = 0.0
        if resource is not None:
            peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1024.0 * 1024.0)  # bytes on macOS
    else:
        try:
            for line in Path("/proc/self/status").read_text().splitlines():
                key, _, value = line.partition(":")
                if key in ("VmRSS", "VmHWM"):
                    mib = float(value.split()[0]) / _KIB_PER_MIB
                    current, peak = (mib, peak) if key == "VmRSS" else (current, mib)
        except (OSError, ValueError, IndexError):
            pass
        if peak <= 0.0 and resource is not None:
            peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / _KIB_PER_MIB  # KiB on Linux
    if current <= 0.0:
        current = peak
    current = max(current, 1e-3)
    return current, max(peak, current)


@dataclass(frozen=True)
class ModelInfo:
    key: str
    label: str
    manifest_name: str | None
    backend: str
    disk_mib: float
    license: str
    calibration: str | None  # path of the calibration file, or None
    installed: bool
    available: bool
    hint: str = ""


_MODEL_FAMILIES = (("crivo", "Crivo 68M"), ("laya", "Laya"))


def _pick_manifest_entry(entries: dict[str, manifest.ModelEntry], family: str,
                         app_name: str) -> manifest.ModelEntry | None:
    """Published manifest entry for family: exact app match first, else general base (app is None)."""
    published = [entry for entry in entries.values()
                 if entry.family == family and entry.status == "published"]
    for wanted_app in (app_name, None):
        match = next((entry for entry in published if entry.app == wanted_app), None)
        if match is not None:
            return match
    return None


def discover_models(app_name: str = "todo") -> list[ModelInfo]:
    """The models the demo can switch between for app_name, with whether each can load on this machine."""
    entries = manifest.load_manifest()
    has_onnxruntime = importlib.util.find_spec("onnxruntime") is not None
    models = []
    for key, label in _MODEL_FAMILIES:
        entry = _pick_manifest_entry(entries, key, app_name)
        if entry is None:
            continue
        installed = manifest.is_installed(entry.name)
        hint = ""
        if not installed:
            hint = f"musdk models fetch {manifest.short_alias(entry)}"
        elif not has_onnxruntime:
            hint = "uv sync --extra model"
        calibration = str(RESOURCE_DIRS["configs"] / entry.calibration) if entry.calibration else None
        models.append(ModelInfo(key, label if entry.app else f"{label} Base", entry.name, entry.backend,
                                round(entry.archive_size / (1024 * 1024), 1), entry.license, calibration,
                                installed, installed and has_onnxruntime, hint))
    models.append(ModelInfo("lexical", "Lexical", None, "lexical", 0, "AGPL-3.0-only", None, True, True))
    return models


def normalize_model_key(raw: str | None, app_name: str = "todo") -> str | None:
    """A model key (crivo, laya, lexical) for a key, manifest name or alias; ValueError when it does not fit app_name."""
    if raw is None or raw in MODEL_ORDER:
        return raw
    entry = manifest.resolve_entry(raw, app=app_name)
    if entry is None:
        raise ValueError(f"unknown model {raw!r}; choose from {', '.join(MODEL_ORDER)} or a manifest alias")
    for model in discover_models(app_name):
        if model.manifest_name == entry.name:
            return model.key
    fitted = manifest.resolve_entry(entry.family, app=app_name)
    raise ValueError(f"{raw!r} is not the {entry.family} model the {app_name} app uses; "
                     f"pass {entry.family} or {manifest.short_alias(fitted)}")


class DesktopController:
    """One chat session, the active model and its telemetry. Every public method returns a JSON dict."""

    def __init__(self, app_name: str = "todo", model_key: str | None = None, glass: str = "clear",
                 reasoning: bool = False, session_file: Path | None = None, today: date | None = None,
                 known_cases: bool = False, known_cases_file: Path | None = None):
        self._app_spec = registry.get_app(app_name)
        if glass not in GLASS_MODES:
            raise ValueError(f"unknown glass {glass!r}; choose from {', '.join(GLASS_MODES)}")
        self._glass = glass
        if known_cases_file is not None and not Path(known_cases_file).is_file():
            raise ValueError(f"known-cases file not found: {known_cases_file}")
        self._known_cases_path = Path(known_cases_file) if known_cases_file else bundled_known_cases(app_name)
        known_cases = known_cases or known_cases_file is not None
        if known_cases and self._known_cases_path is None:
            raise ValueError(NO_KNOWN_CASES)
        self._known_cases = known_cases
        self._reasoning = reasoning or known_cases
        self._known_case_store: KnownCaseStore | None = None
        self._session_file = session_file
        self._fixed_today = today
        self._lock = threading.Lock()
        self._telemetry_lock = threading.Lock()
        self._models = {model.key: model for model in discover_models(app_name)}
        model_key = normalize_model_key(model_key, app_name)
        if model_key is None:
            model_key = next(key for key in MODEL_ORDER if key in self._models and self._models[key].available)
        problem = self._model_problem(model_key)
        if problem:
            raise ValueError(problem)
        self.history: list[dict] = []
        self.rss_samples: deque[dict] = deque(maxlen=90)
        self.request_history: deque[dict] = deque(maxlen=24)
        self.last_request: dict | None = None
        self.peak_rss_mib = 0.0
        self._model_key = model_key
        self._base_agent, self.model_load_ms = self._build_agent(model_key)
        self._agent = self._wrap(self._base_agent)
        self._session = load_startup_session(self._app_spec, session_file)
        self._sample(f"load:{model_key}")

    # Public API: window.pywebview.api and the JSON endpoints call these.

    def get_bootstrap(self) -> dict:
        with self._lock:
            spec = self._app_spec
            return {**self._state_payload(), "app": spec.name, "title": spec.app.name.capitalize(),
                    "description": spec.app.description, "glass": self._glass,
                    "samples": list(SAMPLES.get(spec.name, []))}

    def send_message(self, message: str) -> dict:
        message = str(message or "").strip()
        with self._lock:
            if not message:
                return self._state_payload()
            return self._timed(message, lambda: chat.send(self._agent, self._session, message, self._today()))

    def confirm_pending(self) -> dict:
        with self._lock:
            return self._timed("confirm", lambda: chat.confirm(self._agent, self._session), record_user=False)

    def cancel_pending(self) -> dict:
        with self._lock:
            self._session, reply = chat.cancel(self._session)
            self.history.append({"role": "assistant", "content": reply})
            self._persist()
            return self._state_payload()

    def toggle_todo(self, task_id: int) -> dict:
        with self._lock:
            if self._app_spec.name != "todo":
                return {**self._state_payload(), "ok": False, "error": "toggle_todo needs the todo app"}
            task = next((t for t in self._session.state.tasks if t.id == int(task_id)), None)
            if task is None:
                return {**self._state_payload(), "ok": False, "error": f"no task {task_id}"}
            tool = "reopen_task" if task.is_done else "complete_task"
            self._session = chat.Session(self._app_spec.app.run(self._session.state, tool, {"task": task.id}))
            self._persist()
            return self._state_payload()

    def reset_state(self) -> dict:
        with self._lock:
            self._session = chat.Session(self._app_spec.starting_state)
            self.history.clear()
            self._persist()
            self._sample("reset")
            return self._state_payload()

    def switch_model(self, model_key: str) -> dict:
        with self._lock:
            problem = self._model_problem(model_key)
            if problem:
                return {"ok": False, "error": problem, "models": self._model_list(),
                        "activeModel": self._model_key}
            try:
                new_agent, load_ms = self._build_agent(model_key)
            except (OSError, ValueError, RuntimeError, ImportError) as error:
                return {"ok": False, "error": f"Failed to load {self._models[model_key].label}: {error}",
                        "models": self._model_list(), "activeModel": self._model_key}
            self._base_agent = new_agent
            self._agent = self._wrap(new_agent)
            with self._telemetry_lock:
                self._model_key = model_key
                self.model_load_ms = load_ms
            gc.collect()
            self._sample(f"load:{model_key}")
            return self._state_payload()

    def set_options(self, reasoning: bool | None = None, known_cases: bool | None = None) -> dict:
        """Turn the reasoning layer and the known-case store on or off without reloading the model."""
        with self._lock:
            if reasoning is False and known_cases is True:
                return {"ok": False, "error": "Known cases require reasoning to stay on."}
            new_reasoning = self._reasoning if reasoning is None else bool(reasoning)
            new_known = self._known_cases if known_cases is None else bool(known_cases)
            if known_cases:
                new_reasoning = True  # the known-case store runs inside ReasoningAgent
            if reasoning is False:
                new_known = False
            if new_known and self._known_cases_path is None:
                return {"ok": False, "error": NO_KNOWN_CASES}
            try:
                self._agent = self._wrap(self._base_agent, new_reasoning, new_known)
            except ValueError as error:
                return {"ok": False, "error": str(error)}
            with self._telemetry_lock:
                self._reasoning, self._known_cases = new_reasoning, new_known
            return self._state_payload()

    def poll_telemetry(self) -> dict:
        # Uses only _telemetry_lock so live RSS polling keeps ticking during model loads and inference.
        self._sample(None)
        return {"ok": True, "telemetry": self._telemetry()}

    # Internals: called with the lock held unless noted.

    def _model_problem(self, model_key: str) -> str:
        model = self._models.get(model_key)
        if model is None:
            return f"unknown model {model_key!r}; choose from {', '.join(self._models)}"
        if not model.available:
            return f"{model.label} is not available on this machine; run: {model.hint}"
        return ""

    def _calibration_matches_app(self, calibration_path: Path) -> bool:
        """Apply a bundled calibration config only to the app it was fitted for."""
        try:
            raw = json.loads(calibration_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return False
        app_name = raw.get("app")
        if isinstance(app_name, str):
            return app_name == self._app_spec.name
        # Bundled v2 configs have no explicit "app" key and were fitted on the to-do dev set.
        return self._app_spec.name == "todo"

    def _build_agent(self, model_key: str) -> tuple[Agent, float]:
        """Build the agent for model_key into a local first; return (agent, load_ms)."""
        model = self._models[model_key]
        t0 = time.perf_counter()
        path = str(manifest.model_dir(model.manifest_name)) if model.manifest_name else None
        backend: Backend = build_backend(model.backend, path)
        settings = None
        if model.calibration:
            cal_path = Path(model.calibration)
            if cal_path.is_file() and self._calibration_matches_app(cal_path):
                temperatures, thresholds = load_calibration_file(cal_path)
                backend = CalibratedBackend(backend, Calibration(temperatures))
                if thresholds is not None:
                    settings = Settings(act_at={**Settings().act_at, **thresholds})
        agent = Agent(self._app_spec.app, backend, settings)
        elapsed = (time.perf_counter() - t0) * 1000.0
        return agent, elapsed

    def _wrap(self, agent: Agent, reasoning: bool | None = None,
              known_cases: bool | None = None) -> Agent | ReasoningAgent:
        """Wrap the base agent in the reasoning layer the options ask for; cheap, no model load."""
        reasoning = self._reasoning if reasoning is None else reasoning
        known_cases = self._known_cases if known_cases is None else known_cases
        if not (reasoning or known_cases):
            return agent
        store = None
        if known_cases:
            if self._known_case_store is None:
                self._known_case_store = KnownCaseStore(self._known_cases_path, fuzzy=True)
            store = self._known_case_store
        return ReasoningAgent(agent, app=self._app_spec.app, known_cases=store, split=True, search=False)

    def _options(self) -> dict:
        return {"reasoning": self._reasoning, "knownCases": self._known_cases,
                "knownCasesAvailable": self._known_cases_path is not None}

    def _base_backend(self) -> Backend:
        """The backend the agent asks: its trace holds every decision of a request."""
        return getattr(self._agent, "agent", self._agent).backend

    def _today(self) -> date:
        return self._fixed_today or date.today()

    def _timed(self, label: str, step, record_user: bool = True) -> dict:
        """Run one chat step and record its trace, timing and memory."""
        backend = self._base_backend()
        before = len(backend.trace)
        t0 = time.perf_counter()
        self._session, reply = step()
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        new_decisions = backend.trace[before:]
        trace = [{"question": d.question, "kind": d.kind, "choice": d.choice, "confidence": d.confidence,
                  "latencyMs": d.latency_s * 1000.0, "optionsCount": len(d.options),
                  "promptTokens": d.prompt_tokens} for d in new_decisions]
        tool_questions = sum(d.question == TOOL_QUESTION for d in new_decisions)
        calls = sum(line.startswith("Done:") for line in reply.split("\n\n"))
        step_count = tool_questions or (max(1, calls) if new_decisions else 0)
        if self._session.can_confirm:
            outcome = "confirm"
        elif self._session.pending is not None:
            outcome = "ask"
        elif reply.startswith("Done:"):
            outcome = "done"
        elif reply.startswith("I stopped:"):
            outcome = "decline"
        else:
            outcome = "query"
        if record_user:
            self.history.append({"role": "user", "content": label})
        self.history.append({"role": "assistant", "content": reply})
        sample = self._sample("req")
        request = {"request": label, "outcome": outcome, "latencyMs": elapsed_ms, "stepCount": step_count,
                   "questionCount": len(new_decisions), "model": self._model_key, "trace": trace,
                   "rssMib": sample["rssMib"], "peakMib": sample["peakMib"], "at": sample["t"]}
        with self._telemetry_lock:
            self.request_history.append(request)
            self.last_request = request
        self._persist()
        return {**self._state_payload(), "reply": reply, "request": request}

    def _persist(self) -> None:
        persist_chat_session(self._session_file, self._session, self._app_spec.name)

    def _sample(self, event: str | None) -> dict:
        rss, os_peak = read_process_memory_mib()
        with self._telemetry_lock:
            self.peak_rss_mib = max(self.peak_rss_mib, os_peak, rss)
            sample = {"t": time.time(), "rssMib": rss, "peakMib": self.peak_rss_mib, "event": event}
            self.rss_samples.append(sample)
        return sample

    def _model_list(self) -> list[dict]:
        return [asdict(model) for model in self._models.values()]

    def _pending(self) -> dict | None:
        pending = self._session.pending
        if pending is None:
            return None
        args = {name: value.isoformat() if isinstance(value, date) else value for name, value in pending.args.items()}
        tools_by_name = {t.name: t for t in self._app_spec.app.tools}
        plan = chat.plan_calls(self._session)
        if plan:
            risk = "delete" if any(
                tools_by_name.get(call.tool) and tools_by_name[call.tool].risk == "delete"
                for call in plan
            ) else (tools_by_name[pending.tool].risk if pending.tool in tools_by_name else "edit")
        else:
            risk = tools_by_name[pending.tool].risk if pending.tool in tools_by_name else "edit"
        target_id = pending.args["task"] if "task" in pending.args else pending.args.get("row")
        return {"canConfirm": self._session.can_confirm, "tool": pending.tool,
                "risk": risk, "args": args, "missing": list(self._session.missing),
                "targetId": target_id, "plannedCallsCount": len(plan)}

    def _telemetry(self) -> dict:
        with self._telemetry_lock:
            model = self._models[self._model_key]
            return {"rssMib": self.rss_samples[-1]["rssMib"] if self.rss_samples else 0.0,
                    "peakMib": self.peak_rss_mib, "modelLoadMs": self.model_load_ms,
                    "activeModel": model.key, "activeBackend": model.backend, "activeModelLabel": model.label,
                    "activeModelDiskMib": model.disk_mib, "requestCount": len(self.request_history),
                    "totalQuestions": sum(r["questionCount"] for r in self.request_history),
                    "samples": list(self.rss_samples),
                    "recentLatencies": [r["latencyMs"] for r in self.request_history],
                    "lastRequest": self.last_request, "options": self._options()}

    def _state_payload(self) -> dict:
        headers, rows = self._app_spec.view_state(self._session.state)
        return {"ok": True, "headers": headers, "rows": rows,
                "snapshot": self._app_spec.app.snapshot(self._session.state),
                "models": self._model_list(), "activeModel": self._model_key, "history": list(self.history),
                "pending": self._pending(), "options": self._options(), "telemetry": self._telemetry()}


class DesktopBridge:
    """The object pywebview exposes as window.pywebview.api."""

    def __init__(self, controller: DesktopController):
        self._controller = controller

    def get_bootstrap(self) -> dict:
        return self._controller.get_bootstrap()

    def send_message(self, message: str) -> dict:
        return self._controller.send_message(message)

    def confirm_pending(self) -> dict:
        return self._controller.confirm_pending()

    def cancel_pending(self) -> dict:
        return self._controller.cancel_pending()

    def toggle_todo(self, task_id: int) -> dict:
        return self._controller.toggle_todo(task_id)

    def reset_state(self) -> dict:
        return self._controller.reset_state()

    def switch_model(self, model_key: str) -> dict:
        return self._controller.switch_model(model_key)

    def set_options(self, reasoning: bool | None = None, known_cases: bool | None = None) -> dict:
        return self._controller.set_options(reasoning, known_cases)

    def poll_telemetry(self) -> dict:
        return self._controller.poll_telemetry()


def _routes(controller: DesktopController) -> dict[tuple[str, str], object]:
    return {
        ("GET", "/api/bootstrap"): lambda body: controller.get_bootstrap(),
        ("GET", "/api/telemetry"): lambda body: controller.poll_telemetry(),
        ("POST", "/api/send"): lambda body: controller.send_message(body.get("message", "")),
        ("POST", "/api/confirm"): lambda body: controller.confirm_pending(),
        ("POST", "/api/cancel"): lambda body: controller.cancel_pending(),
        ("POST", "/api/toggle_todo"): lambda body: controller.toggle_todo(int(body.get("taskId", 0))),
        ("POST", "/api/reset"): lambda body: controller.reset_state(),
        ("POST", "/api/switch_model"): lambda body: controller.switch_model(str(body.get("model", ""))),
        ("POST", "/api/options"): lambda body: controller.set_options(_optional_bool(body, "reasoning"),
                                                                      _optional_bool(body, "knownCases")),
    }


def _optional_bool(body: dict, key: str) -> bool | None:
    value = body.get(key)
    if value is not None and not isinstance(value, bool):
        raise TypeError(f"{key} must be true, false or null")
    return value


class _Handler(SimpleHTTPRequestHandler):
    routes: ClassVar[dict] = {}

    def _valid_host(self) -> bool:
        expected = f"127.0.0.1:{self.server.server_address[1]}"
        return self.headers.get("Host") == expected

    def do_GET(self) -> None:
        if not self._valid_host():
            self._reply(403, {"ok": False, "error": "invalid Host header"})
            return
        if not self._api("GET", {}):
            super().do_GET()

    def do_POST(self) -> None:
        if not self._valid_host():
            self._reply(403, {"ok": False, "error": "invalid Host header"})
            return
        content_type = (self.headers.get("Content-Type") or "").split(";", 1)[0].strip().lower()
        if content_type != "application/json":
            self._reply(415, {"ok": False, "error": "Content-Type must be application/json"})
            return
        raw_length = self.headers.get("Content-Length") or "0"
        try:
            length = int(raw_length)
        except ValueError:
            self._reply(400, {"ok": False, "error": "invalid Content-Length"})
            return
        if length < 0:
            self._reply(400, {"ok": False, "error": "invalid Content-Length"})
            return
        try:
            body = json.loads(self.rfile.read(length) or b"{}") if length else {}
        except json.JSONDecodeError:
            body = None
        if not isinstance(body, dict):
            self._reply(400, {"ok": False, "error": "the body must be a JSON object"})
        elif not self._api("POST", body):
            self._reply(404, {"ok": False, "error": f"no endpoint {self.path}"})

    def _api(self, method: str, body: dict) -> bool:
        route = self.routes.get((method, self.path.split("?", 1)[0]))
        if route is None:
            return False
        try:
            self._reply(200, route(body))
        except (ValueError, TypeError) as error:
            self._reply(400, {"ok": False, "error": str(error)})
        return True

    def _reply(self, status: int, payload: dict) -> None:
        data = json.dumps(payload).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def log_message(self, format: str, *args: object) -> None:
        pass


def start_ui_server(ui_dir: Path, controller: DesktopController, port: int = 0,
                    enable_api: bool = True) -> tuple[ThreadingHTTPServer, str]:
    """Serve ui_dir (and optional JSON endpoints) on 127.0.0.1 in a daemon thread."""
    routes = _routes(controller) if enable_api else {}
    handler = type("UiHandler", (_Handler,), {"routes": routes})
    server = ThreadingHTTPServer(("127.0.0.1", port), partial(handler, directory=str(ui_dir)))
    server.daemon_threads = True
    threading.Thread(target=server.serve_forever, daemon=True).start()
    return server, f"http://127.0.0.1:{server.server_address[1]}/"


def launch_desktop(app_name: str = "todo", model_key: str | None = None, glass: str = "clear",
                   reasoning: bool = True, session_file: Path | None = None, browser: bool = False,
                   port: int = 0, known_cases: bool = False, known_cases_file: Path | None = None) -> None:
    controller = DesktopController(app_name, model_key, glass, reasoning, session_file,
                                   known_cases=known_cases, known_cases_file=known_cases_file)
    if not browser:
        try:
            import webview
        except ImportError as error:
            raise SystemExit("The desktop window needs pywebview: pip install 'musdk-ai[desktop]' "
                             "or uv sync --extra desktop (or pass --browser).") from error
    server, url = start_ui_server(UI_DIR, controller, port, enable_api=browser)
    title = f"MuSDK: {controller.get_bootstrap()['title']}"
    try:
        if browser:
            print(f"Serving {title} at {url} (Ctrl+C to stop)")
            webbrowser.open(url)
            threading.Event().wait()
        else:
            webview.create_window(title, url, js_api=DesktopBridge(controller), width=1180, height=780)
            webview.start()
    except KeyboardInterrupt:
        pass
    finally:
        server.shutdown()
        server.server_close()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="ui/app.py", description="MuSDK desktop demo.")
    names = registry.app_names()
    parser.add_argument("app_pos", nargs="?", metavar="APP", choices=names, help="registered app (default: todo)")
    parser.add_argument("--app", choices=names, default=None, help="registered app (default: todo)")
    parser.add_argument("--model", metavar="MODEL",
                        help="crivo, laya, lexical or a manifest alias such as crivo-base "
                             "(default: the first available of crivo, laya, lexical)")
    parser.add_argument("--glass", choices=GLASS_MODES, default="clear")
    parser.add_argument("--reasoning", action=argparse.BooleanOptionalAction, default=True,
                        help="run the reasoning layer (default: on; pass --no-reasoning to disable)")
    parser.add_argument("--known-cases", action="store_true",
                        help="replay the bundled known-case store (implies --reasoning)")
    parser.add_argument("--known-cases-file", type=Path, metavar="PATH",
                        help="custom known-cases JSON or a bundled name such as todo "
                             "(implies --known-cases and --reasoning)")
    parser.add_argument("--session-file", type=Path, help="JSON session file kept across restarts")
    parser.add_argument("--browser", action="store_true", help="open a browser tab instead of a window")
    parser.add_argument("--port", type=int, default=0, help="local port (default: any free port)")
    args = parser.parse_args(argv)
    if args.app_pos and args.app and args.app_pos != args.app:
        parser.error(f"app {args.app_pos!r} conflicts with --app {args.app}")
    app_name = args.app_pos or args.app or "todo"
    try:
        known_cases_file = None
        if args.known_cases_file is not None:
            known_cases_file = ensure_not_heldout(resolve_known_cases(ensure_not_heldout(args.known_cases_file)))
        session_file = ensure_not_heldout(args.session_file) if args.session_file is not None else None
        launch_desktop(app_name=app_name, model_key=normalize_model_key(args.model, app_name), glass=args.glass,
                       reasoning=args.reasoning, session_file=session_file, browser=args.browser,
                       port=args.port, known_cases=args.known_cases, known_cases_file=known_cases_file)
    except ValueError as error:
        parser.error(str(error))
    return 0


if __name__ == "__main__":
    sys.exit(main())
