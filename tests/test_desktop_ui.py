"""The desktop demo backend (ui/app.py): telemetry, model catalog, controller and local server.

Needs neither pywebview nor a downloaded model: the lexical backend and a stub backend run every flow.
"""

from __future__ import annotations

import importlib.util
import json
import sys
import urllib.request
from datetime import date
from pathlib import Path

import pytest

from musdk.runtime.agent import Agent, Settings
from musdk.runtime.decision import Backend, Decision
from musdk.runtime.reasoning import ReasoningAgent

UI_DIR = Path(__file__).resolve().parents[1] / "ui"
_spec = importlib.util.spec_from_file_location("musdk_desktop_ui", UI_DIR / "app.py")
ui_app = importlib.util.module_from_spec(_spec)
sys.modules[_spec.name] = ui_app
_spec.loader.exec_module(ui_app)

TODAY = date(2026, 12, 30)


class _PreferBackend(Backend):
    """Puts 0.9 on the first option that contains one of the preferred words, else spreads evenly."""

    name = "prefer"

    def __init__(self, preferred: tuple[str, ...]):
        super().__init__()
        self.preferred = preferred

    def _choice(self, state, question, options, kind):
        index = 1 if kind == "noul" else next(
            (i for i, option in enumerate(options) if any(word in option for word in self.preferred)), 0)
        rest = 0.1 / (len(options) - 1)
        return Decision(question, options, [0.9 if i == index else rest for i in range(len(options))], kind)


def _controller(app_name: str = "todo", **kwargs) -> ui_app.DesktopController:
    return ui_app.DesktopController(app_name, model_key="lexical", today=TODAY, **kwargs)


def _with_stub(controller: ui_app.DesktopController, *preferred: str) -> ui_app.DesktopController:
    """Swap in an agent that picks the preferred options and always asks before a delete."""
    settings = Settings(act_at={"add": 0.5, "edit": 0.6, "delete": 1.01})
    controller._agent = Agent(controller._app_spec.app, _PreferBackend(preferred), settings)
    return controller


def test_read_process_memory_mib_is_positive_with_peak_at_least_current():
    current, peak = ui_app.read_process_memory_mib()
    assert isinstance(current, float) and isinstance(peak, float)
    assert peak >= current > 0


def test_discover_models_lists_the_three_models_and_lexical_is_always_available():
    models = {model.key: model for model in ui_app.discover_models()}
    assert list(models) == ["crivo", "laya", "lexical"]
    assert models["crivo"].manifest_name == "crivo-68m-v2-onnx-int8"
    assert models["laya"].manifest_name == "laya-v2-pruned2-onnx-int8"
    assert models["laya"].backend == "laya-onnx"
    assert models["crivo"].disk_mib > 0
    lexical = models["lexical"]
    assert lexical.installed and lexical.available and lexical.manifest_name is None
    for key in ("crivo", "laya"):
        assert models[key].available or models[key].hint


def test_discover_models_picks_base_starters_for_table_and_v2_for_todo(monkeypatch):
    monkeypatch.setattr(ui_app.manifest, "is_installed", lambda name, cache_dir=None: False)
    todo = {model.key: model for model in ui_app.discover_models("todo")}
    assert todo["crivo"].manifest_name == "crivo-68m-v2-onnx-int8"
    assert todo["laya"].manifest_name == "laya-v2-pruned2-onnx-int8"
    assert todo["crivo"].hint == "musdk models fetch crivo-v2" and todo["laya"].hint == "musdk models fetch laya-v2"
    assert todo["crivo"].calibration and todo["laya"].calibration
    table = {model.key: model for model in ui_app.discover_models("table")}
    assert table["crivo"].manifest_name == "crivo-68m-base-onnx-int8"
    assert table["laya"].manifest_name == "laya-base-onnx-int8"
    assert table["crivo"].calibration is None and table["laya"].calibration is None
    assert table["crivo"].hint == "musdk models fetch crivo-base" and table["laya"].hint == "musdk models fetch laya-base"
    assert table["crivo"].label == "Crivo 68M Base" and table["laya"].label == "Laya Base"


def test_discover_models_skips_unpublished_app_entry_and_uses_published_base(monkeypatch):
    from dataclasses import replace

    entries = ui_app.manifest.load_manifest()
    draft_table = replace(entries["crivo-68m-v2-onnx-int8"], name="crivo-68m-table-draft",
                          app="table", status="unreleased")
    monkeypatch.setattr(ui_app.manifest, "load_manifest",
                        lambda: {"crivo-68m-table-draft": draft_table, **entries})
    models = {model.key: model for model in ui_app.discover_models("table")}
    assert models["crivo"].manifest_name == "crivo-68m-base-onnx-int8"


def test_discover_models_handles_empty_manifest_and_defaults_to_lexical(monkeypatch):
    monkeypatch.setattr(ui_app.manifest, "load_manifest", dict)
    models = ui_app.discover_models("table")
    assert [model.key for model in models] == ["lexical"]
    controller = ui_app.DesktopController("table", today=TODAY)
    assert controller._model_key == "lexical"


def test_desktop_controller_uses_app_specific_models_for_table():
    models = _controller("table")._models
    assert models["crivo"].manifest_name == "crivo-68m-base-onnx-int8"
    assert models["laya"].manifest_name == "laya-base-onnx-int8"


def test_ui_main_accepts_positional_app_and_model_alias(monkeypatch):
    calls = []
    monkeypatch.setattr(ui_app, "launch_desktop", lambda **kwargs: calls.append(kwargs))
    assert ui_app.main(["table", "--browser", "--model", "crivo-base"]) == 0
    assert calls[0]["app_name"] == "table" and calls[0]["model_key"] == "crivo" and calls[0]["browser"] is True
    assert ui_app.main(["--app", "table", "--model", "lexical"]) == 0
    assert calls[1]["app_name"] == "table" and calls[1]["model_key"] == "lexical"
    with pytest.raises(SystemExit):
        ui_app.main(["table", "--app", "todo"])
    with pytest.raises(SystemExit):  # crivo-v2 is the to-do model, not the one the table app uses
        ui_app.main(["table", "--model", "crivo-v2"])
    assert len(calls) == 2


def test_ui_main_resolves_a_bundled_known_cases_name(monkeypatch):
    calls = []
    monkeypatch.setattr(ui_app, "launch_desktop", lambda **kwargs: calls.append(kwargs))
    ui_app.main(["todo", "--known-cases-file", "todo"])
    assert calls[0]["known_cases_file"] == ui_app.bundled_known_cases("todo")


@pytest.mark.parametrize("flag", ["--session-file", "--known-cases-file"])
def test_ui_main_refuses_heldout_paths(monkeypatch, tmp_path, capsys, flag):
    monkeypatch.setattr(ui_app, "launch_desktop", lambda **kwargs: pytest.fail("must not launch"))
    with pytest.raises(SystemExit):
        ui_app.main(["todo", flag, str(tmp_path / "heldout" / "file.json")])
    assert "heldout" in capsys.readouterr().err


@pytest.mark.parametrize("app_name", ["todo", "table"])
def test_bootstrap_holds_the_app_view_models_and_samples(app_name):
    boot = _controller(app_name).get_bootstrap()
    assert boot["ok"] and boot["app"] == app_name and boot["activeModel"] == "lexical"
    assert boot["headers"] and boot["rows"] and boot["snapshot"]
    assert boot["samples"] == ui_app.SAMPLES[app_name]
    assert boot["pending"] is None and boot["history"] == []
    assert boot["telemetry"]["rssMib"] > 0
    json.dumps(boot)


@pytest.mark.parametrize(("app_name", "message"), [("todo", "mark buy milk done"), ("table", "sort rows by city")])
def test_send_message_records_trace_steps_and_memory(app_name, message):
    controller = _controller(app_name)
    payload = controller.send_message(message)
    request = payload["request"]
    assert payload["ok"] and request["questionCount"] == len(request["trace"]) > 0
    assert request["stepCount"] >= 1 and request["latencyMs"] >= 0
    assert all(step["latencyMs"] >= 0 and step["optionsCount"] >= 2 for step in request["trace"])
    assert request["peakMib"] >= request["rssMib"] > 0
    assert [entry["role"] for entry in payload["history"]] == ["user", "assistant"]
    assert controller.last_request is request and controller.rss_samples[-1]["event"] == "req"
    json.dumps(payload)


def test_blank_message_changes_nothing():
    controller = _controller()
    payload = controller.send_message("   ")
    assert payload["ok"] and payload["history"] == [] and controller.last_request is None


def test_read_only_query_counts_no_steps():
    payload = _controller().send_message("what is due today?")
    assert payload["request"]["outcome"] == "query" and payload["request"]["stepCount"] == 0


def test_delete_asks_then_confirm_deletes_the_task():
    controller = _with_stub(_controller(), "delete_task", "call the dentist")
    asked = controller.send_message("delete call the dentist")
    assert asked["request"]["outcome"] == "confirm"
    assert asked["pending"]["tool"] == "delete_task" and asked["pending"]["canConfirm"]
    target = asked["pending"]["targetId"]
    done = controller.confirm_pending()
    assert done["pending"] is None and done["reply"].startswith("Done: delete task")
    assert target not in [task["id"] for task in done["snapshot"]["tasks"]]
    assert done["request"]["request"] == "confirm"


def test_delete_asks_then_cancel_keeps_the_row():
    controller = _with_stub(_controller("table"), "delete_row", "Ben")
    asked = controller.send_message("delete Ben")
    assert asked["pending"]["tool"] == "delete_row"
    rows_before = asked["rows"]
    cancelled = controller.cancel_pending()
    assert cancelled["pending"] is None and cancelled["rows"] == rows_before
    assert cancelled["history"][-1]["content"].startswith("Cancelled")


def test_toggle_todo_flips_done_and_reset_restores_the_start():
    controller = _controller()
    task = controller.get_bootstrap()["snapshot"]["tasks"][0]
    toggled = controller.toggle_todo(task["id"])
    assert toggled["snapshot"]["tasks"][0]["done"] is not task["done"]
    back = controller.toggle_todo(task["id"])
    assert back["snapshot"]["tasks"][0]["done"] is task["done"]
    controller.send_message("mark buy milk done")
    reset = controller.reset_state()
    assert reset["history"] == [] and reset["pending"] is None
    assert reset["snapshot"] == controller._app_spec.app.snapshot(controller._app_spec.starting_state)
    assert controller.rss_samples[-1]["event"] == "reset"


def test_toggle_todo_refuses_the_table_app():
    assert _controller("table").toggle_todo(1)["ok"] is False


def test_switch_model_to_lexical_and_error_for_a_missing_model(monkeypatch):
    controller = _controller()
    switched = controller.switch_model("lexical")
    assert switched["ok"] and switched["activeModel"] == "lexical"
    assert controller.rss_samples[-1]["event"] == "load:lexical"
    controller._models["crivo"] = ui_app.ModelInfo(
        "crivo", "Crivo 68M", "crivo-68m-v2-onnx-int8", "crivo-onnx", 1.0, "CC-BY-NC-4.0", None,
        False, False, "musdk models fetch crivo-68m-v2-onnx-int8")
    refused = controller.switch_model("crivo")
    assert refused["ok"] is False and "musdk models fetch" in refused["error"]
    assert refused["activeModel"] == "lexical" and len(refused["models"]) == 3
    assert controller.switch_model("nope")["ok"] is False


def test_poll_telemetry_accumulates_samples_with_a_monotonic_peak():
    controller = _controller()
    peaks = [controller.poll_telemetry()["telemetry"]["peakMib"] for _ in range(5)]
    telemetry = controller.poll_telemetry()["telemetry"]
    assert peaks == sorted(peaks) and telemetry["peakMib"] >= telemetry["rssMib"] > 0
    assert len(telemetry["samples"]) == 7  # the load sample, then six polls
    assert telemetry["activeModel"] == "lexical" and telemetry["activeBackend"] == "lexical"
    assert telemetry["modelLoadMs"] >= 0 and telemetry["requestCount"] == 0


def test_session_file_is_written_after_a_request(tmp_path):
    session_file = tmp_path / "session.json"
    _controller(session_file=session_file).send_message("add a task")
    assert session_file.is_file()


def test_ui_server_serves_bootstrap_telemetry_and_send():
    controller = _controller()
    server, url = ui_app.start_ui_server(UI_DIR, controller)
    try:
        with urllib.request.urlopen(url + "api/bootstrap") as response:
            assert json.load(response)["app"] == "todo"
        with urllib.request.urlopen(url + "api/telemetry") as response:
            assert json.load(response)["telemetry"]["rssMib"] > 0
        body = json.dumps({"message": "mark buy milk done"}).encode()
        request = urllib.request.Request(url + "api/send", data=body, method="POST",
                                         headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(request) as response:
            assert json.load(response)["request"]["questionCount"] > 0
        with urllib.request.urlopen(url + "README.md") as response:
            assert response.status == 200
    finally:
        server.shutdown()
        server.server_close()


def test_ui_server_serves_the_demo_page_widget_and_components():
    server, url = ui_app.start_ui_server(UI_DIR, _controller())
    try:
        with urllib.request.urlopen(url) as response:
            assert response.status == 200 and "demo.js" in response.read().decode()
        with urllib.request.urlopen(url + "src/musdkWidget.js") as response:
            assert response.status == 200 and "javascript" in response.headers["Content-Type"]
        with urllib.request.urlopen(url + "components.html") as response:
            assert response.status == 200
    finally:
        server.shutdown()
        server.server_close()


def test_bridge_exposes_the_controller_methods():
    names = ["get_bootstrap", "send_message", "confirm_pending", "cancel_pending", "toggle_todo",
             "reset_state", "switch_model", "set_options", "poll_telemetry"]
    bridge = ui_app.DesktopBridge(_controller())
    assert all(callable(getattr(bridge, name)) for name in names)
    assert bridge.get_bootstrap()["ok"]


def test_poll_telemetry_does_not_block_on_controller_lock():
    controller = _controller()
    result = {}

    def poll():
        result["payload"] = controller.poll_telemetry()

    with controller._lock:
        thread = __import__("threading").Thread(target=poll)
        thread.start()
        thread.join(timeout=1.0)
        assert not thread.is_alive(), "poll_telemetry blocked on controller lock"
    assert result["payload"]["ok"] and result["payload"]["telemetry"]["rssMib"] > 0


def test_failed_model_switch_keeps_existing_agent_working(monkeypatch):
    controller = _controller()
    controller._models["crivo"] = ui_app.ModelInfo(
        "crivo", "Crivo 68M", "crivo-68m-v2-onnx-int8", "crivo-onnx", 1.0, "CC-BY-NC-4.0", None,
        True, True, "")

    def broken_backend(name, path=None):
        raise RuntimeError("corrupt onnx file")

    monkeypatch.setattr(ui_app, "build_backend", broken_backend)
    failed = controller.switch_model("crivo")
    assert failed["ok"] is False and "corrupt onnx file" in failed["error"]
    assert failed["activeModel"] == "lexical"
    # Existing lexical agent must still work cleanly after the failed switch.
    reply = controller.send_message("mark buy milk done")
    assert reply["ok"]


def test_ui_server_enforces_host_content_type_and_enable_api():
    controller = _controller()
    server, url = ui_app.start_ui_server(UI_DIR, controller, enable_api=True)
    try:
        bad_host = urllib.request.Request(url + "api/bootstrap", headers={"Host": "evil.example:80"})
        with pytest.raises(urllib.error.HTTPError) as exc:
            urllib.request.urlopen(bad_host)
        assert exc.value.code == 403

        plain_post = urllib.request.Request(url + "api/send", data=b'{"message":"hi"}', method="POST",
                                            headers={"Content-Type": "text/plain"})
        with pytest.raises(urllib.error.HTTPError) as exc:
            urllib.request.urlopen(plain_post)
        assert exc.value.code == 415
    finally:
        server.shutdown()
        server.server_close()

    server_no_api, url_no_api = ui_app.start_ui_server(UI_DIR, controller, enable_api=False)
    try:
        with pytest.raises(urllib.error.HTTPError) as exc:
            urllib.request.urlopen(url_no_api + "api/bootstrap")
        assert exc.value.code == 404
    finally:
        server_no_api.shutdown()
        server_no_api.server_close()


def test_pending_includes_risk_and_preserves_zero_target_id():
    controller = _controller()
    from musdk.runtime.agent import Call

    controller._session = ui_app.chat.Session(
        controller._session.state,
        pending=Call("delete_task", {"task": 0}, 0.5),
        planned_calls=(Call("add_task", {"title": "a"}, 0.7),),
    )
    pending = controller._pending()
    assert pending is not None
    assert pending["risk"] == "delete" and pending["targetId"] == 0 and pending["plannedCallsCount"] == 2


def test_todo_calibration_is_not_applied_to_table_app():
    todo_ctrl = _controller("todo")
    table_ctrl = _controller("table")
    crivo_cal = Path(todo_ctrl._models["crivo"].calibration)
    assert todo_ctrl._calibration_matches_app(crivo_cal) is True
    assert table_ctrl._calibration_matches_app(crivo_cal) is False


def test_set_options_reasoning_wraps_the_agent_without_reloading_the_model(monkeypatch):
    controller = _controller()
    base = controller._base_agent
    calls = []
    monkeypatch.setattr(ui_app, "build_backend", lambda *args: calls.append(args))
    on = controller.set_options(reasoning=True)
    assert on["ok"] and on["options"] == {"reasoning": True, "knownCases": False, "knownCasesAvailable": True}
    assert isinstance(controller._agent, ReasoningAgent) and controller._agent.agent is base
    assert controller._agent.known_cases is None
    off = controller.set_options(reasoning=False)
    assert off["options"]["reasoning"] is False and controller._agent is base
    assert calls == []


@pytest.mark.parametrize("app_name", ["todo", "table"])
def test_set_options_known_cases_loads_the_bundled_store_and_implies_reasoning(app_name):
    controller = _controller(app_name)
    on = controller.set_options(known_cases=True)
    assert on["options"]["reasoning"] is True and on["options"]["knownCases"] is True
    store = controller._agent.known_cases
    assert store.path == ui_app.bundled_known_cases(app_name) and store.fuzzy
    off = controller.set_options(reasoning=False)
    assert off["options"]["reasoning"] is False and off["options"]["knownCases"] is False
    assert controller._agent is controller._base_agent
    assert controller.set_options(known_cases=True) and controller._agent.known_cases is store  # cached


def test_set_options_refuses_known_cases_without_a_file(monkeypatch):
    monkeypatch.setattr(ui_app, "bundled_known_cases", lambda app_name: None)
    controller = _controller()
    refused = controller.set_options(known_cases=True)
    assert refused == {"ok": False, "error": "No known-cases file is available for this app."}
    assert controller.get_bootstrap()["options"]["knownCasesAvailable"] is False


def test_missing_known_cases_file_and_contradictory_options_are_rejected(tmp_path):
    with pytest.raises(ValueError, match="known-cases file not found"):
        _controller(known_cases_file=tmp_path / "missing.json")
    controller = _controller()
    contradictory = controller.set_options(reasoning=False, known_cases=True)
    assert contradictory["ok"] is False and "reasoning" in contradictory["error"].lower()


def test_ui_server_post_options_updates_bootstrap_and_telemetry():
    server, url = ui_app.start_ui_server(UI_DIR, _controller())
    try:
        body = json.dumps({"reasoning": None, "knownCases": True}).encode()
        request = urllib.request.Request(url + "api/options", data=body, method="POST",
                                         headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(request) as response:
            assert json.load(response)["options"]["knownCases"] is True
        with urllib.request.urlopen(url + "api/bootstrap") as response:
            assert json.load(response)["options"]["reasoning"] is True
        with urllib.request.urlopen(url + "api/telemetry") as response:
            assert json.load(response)["telemetry"]["options"]["knownCases"] is True
    finally:
        server.shutdown()
        server.server_close()
