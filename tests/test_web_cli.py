"""Web CLI selection tests that run without gradio installed."""

import json
from pathlib import Path

import pytest

from musdk.apps import table, todo
from musdk.backends.lexical import LexicalBackend
from musdk.contract.registry import get_app
from musdk.eval.calibration import CalibratedBackend
from musdk.runtime import chat, web
from musdk.runtime.agent import Agent
from musdk.runtime.reasoning import ReasoningAgent
from musdk.runtime.session_store import load_session, save_session


def test_choose_backend_request_lexical_flag(tmp_path):
    assert web.choose_backend_request(["--lexical"], tmp_path) == ("lexical", None)


def test_choose_backend_request_falls_back_to_bekko_when_manifest_exists(tmp_path):
    (tmp_path / "manifest.json").write_text("{}", encoding="utf-8")
    assert web.choose_backend_request([], tmp_path) == ("bekko", str(tmp_path))


def test_choose_backend_request_falls_back_to_lexical_without_manifest(tmp_path):
    assert web.choose_backend_request([], tmp_path) == ("lexical", None)


def test_choose_backend_request_accepts_backend_and_model(tmp_path):
    (tmp_path / "manifest.json").write_text("{}", encoding="utf-8")
    assert web.choose_backend_request(
        ["--backend", "qwen", "--model", "Qwen/Qwen3-0.6B"], tmp_path
    ) == ("qwen", "Qwen/Qwen3-0.6B")


def test_choose_backend_request_custom_model_with_default_bekko(tmp_path):
    (tmp_path / "manifest.json").write_text("{}", encoding="utf-8")
    assert web.choose_backend_request(
        ["--model", "models/other-bekko"], tmp_path
    ) == ("bekko", "models/other-bekko")


def test_choose_backend_request_rejects_conflicting_lexical_and_backend(tmp_path):
    with pytest.raises(SystemExit):
        web.choose_backend_request(["--lexical", "--backend", "qwen"], tmp_path)


def test_choose_backend_request_model_without_backend_when_bekko_absent(tmp_path):
    with pytest.raises(SystemExit):
        web.choose_backend_request(["--model", "somewhere"], tmp_path)


def test_choose_web_options_parses_calibration_reasoning_and_known_cases(tmp_path):
    (tmp_path / "manifest.json").write_text("{}", encoding="utf-8")

    options = web.choose_web_options([
        "--backend", "bekko", "--model", "models/bekko",
        "--calibration", "calibration.json", "--reasoning", "--known-cases", "known.json",
    ], tmp_path)

    assert options == web.WebOptions(
        "bekko", "models/bekko", Path("calibration.json"), True, Path("known.json"))


def test_choose_web_options_parses_search_and_fuzzy_known_cases(tmp_path):
    (tmp_path / "manifest.json").write_text("{}", encoding="utf-8")

    options = web.choose_web_options([
        "--backend", "bekko", "--known-cases", "known.json",
        "--search", "--fuzzy-known-cases",
    ], tmp_path)

    assert options == web.WebOptions(
        "bekko", None, None, False, Path("known.json"), True, True)


def test_choose_web_options_parses_app_choice(tmp_path):
    assert web.choose_web_options(["--lexical"], tmp_path).app == "todo"
    options = web.choose_web_options(["--lexical", "--app", "table"], tmp_path)
    assert options.app == "table"
    with pytest.raises(SystemExit):
        web.choose_web_options(["--lexical", "--app", "calendar"], tmp_path)


def test_choose_web_options_parses_session_file(tmp_path):
    assert web.choose_web_options(["--lexical"], tmp_path).session_file is None
    options = web.choose_web_options(["--lexical", "--session-file", "chat.json"], tmp_path)
    assert options.session_file == Path("chat.json")


def test_load_startup_session_uses_file_when_present_and_default_when_missing(tmp_path):
    spec = get_app("todo")
    path = tmp_path / "session.json"

    assert web.load_startup_session(spec, None) == chat.Session(spec.starting_state)
    assert web.load_startup_session(spec, path) == chat.Session(spec.starting_state)
    assert not path.exists()

    state = todo.run(todo.STARTING_STATE, "add_task", {"title": "saved"})
    session = chat.Session(state)
    save_session(path, session, "todo")
    assert web.load_startup_session(spec, path) == session


def test_persist_chat_session_writes_only_when_path_is_set(tmp_path):
    session = chat.Session(todo.STARTING_STATE)
    path = tmp_path / "session.json"

    web.persist_chat_session(None, session, "todo")
    assert not path.exists()
    web.persist_chat_session(path, session, "todo")
    assert load_session(path, get_app("todo")) == session


def test_prepare_agent_uses_selected_app(tmp_path, monkeypatch):
    monkeypatch.setattr(web, "load_backend", lambda name, model_path=None: LexicalBackend())
    plain = web.prepare_agent(web.WebOptions("lexical", app="table"))
    reasoning = web.prepare_agent(web.WebOptions(
        "lexical", reasoning=True, known_cases=tmp_path / "known.json", app="table"))

    assert isinstance(plain, Agent) and plain.app is table.APP
    assert isinstance(reasoning, ReasoningAgent) and reasoning.app is table.APP
    assert reasoning.agent.app is table.APP


def test_prepare_agent_wraps_search_and_fuzzy_known_cases(tmp_path, monkeypatch):
    monkeypatch.setattr(web, "load_backend", lambda name, model_path=None: LexicalBackend())
    options = web.WebOptions(
        "lexical", None, None, False, tmp_path / "known.json", True, True)

    agent = web.prepare_agent(options)

    assert isinstance(agent, ReasoningAgent)
    assert agent.search is True
    assert agent.known_cases is not None
    assert agent.known_cases.fuzzy is True


def test_prepare_agent_defaults_to_plain_agent_without_reasoning_flags(tmp_path, monkeypatch):
    monkeypatch.setattr(web, "load_backend", lambda name, model_path=None: LexicalBackend())
    options = web.WebOptions("lexical", None, None, False, tmp_path / "known.json", False, True)

    agent = web.prepare_agent(options)

    assert isinstance(agent, Agent)


def test_prepare_agent_wraps_calibration_and_reasoning(tmp_path, monkeypatch):
    calibration_path = tmp_path / "calibration.json"
    calibration_path.write_text(json.dumps({
        "temperatures": {"tool": 2.0},
        "thresholds": {"delete": 0.9},
    }), encoding="utf-8")
    monkeypatch.setattr(web, "load_backend", lambda name, model_path=None: LexicalBackend())
    options = web.WebOptions(
        "lexical", None, calibration_path, True, tmp_path / "known.json")

    agent = web.prepare_agent(options)

    assert isinstance(agent, ReasoningAgent)
    assert agent.app is todo.APP
    assert isinstance(agent.agent, Agent)
    assert isinstance(agent.agent.backend, CalibratedBackend)
    assert agent.agent.settings.act_at["delete"] == pytest.approx(0.9)
    assert agent.agent.settings.act_at["add"] == pytest.approx(0.5)
    assert agent.known_cases is not None
    assert agent.known_cases.path == tmp_path / "known.json"


def test_build_smoke_skips_when_gradio_is_absent():
    pytest.importorskip("gradio")

    page = web.build(Agent(todo.APP, LexicalBackend()))

    assert page is not None


def test_choose_web_options_parses_search_depth_and_width(tmp_path):
    (tmp_path / "manifest.json").write_text("{}", encoding="utf-8")
    options = web.choose_web_options([
        "--backend", "bekko", "--search", "--search-depth", "2", "--search-width", "4",
    ], tmp_path)
    assert (options.search_depth, options.search_width) == (2, 4)


def test_prepare_agent_wraps_search_depth_and_width(monkeypatch):
    monkeypatch.setattr(web, "load_backend", lambda name, model_path=None: LexicalBackend())
    agent = web.prepare_agent(web.WebOptions("lexical", search=True, search_depth=2, search_width=4))
    assert isinstance(agent, ReasoningAgent)
    assert (agent.search_depth, agent.search_width) == (2, 4)
