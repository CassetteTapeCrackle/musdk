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
    known = tmp_path / "known.json"
    known.write_text("{}", encoding="utf-8")

    options = web.choose_web_options([
        "--backend", "bekko", "--model", "models/bekko",
        "--calibration", "calibration.json", "--reasoning", "--known-cases", str(known),
    ], tmp_path)

    assert options == web.WebOptions(
        "bekko", "models/bekko", Path("calibration.json"), True, known)


def test_choose_web_options_parses_search_and_fuzzy_known_cases(tmp_path):
    (tmp_path / "manifest.json").write_text("{}", encoding="utf-8")
    known = tmp_path / "known.json"
    known.write_text("{}", encoding="utf-8")

    options = web.choose_web_options([
        "--backend", "bekko", "--known-cases", str(known),
        "--search", "--fuzzy-known-cases",
    ], tmp_path)

    assert options == web.WebOptions(
        "bekko", None, None, False, known, True, True)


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


def test_choose_web_options_host_and_port_default_to_local_and_gradio_port(tmp_path):
    options = web.choose_web_options(["--lexical"], tmp_path)

    assert (options.host, options.port) == ("127.0.0.1", None)
    assert web.launch_kwargs(options) == {"server_name": "127.0.0.1"}


def test_choose_web_options_parses_host_and_port(tmp_path):
    options = web.choose_web_options(["--lexical", "--host", "0.0.0.0", "--port", "8080"], tmp_path)

    assert (options.host, options.port) == ("0.0.0.0", 8080)
    assert web.launch_kwargs(options) == {"server_name": "0.0.0.0", "server_port": 8080}


@pytest.mark.parametrize("port", ["0", "65536", "-1", "abc"])
def test_choose_web_options_rejects_a_bad_port(tmp_path, port):
    with pytest.raises(SystemExit):
        web.choose_web_options(["--lexical", "--port", port], tmp_path)


def test_known_cases_without_reasoning_or_search_is_an_error(tmp_path, capsys):
    known = tmp_path / "known.json"
    known.write_text("{}", encoding="utf-8")

    with pytest.raises(SystemExit):
        web.choose_web_options(["--lexical", "--known-cases", str(known)], tmp_path)

    assert "--known-cases only works with --reasoning or --search" in capsys.readouterr().err


@pytest.mark.parametrize("flag", ["--reasoning", "--search"])
def test_known_cases_is_accepted_with_reasoning_or_search(tmp_path, flag):
    known = tmp_path / "known.json"
    known.write_text("{}", encoding="utf-8")

    options = web.choose_web_options(["--lexical", flag, "--known-cases", str(known)], tmp_path)

    assert options.known_cases == known


def test_missing_known_cases_file_is_an_error_before_the_agent_is_built(tmp_path, capsys):
    missing = tmp_path / "missing.json"

    with pytest.raises(SystemExit):
        web.choose_web_options(["--lexical", "--reasoning", "--known-cases", str(missing)], tmp_path)

    assert f"--known-cases file not found: {missing}" in capsys.readouterr().err


def test_persist_chat_session_passes_the_spec_to_save_session(tmp_path, monkeypatch):
    calls = []
    monkeypatch.setattr(web, "save_session", lambda *args, **kwargs: calls.append((args, kwargs)))
    spec = get_app("table")
    session = chat.Session(table.STARTING_STATE)
    path = tmp_path / "session.json"

    web.persist_chat_session(path, session, "table", spec)

    assert calls == [((path, session, "table"), {"app_spec": spec})]


def test_prepare_agent_records_the_selected_spec(monkeypatch):
    monkeypatch.setattr(web, "load_backend", lambda name, model_path=None: LexicalBackend())

    plain = web.prepare_agent(web.WebOptions("lexical", app="table"))
    reasoning = web.prepare_agent(web.WebOptions("lexical", app="table", reasoning=True))

    assert plain.app_spec is get_app("table")
    assert reasoning.app_spec is get_app("table")
