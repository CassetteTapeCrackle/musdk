"""Web CLI selection tests that run without gradio installed."""

import json
from pathlib import Path

import pytest

from musdk.apps import table, todo
from musdk.backends.lexical import LexicalBackend
from musdk.contract.registry import get_app
from musdk.eval.calibration import CalibratedBackend
from musdk.models import manifest
from musdk.resources import RESOURCE_DIRS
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
        "bekko", None, None, True, known, True, True)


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
        web.choose_web_options(["--lexical", "--no-reasoning", "--known-cases", str(known)], tmp_path)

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


LAYA = "laya-v2-pruned2-onnx-int8"


@pytest.fixture
def installed(tmp_path, monkeypatch):
    """Pretend the given manifest models are installed in a temporary cache."""
    cache = tmp_path / "cache"
    names: set[str] = set()
    monkeypatch.setenv("MUSDK_CACHE_DIR", str(cache))
    monkeypatch.setattr(manifest, "is_installed", lambda name, cache_dir=None: name in names)
    monkeypatch.setattr(web, "_onnxruntime_available", lambda: True)
    return cache / "models", names


def test_choose_web_options_accepts_positional_app_and_rejects_conflict(tmp_path, capsys):
    assert web.choose_web_options(["table", "--lexical"], tmp_path).app == "table"
    assert web.choose_web_options(["table", "--app", "table", "--lexical"], tmp_path).app == "table"
    with pytest.raises(SystemExit):
        web.choose_web_options(["table", "--app", "todo", "--lexical"], tmp_path)
    assert "table" in capsys.readouterr().err


def test_choose_web_options_reasoning_defaults_on_and_no_reasoning_disables_it(tmp_path, capsys):
    known = tmp_path / "known.json"
    known.write_text("{}", encoding="utf-8")

    assert web.choose_web_options(["--lexical"], tmp_path).reasoning is True
    assert web.choose_web_options(["--lexical", "--no-reasoning"], tmp_path).reasoning is False
    with pytest.raises(SystemExit):
        web.choose_web_options(["--lexical", "--no-reasoning", "--known-cases", str(known)], tmp_path)
    assert "--known-cases only works with --reasoning or --search" in capsys.readouterr().err
    options = web.choose_web_options(
        ["--lexical", "--no-reasoning", "--search", "--known-cases", str(known)], tmp_path)
    assert (options.reasoning, options.search, options.known_cases) == (False, True, known)


def test_choose_web_options_resolves_manifest_alias_and_auto_calibration(tmp_path, installed):
    cache, names = installed
    names.add(LAYA)

    options = web.choose_web_options(["--model", "laya"], tmp_path)
    assert options.backend_name == "laya-onnx"
    assert options.model_path == str(cache / LAYA)
    assert options.calibration == RESOURCE_DIRS["configs"] / "laya-v2.json"
    assert options.model_alias == "laya-v2"
    assert options.warnings == ()

    assert web.choose_web_options(["--model", "laya", "--no-calibration"], tmp_path).calibration is None

    other = web.choose_web_options(["table", "--model", "laya-v2"], tmp_path)
    assert other.calibration is None
    assert len(other.warnings) == 1 and "table" in other.warnings[0]


def test_choose_web_options_reports_a_model_that_is_not_installed(tmp_path, installed, capsys):
    with pytest.raises(SystemExit):
        web.choose_web_options(["--model", "laya"], tmp_path)
    assert "musdk models fetch laya-v2" in capsys.readouterr().err


def test_choose_web_options_auto_picks_installed_manifest_model_when_models_dir_set(tmp_path, installed):
    cache, names = installed
    names.add(LAYA)
    isolated = tmp_path / "isolated"
    isolated.mkdir()

    picked = web.choose_web_options([], isolated, models_dir=cache)
    assert (picked.backend_name, picked.model_path, picked.model_alias) == (
        "laya-onnx", str(cache / LAYA), "laya-v2")
    assert picked.calibration == RESOURCE_DIRS["configs"] / "laya-v2.json"
    assert web.choose_web_options(["--no-calibration"], isolated, models_dir=cache).calibration is None

    todo_only = web.choose_web_options(["table"], isolated, models_dir=cache)
    assert (todo_only.backend_name, todo_only.model_path) == ("lexical", None)

    assert web.choose_web_options([], isolated).backend_name == "lexical"
    (isolated / "manifest.json").write_text("{}", encoding="utf-8")
    assert web.choose_web_options([], isolated).backend_name == "bekko"
    assert web.choose_web_options([], isolated, models_dir=cache).backend_name == "laya-onnx"


def test_choose_web_options_skips_the_auto_pick_without_onnxruntime(tmp_path, installed, monkeypatch):
    cache, names = installed
    names.add(LAYA)
    monkeypatch.setattr(web, "_onnxruntime_available", lambda: False)

    assert web.choose_web_options([], tmp_path, models_dir=cache).backend_name == "lexical"


def test_choose_web_options_resolves_bundled_calibration_and_known_cases_names(tmp_path):
    options = web.choose_web_options(
        ["--lexical", "--calibration", "laya-v2", "--known-cases", "todo"], tmp_path)

    assert options.calibration == RESOURCE_DIRS["configs"] / "laya-v2.json"
    assert options.known_cases == RESOURCE_DIRS["examples"] / "known_cases" / "todo.json"


def test_format_startup_summary_reports_active_setup_and_lexical_tip(tmp_path):
    model = web.WebOptions(
        "laya-onnx", "/cache/laya", RESOURCE_DIRS["configs"] / "laya-v2.json", True,
        search=True, app="table", model_alias="laya-v2")
    text = web.format_startup_summary(model)
    assert "table" in text and "laya-v2" in text and "laya-onnx" in text
    assert "laya-v2.json" in text and "reasoning: on" in text and "search" in text
    assert "musdk models fetch" not in text

    fallback = web.format_startup_summary(web.choose_web_options(["--no-reasoning"], tmp_path))
    assert "lexical" in fallback and "calibration: none" in fallback and "reasoning: off" in fallback
    assert "musdk models fetch" in fallback


@pytest.mark.parametrize("flag", ["--known-cases", "--calibration", "--session-file"])
def test_choose_web_options_refuses_heldout_paths_before_probing(tmp_path, flag):
    with pytest.raises(ValueError, match="heldout"):
        web.choose_web_options(["--lexical", flag, str(tmp_path / "heldout" / "file.json")], tmp_path)
