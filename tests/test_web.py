import pytest

pytest.importorskip("gradio")

import gradio as gr

from musdk.apps import table, todo
from musdk.backends.lexical import LexicalBackend
from musdk.contract.registry import AppSpec, get_app
from musdk.runtime import chat, web
from musdk.runtime.agent import Agent
from musdk.runtime.session_store import SessionStoreError, save_session


def test_load_backend_falls_back_to_lexical_when_model_is_absent(tmp_path, monkeypatch):
    monkeypatch.setattr(web, "MODEL_DIR", tmp_path / "missing")

    backend = web.load_backend()

    assert isinstance(backend, LexicalBackend)


def test_state_rows_matches_starting_state():
    assert web.state_rows(todo.STARTING_STATE) == [
        ["buy milk", "2027-01-04", "no"],
        ["call the dentist", "2027-01-05", "no"],
        ["pay rent", "", "yes"],
        ["book a haircut", "", "no"],
    ]


def test_state_rows_reads_table_state():
    assert web.state_rows(table.STARTING_STATE) == [
        ["Ada", "engineer", "Paris"],
        ["Ben", "designer", "Lyon"],
        ["Cleo", "manager", "Nice"],
    ]


def test_task_rows_is_the_old_name_for_state_rows():
    assert web.task_rows is web.state_rows


def test_build_constructs_blocks_offline():
    page = web.build(Agent(todo.APP, LexicalBackend()))

    assert isinstance(page, gr.Blocks)


def test_build_constructs_blocks_for_table():
    page = web.build(Agent(table.APP, LexicalBackend()))

    assert isinstance(page, gr.Blocks)


def test_build_loads_saved_session_file_on_startup(tmp_path):
    path = tmp_path / "session.json"
    state = todo.run(todo.STARTING_STATE, "add_task", {"title": "from disk"})
    save_session(path, chat.Session(state), "todo")

    page = web.build(Agent(todo.APP, LexicalBackend()), path)

    assert isinstance(page, gr.Blocks)


def test_build_rejects_corrupt_session_file(tmp_path):
    path = tmp_path / "session.json"
    path.write_text("not json", encoding="utf-8")

    with pytest.raises(SessionStoreError, match="not valid JSON"):
        web.build(Agent(todo.APP, LexicalBackend()), path)


def _shared_app_specs():
    """Two specs over one App, with different views and names."""
    first = AppSpec("shared-a", todo.APP, todo.STARTING_STATE, todo.TOOLS_BY_NAME,
                    todo.state_from_snapshot, view_hook=lambda state: (["A"], [["from a"]]))
    second = AppSpec("shared-b", todo.APP, todo.STARTING_STATE, todo.TOOLS_BY_NAME,
                     todo.state_from_snapshot, view_hook=lambda state: (["B"], [["from b"]]))
    return first, second


def _state_block(page):
    return next(block for block in page.blocks.values() if isinstance(block, gr.State))


def test_spec_for_prefers_the_explicit_spec_over_identity_matching():
    first, second = _shared_app_specs()
    agent = Agent(todo.APP, LexicalBackend())

    assert web._spec_for(agent, second) is second
    assert web._spec_for(agent, first) is first


def test_spec_for_uses_the_spec_prepare_agent_recorded(monkeypatch):
    monkeypatch.setattr(web, "load_backend", lambda name, model_path=None: LexicalBackend())

    for options in (web.WebOptions("lexical", app="table"), web.WebOptions("lexical", search=True)):
        agent = web.prepare_agent(options)
        assert web._spec_for(agent) is get_app(options.app)


def test_spec_for_rejects_an_app_two_specs_share(monkeypatch):
    first, second = _shared_app_specs()
    monkeypatch.setattr(web, "_registered_specs", lambda: [first, second])

    with pytest.raises(ValueError, match="share one App"):
        web._spec_for(Agent(todo.APP, LexicalBackend()))


def test_spec_for_rejects_an_unregistered_app(monkeypatch):
    monkeypatch.setattr(web, "_registered_specs", list)

    with pytest.raises(ValueError, match="no starting state"):
        web._spec_for(Agent(todo.APP, LexicalBackend()))


def test_state_rows_uses_the_given_spec_when_two_specs_share_a_state_type(monkeypatch):
    first, second = _shared_app_specs()
    monkeypatch.setattr(web, "_registered_specs", lambda: [first, second])

    assert web.state_rows(todo.STARTING_STATE, second) == [["from b"]]
    with pytest.raises(ValueError, match="share state type"):
        web.state_rows(todo.STARTING_STATE)


def test_state_rows_rejects_a_state_no_app_owns():
    with pytest.raises(ValueError, match="no registered app has state type"):
        web.state_rows(object())


def test_build_shows_the_rows_of_the_selected_spec():
    _first, second = _shared_app_specs()

    page = web.build(Agent(todo.APP, LexicalBackend()), app_spec=second)

    frames = [block for block in page.blocks.values() if isinstance(block, gr.Dataframe)]
    assert [frame.headers for frame in frames] == [["B"]]
    assert frames[0].value["data"] == [["from b"]]


def test_build_state_is_loaded_fresh_for_each_session(tmp_path):
    path = tmp_path / "session.json"
    page = web.build(Agent(todo.APP, LexicalBackend()), path)
    factory = _state_block(page).value
    assert callable(factory)
    assert factory() == chat.Session(todo.STARTING_STATE)

    state = todo.run(todo.STARTING_STATE, "add_task", {"title": "later"})
    save_session(path, chat.Session(state), "todo")

    assert factory() == chat.Session(state)
    assert factory() is not factory()


def test_build_registers_a_load_event_that_refreshes_the_page():
    page = web.build(Agent(todo.APP, LexicalBackend()))

    assert any(dep.targets and dep.targets[0][1] == "load" for dep in page.fns.values())
