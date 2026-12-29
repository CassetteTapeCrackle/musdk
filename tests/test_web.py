import pytest

pytest.importorskip("gradio")

import gradio as gr

from musdk.apps import table, todo
from musdk.backends.lexical import LexicalBackend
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
