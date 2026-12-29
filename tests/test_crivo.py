import importlib.util
import sys
from pathlib import Path

import pytest

from musdk.backends import crivo as crivo_module
from musdk.backends.crivo import CRIVO_REVISIONS, CrivoBackend, load_crivo, snapshot_dir

STATE = {"request": "delete the rent task"}
OPTIONS = ["add a task", "delete a task", "rename a task"]
REV_17M = CRIVO_REVISIONS["tardellirs/crivo-17m"]
REV_68M = CRIVO_REVISIONS["tardellirs/crivo-68m"]
MODEL_DIR = Path(__file__).parents[1] / "models" / "crivo-17m"
HAS_CRIVO_DEPS = all(importlib.util.find_spec(m) for m in ("torch", "transformers", "safetensors"))


class FakeCrivo:
    def __init__(self, choice=None, noul=0.3):
        self.choice_result = choice
        self.noul_value = noul
        self.calls = []

    def answer(self, state, questions):
        self.calls.append((state, questions))
        q = questions["q"]
        if q["type"] == "noul":
            if self.noul_value is None:
                return {"q": {"type": "noul"}}
            return {"q": {"type": "noul", "noul": self.noul_value}}
        if self.choice_result is not None:
            return self.choice_result
        probs = {"rename a task": 0.2, "delete a task": 0.7, "add a task": 0.1}
        return {"q": {"type": "choice", "choice": "delete a task",
                      "probabilities": {k: probs[k] for k in reversed(list(q["criteria"]))}}}


def test_choice_maps_probabilities_back_to_option_order():
    fake = FakeCrivo()
    decision = CrivoBackend(model=fake).choice(STATE, "Which tool?", OPTIONS)
    assert decision.probs == pytest.approx([0.1, 0.7, 0.2])
    assert decision.options == OPTIONS and decision.kind == "choice"
    state, questions = fake.calls[0]
    assert state == STATE
    assert questions == {"q": {
        "type": "choice", "instructions": "Which tool?",
        "criteria": {"add a task": "add a task", "delete a task": "delete a task",
                     "rename a task": "rename a task"},
    }}


def test_noul_returns_no_then_yes_from_scalar_probability():
    fake = FakeCrivo(noul=0.8)
    decision = CrivoBackend(model=fake).choice(STATE, "Is it a deletion?", ["no", "yes"], kind="noul")
    assert decision.probs == pytest.approx([0.2, 0.8])
    assert decision.kind == "noul"
    assert fake.calls[0][1] == {"q": {"type": "noul", "instructions": "Is it a deletion?"}}


def test_backend_noul_reads_probability_of_yes():
    assert CrivoBackend(model=FakeCrivo(noul=0.65)).noul(STATE, "Is it a deletion?") == pytest.approx(0.65)


def test_missing_option_probability_raises_clean_error():
    fake = FakeCrivo(choice={"q": {"type": "choice", "probabilities": {"add a task": 0.5}}})
    with pytest.raises(ValueError, match="missing probabilities"):
        CrivoBackend(model=fake, model_path_or_id="tardellirs/crivo-17m").choice(STATE, "q", OPTIONS)


def test_extra_option_probability_raises_clean_error():
    fake = FakeCrivo(choice={"q": {"type": "choice", "probabilities": {
        "add a task": 0.4, "delete a task": 0.4, "extra": 0.2,
    }}})
    with pytest.raises(ValueError, match="expected 2 choice probabilities, got 3"):
        CrivoBackend(model=fake).choice(STATE, "q", OPTIONS[:2])


def test_duplicate_options_raise_before_calling_the_model():
    fake = FakeCrivo()
    with pytest.raises(ValueError, match="duplicate options"):
        CrivoBackend(model=fake).choice(STATE, "q", ["same", "same"])
    assert fake.calls == []


def test_malformed_model_answer_raises_clean_error():
    with pytest.raises(TypeError, match="no 'q' result"):
        CrivoBackend(model=FakeCrivo(choice={"other": {}})).choice(STATE, "q", OPTIONS)
    with pytest.raises(TypeError, match="no probabilities"):
        CrivoBackend(model=FakeCrivo(choice={"q": {"type": "choice"}})).choice(STATE, "q", OPTIONS)
    with pytest.raises(ValueError, match="noul result has no probability"):
        CrivoBackend(model=FakeCrivo(noul=None)).noul(STATE, "q")


def test_constructor_loads_the_client_with_pinned_revision(monkeypatch):
    loaded = []

    def fake_loader(path_or_id, revision, device, max_length):
        loaded.append((path_or_id, revision, device, max_length))
        return FakeCrivo(noul=0.4)

    monkeypatch.setattr(crivo_module, "load_crivo", fake_loader)
    backend_17m = CrivoBackend("tardellirs/crivo-17m")
    backend_68m = CrivoBackend("tardellirs/crivo-68m", device="cpu", max_length=8192)
    assert loaded == [
        ("tardellirs/crivo-17m", REV_17M, None, 32768),
        ("tardellirs/crivo-68m", REV_68M, "cpu", 8192),
    ]
    assert backend_17m.name == f"crivo:tardellirs/crivo-17m@{REV_17M}"
    assert backend_68m.name == f"crivo:tardellirs/crivo-68m@{REV_68M}"
    assert backend_17m.noul(STATE, "q") == pytest.approx(0.4)


def test_explicit_revision_overrides_pin(monkeypatch):
    loaded = []

    def fake_loader(path_or_id, revision, device, max_length):
        loaded.append((path_or_id, revision))
        return FakeCrivo()

    monkeypatch.setattr(crivo_module, "load_crivo", fake_loader)
    backend = CrivoBackend("tardellirs/crivo-17m", revision="custom-rev")
    assert loaded == [("tardellirs/crivo-17m", "custom-rev")]
    assert backend.name == "crivo:tardellirs/crivo-17m@custom-rev"


def test_local_snapshot_directory_skips_download_and_inference_uses_injected_model(
        tmp_path, monkeypatch):
    monkeypatch.setitem(sys.modules, "huggingface_hub", None)
    assert snapshot_dir(tmp_path, REV_17M) == tmp_path
    backend = CrivoBackend(model=FakeCrivo(noul=0.25))
    assert backend.noul(STATE, "q") == pytest.approx(0.25)


def test_repo_id_downloads_the_requested_revision(tmp_path, monkeypatch):
    calls = []

    class FakeHub:
        @staticmethod
        def snapshot_download(repo, revision=None):
            calls.append((repo, revision))
            snapshot = tmp_path / "snapshot"
            snapshot.mkdir()
            return str(snapshot)

    monkeypatch.setitem(sys.modules, "huggingface_hub", FakeHub)
    assert snapshot_dir("tardellirs/crivo-17m", REV_17M) == tmp_path / "snapshot"
    assert calls == [("tardellirs/crivo-17m", REV_17M)]


def test_load_crivo_brings_snapshot_and_sibling_model_onto_path(tmp_path, monkeypatch):
    (tmp_path / "model.py").write_text("VALUE = 'sibling'\n")
    (tmp_path / "crivo.py").write_text(
        "from model import VALUE\n"
        "class Crivo:\n"
        "    def __init__(self, path, device=None, max_length=32768):\n"
        "        self.path, self.device, self.max_length, self.value = path, device, max_length, VALUE\n"
    )
    monkeypatch.setattr(sys, "path", list(sys.path))
    monkeypatch.delitem(sys.modules, "crivo", raising=False)
    monkeypatch.delitem(sys.modules, "model", raising=False)
    monkeypatch.setitem(sys.modules, "huggingface_hub", None)
    client = load_crivo(tmp_path, device="cpu", max_length=8192)
    assert client.path == tmp_path and client.device == "cpu" and client.max_length == 8192
    assert client.value == "sibling"
    assert sys.path[0] == str(tmp_path)


@pytest.mark.skipif(not HAS_CRIVO_DEPS, reason="needs torch, transformers and safetensors")
@pytest.mark.skipif(not MODEL_DIR.is_dir(), reason="place the crivo-17m snapshot in models/crivo-17m first")
def test_17m_model_picks_the_delete_tool():
    decision = CrivoBackend(MODEL_DIR).choice(
        STATE, "Which tool?", ["add a task", "delete a task", "rename a task"])
    assert decision.choice == "delete a task" and decision.confidence > 0.5
