import math

import numpy as np
import pytest

pytest.importorskip("onnxruntime")
pytest.importorskip("tokenizers")

from musdk.backends.crivo_onnx import CrivoOnnxBackend, encode_question, option_texts, render
from musdk.backends.registry import BACKEND_NAMES, build_backend


class FakeTok:
    cls_token_id = 2
    sep_token_id = 3
    opt_id = 4

    def encode(self, text):
        return [10 + (ord(ch) % 10) for ch in text]


class FakeSession:
    def __init__(self, logits):
        self.logits = logits
        self.feeds = []

    def run(self, outputs, feeds):
        self.feeds.append(feeds)
        k = len(feeds["opt_positions"][0])
        return [np.array([self.logits[:k]], dtype=np.float32)]


def test_render_sorts_json_and_strips_strings():
    assert render({"b": 1, "a": 2}) == '{"a":2,"b":1}'
    assert render("  hello  ") == "hello"
    assert render(None) == ""


def test_crivo_option_texts_match_model_format():
    assert option_texts("noul", None) == ["No.", "Yes."]
    assert option_texts("choice", {"add": "add", "delete": "delete"}) == ["add", "delete"]
    assert option_texts("noul", {"false": "no way", "true": "yes way"}) == [
        "false: no way", "true: yes way"]


def test_encode_question_layout_and_types():
    tok = FakeTok()
    ids, positions, qtype = encode_question(
        tok, {"request": "delete rent"}, "Which tool?", ["add", "delete"], "choice")
    assert ids[0] == tok.cls_token_id
    assert ids.count(tok.sep_token_id) == 2
    assert positions == sorted(positions)
    assert all(ids[p] == tok.opt_id for p in positions)
    assert qtype == 1
    ids, positions, qtype = encode_question(tok, {"request": "x"}, "Can it?", ["no", "yes"], "noul")
    assert qtype == 0 and len(positions) == 2


def backend_with_fake(logits):
    backend = object.__new__(CrivoOnnxBackend)
    backend.name = "crivo-onnx:test"
    backend.tok = FakeTok()
    backend.session = FakeSession(logits)
    return backend, backend.session


def test_choice_probabilities_from_logits():
    backend, session = backend_with_fake([0.0, math.log(3.0)])
    decision = backend._choice({"request": "x"}, "Which?", ["a", "b"], "choice")
    assert decision.probs == pytest.approx([0.25, 0.75])
    assert session.feeds[0]["qtype"].tolist() == [1]
    assert session.feeds[0]["opt_mask"].tolist() == [[True, True]]


def test_noul_returns_no_then_yes():
    backend, session = backend_with_fake([0.0, math.log(3.0)])
    decision = backend._choice({"request": "x"}, "Can it?", ["no", "yes"], "noul")
    assert decision.probs == pytest.approx([0.25, 0.75])
    assert session.feeds[0]["qtype"].tolist() == [0]


def test_registry_advertises_crivo_onnx_and_requires_path():
    assert "crivo-onnx" in BACKEND_NAMES
    with pytest.raises(ValueError, match="requires a path"):
        build_backend("crivo-onnx")


def test_extreme_logits_never_return_exact_zero_probabilities():
    backend, _ = backend_with_fake([0.0, 200.0])
    decision = backend._choice({"request": "x"}, "Which?", ["a", "b"], "choice")
    assert min(decision.probs) > 0.0
    assert sum(decision.probs) == pytest.approx(1.0)
    noul = backend._choice({"request": "x"}, "Can it?", ["no", "yes"], "noul")
    assert min(noul.probs) > 0.0
    assert sum(noul.probs) == pytest.approx(1.0)


def test_encode_question_over_limit_raises_descriptive_error():
    with pytest.raises(ValueError, match="above the model limit of 20 tokens"):
        encode_question(FakeTok(), {"request": "x" * 50}, "Which?", ["a", "b"], "choice", max_length=20)


def test_backend_limit_is_min_of_max_length_and_max_position_embeddings(tmp_path, monkeypatch):
    import musdk.backends.crivo_onnx as module

    (tmp_path / "model.onnx").write_bytes(b"")
    (tmp_path / "config.json").write_text('{"max_position_embeddings": 7999}')
    monkeypatch.setattr(module, "_Tok", lambda *args: FakeTok())
    monkeypatch.setattr(module.ort, "InferenceSession", lambda *args, **kwargs: object())
    assert CrivoOnnxBackend(tmp_path).max_length == 7999
    assert CrivoOnnxBackend(tmp_path, max_length=512).max_length == 512
    (tmp_path / "config.json").write_text("{}")
    assert CrivoOnnxBackend(tmp_path).max_length == module.MAX_LENGTH


def test_backend_rejects_state_beyond_position_limit():
    backend, _ = backend_with_fake([0.0, 0.0])
    backend.max_length = 40
    with pytest.raises(ValueError, match="above the model limit of 40"):
        backend._choice({"request": "x" * 100}, "Which?", ["a", "b"], "choice")
