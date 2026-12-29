import math

import numpy as np
import pytest

pytest.importorskip("onnxruntime")
pytest.importorskip("tokenizers")

from musdk.backends.laya_onnx import LayaOnnxBackend, build_sequence, render_options
from musdk.backends.registry import BACKEND_NAMES, build_backend


class FakeTok:
    mask_token = "[MASK]"
    mask_token_id = 1
    cls_token_id = 2
    sep_token_id = 3

    def __call__(self, text, add_special_tokens=False):
        return {"input_ids": [10 + (ord(ch) % 20) for ch in text]}


class FakeSession:
    def __init__(self, logits):
        self.logits = logits
        self.feeds = []

    def run(self, outputs, feeds):
        self.feeds.append(feeds)
        k = len(feeds["marker_pos"][0])
        return [np.array([self.logits[:k]], dtype=np.float32), np.zeros((1, 2), dtype=np.float32)]


def backend_with_fake(logits: list[float]) -> tuple[LayaOnnxBackend, FakeSession]:
    backend = object.__new__(LayaOnnxBackend)
    backend.name = "laya-onnx:test"
    backend.tok = FakeTok()
    backend.session = FakeSession(logits)
    backend.max_len = 512
    backend.head_max_len = 192
    backend.temperature = [1.0, 1.0, 1.0]
    backend.temperature_by_options = {}
    return backend, backend.session


def test_render_options_choice_and_noul():
    assert render_options({"t": "choice", "crit": {"a": None, "b": "second"}}) == ["a", "b: second"]
    assert render_options({"t": "noul", "crit": None}) == [
        "false: no, the statement does not hold",
        "true: yes, the statement holds",
    ]


def test_build_sequence_marks_options_and_truncates_state():
    tok = FakeTok()
    q = {"t": "choice", "ins": "Pick one", "crit": {"alpha": None, "beta": None}}
    ids, markers = build_sequence(tok, {"request": "x" * 300}, q, max_len=90, head_max_len=64)
    assert ids[0] == tok.cls_token_id
    assert ids[-1] == tok.sep_token_id
    assert len(ids) <= 90
    assert len(markers) == 2 and markers == sorted(markers)
    assert all(ids[position] == tok.mask_token_id for position in markers)
    longer, longer_markers = build_sequence(tok, {"request": "x" * 300}, q, max_len=512, head_max_len=64)
    assert len(longer) > len(ids)
    assert longer_markers == markers


def test_choice_decoding_matches_laya_rounding_and_normalization():
    backend, session = backend_with_fake([0.0, 0.0, 0.0])
    decision = backend._choice({"request": "x"}, "Which?", ["a", "b", "c"], "choice")
    assert decision.probs == pytest.approx([1 / 3] * 3)
    feeds = session.feeds[0]
    assert feeds["marker_mask"].tolist() == [[True, True, True]]
    assert feeds["qtype"].tolist() == [0]


def test_noul_decoding_returns_yes_probability():
    backend, session = backend_with_fake([0.0, math.log(3.0)])
    decision = backend._choice({"request": "x"}, "Can it?", ["no", "yes"], "noul")
    assert decision.probs == pytest.approx([0.25, 0.75])
    assert session.feeds[0]["qtype"].tolist() == [2]


def test_registry_advertises_laya_onnx_and_requires_path():
    assert "laya-onnx" in BACKEND_NAMES
    with pytest.raises(ValueError, match="requires a path"):
        build_backend("laya-onnx")
