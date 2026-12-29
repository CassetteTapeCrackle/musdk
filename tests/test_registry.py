"""Backend registry specs, lazy imports and constructor forwarding on fake classes."""

import sys
import types
from pathlib import Path

import pytest

from musdk.backends import crivo, decision_kai, gliner2, laya, qwen, tiny_jev
from musdk.backends.lexical import LexicalBackend
from musdk.backends.registry import BACKEND_NAMES, build_backend


def test_build_backend_lexical():
    backend = build_backend("lexical")
    assert isinstance(backend, LexicalBackend)


def test_build_backend_forwards_model_path_device_and_dtype(monkeypatch):
    seen = {}

    class FakeQwen:
        def __init__(self, **kwargs):
            seen.update(kwargs)

    monkeypatch.setattr(qwen, "QwenBackend", FakeQwen)

    backend = build_backend("qwen:Qwen/Qwen3-0.6B", device="cuda", dtype="float16")

    assert isinstance(backend, FakeQwen)
    assert seen == {"model_id": "Qwen/Qwen3-0.6B", "device": "cuda", "dtype": "float16"}


@pytest.mark.parametrize(("name", "module", "class_name", "expected_extra"), [
    ("crivo", crivo, "CrivoBackend", {"model_path_or_id": "tardellirs/crivo-17m", "device": "cpu"}),
    ("laya", laya, "LayaBackend", {"model_id": "checkpoint/laya", "agent": object()}),
    ("gliner2", gliner2, "GLiNER2Backend", {"model_id": "fastino/GLiNER2.5-Decide"}),
    ("tiny-jev", tiny_jev, "TinyJev", {"model_id": "lostargon/Tiny-Jev"}),
    ("decision-kai", decision_kai, "DecisionKai", {"model_id": "vllm-sr/Decision-2.0-Kai-0.6B"}),
])
def test_build_backend_routes_spec_path_to_each_backend(name, module, class_name, expected_extra,
                                                        monkeypatch):
    seen = {}

    class FakeBackend:
        def __init__(self, **kwargs):
            seen.update(kwargs)

    monkeypatch.setattr(module, class_name, FakeBackend)
    path = expected_extra.get("model_path_or_id") or expected_extra["model_id"]
    kwargs = {key: value for key, value in expected_extra.items() if key not in ("model_path_or_id", "model_id")}
    if name == "crivo":
        kwargs["device"] = expected_extra["device"]

    backend = build_backend(name, path, **kwargs)

    assert isinstance(backend, FakeBackend)
    assert seen == expected_extra


def test_build_backend_bekko_requires_a_directory_path():
    with pytest.raises(ValueError, match="bekko backend requires"):
        build_backend("bekko")


def test_build_backend_bekko_passes_path_and_kwargs(monkeypatch):
    seen = {}

    class FakeBekko:
        def __init__(self, model_dir: Path, **kwargs):
            seen["model_dir"] = model_dir
            seen["kwargs"] = kwargs

    fake_module = types.ModuleType("musdk.backends.bekko_onnx")
    fake_module.BekkoOnnx = FakeBekko
    monkeypatch.setitem(sys.modules, "musdk.backends.bekko_onnx", fake_module)

    backend = build_backend("bekko", "/models/bekko", threads=2)

    assert isinstance(backend, FakeBekko)
    assert seen == {"model_dir": Path("/models/bekko"), "kwargs": {"threads": 2}}


def test_build_backend_rejects_conflicting_paths_bad_specs_and_lexical_path():
    with pytest.raises(ValueError, match="both in spec"):
        build_backend("qwen:a/model", "b/model")
    with pytest.raises(ValueError, match="missing a backend name"):
        build_backend(":path")
    with pytest.raises(ValueError, match="empty path"):
        build_backend("qwen:")
    with pytest.raises(ValueError, match="takes no model path"):
        build_backend("lexical", "somewhere")


def test_build_backend_unknown_name_lists_supported_names():
    with pytest.raises(ValueError, match="unknown backend 'nope'") as excinfo:
        build_backend("nope")
    for name in BACKEND_NAMES:
        assert name in str(excinfo.value)
