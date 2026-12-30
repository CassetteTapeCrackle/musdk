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


# App registry: plugin loading, live names and spec resolution.

import importlib.metadata
import warnings
from dataclasses import replace
from types import SimpleNamespace

from musdk.apps import table
from musdk.contract import PluginLoadError as ExportedPluginLoadError
from musdk.contract import registry as app_registry
from musdk.contract.registry import AppSpec, PluginLoadError, app_names, register_app, resolve_app
from musdk.contract.schema import App


@pytest.fixture
def isolated_apps(monkeypatch):
    """A private copy of the app registry, so plugin tests leave no app behind."""
    monkeypatch.setattr(app_registry, "APPS_BY_NAME", dict(app_registry.APPS_BY_NAME))
    monkeypatch.setattr(app_registry, "APP_NAMES", app_registry.APP_NAMES)
    monkeypatch.delenv("MUSDK_APPS", raising=False)
    monkeypatch.setattr(importlib.metadata, "entry_points", lambda group: [])


def _spec(name: str) -> AppSpec:
    app = App(name, "a test app", table.TOOLS, table.run, table.TableState.snapshot, table.APP.item_options)
    return AppSpec(name, app, table.STARTING_STATE, table.TOOLS_BY_NAME, table.state_from_snapshot)


def _entry_point(name: str, loaded, dist_name: str | None = "demo-dist"):
    def load():
        if isinstance(loaded, Exception):
            raise loaded
        return loaded

    dist = None if dist_name is None else SimpleNamespace(name=dist_name)
    return SimpleNamespace(name=name, value=f"{name}_pkg:thing", dist=dist, load=load)


def _write_module(tmp_path, monkeypatch, name: str, body: str) -> None:
    (tmp_path / f"{name}.py").write_text(body, encoding="utf-8")
    monkeypatch.syspath_prepend(str(tmp_path))
    monkeypatch.delitem(sys.modules, name, raising=False)


def test_plugin_load_error_is_one_class_for_apps_and_backends():
    from musdk.backends import registry as backend_registry

    assert PluginLoadError is ExportedPluginLoadError
    assert backend_registry.PluginLoadError is PluginLoadError
    assert issubclass(PluginLoadError, RuntimeError)


def test_app_names_is_live_and_app_names_constant_stays_updated(isolated_apps):
    before = app_names()
    register_app(_spec("live-one"))
    assert app_names() == (*before, "live-one")
    assert app_registry.APP_NAMES == app_names()
    assert isinstance(app_names(), tuple)


def test_unknown_app_error_lists_live_names(isolated_apps):
    register_app(_spec("live-two"))
    with pytest.raises(ValueError, match="live-two"):
        app_registry.get_app("nope")


def test_broken_musdk_apps_module_raises_plugin_load_error_naming_source_and_module(
        isolated_apps, monkeypatch, tmp_path):
    _write_module(tmp_path, monkeypatch, "broken_app_plugin", "raise KeyError('boom')\n")
    monkeypatch.setenv("MUSDK_APPS", "broken_app_plugin")
    with pytest.raises(PluginLoadError, match="MUSDK_APPS") as excinfo:
        app_registry._load_plugins()
    assert "broken_app_plugin" in str(excinfo.value)
    assert "KeyError" in str(excinfo.value)
    assert isinstance(excinfo.value.__cause__, KeyError)


def test_missing_musdk_apps_module_raises_plugin_load_error(isolated_apps, monkeypatch):
    monkeypatch.setenv("MUSDK_APPS", "no_such_app_plugin_module")
    with pytest.raises(PluginLoadError, match="no_such_app_plugin_module") as excinfo:
        app_registry._load_plugins()
    assert isinstance(excinfo.value.__cause__, ModuleNotFoundError)


def test_entry_point_failure_names_entry_point_and_distribution(isolated_apps, monkeypatch):
    broken = _entry_point("sheet-plugin", ImportError("missing dependency"), dist_name="sheet-dist")
    monkeypatch.setattr(importlib.metadata, "entry_points", lambda group: [broken])
    with pytest.raises(PluginLoadError) as excinfo:
        app_registry._load_plugins()
    message = str(excinfo.value)
    assert "sheet-plugin" in message and "sheet-dist" in message and "musdk.apps" in message
    assert "missing dependency" in message
    assert isinstance(excinfo.value.__cause__, ImportError)


def test_duplicate_app_registered_by_a_plugin_is_a_plugin_load_error(isolated_apps, monkeypatch):
    register_app(_spec("taken"))
    clash = _entry_point("clash", _spec("taken"))
    clash.load = lambda: (_ for _ in ()).throw(ValueError("an app named 'taken' is already registered"))
    monkeypatch.setattr(importlib.metadata, "entry_points", lambda group: [clash])
    with pytest.raises(PluginLoadError, match="already registered"):
        app_registry._load_plugins()


def test_duplicate_register_app_still_raises_value_error(isolated_apps):
    register_app(_spec("twice"))
    register_app(app_registry.APPS_BY_NAME["twice"])
    with pytest.raises(ValueError, match="already registered"):
        register_app(replace(_spec("twice"), starting_state=None))


def test_entry_point_that_is_an_app_spec_is_registered(isolated_apps, monkeypatch):
    spec = _spec("from-instance")
    monkeypatch.setattr(importlib.metadata, "entry_points", lambda group: [_entry_point("inst", spec)])
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        app_registry._load_plugins()
    assert app_registry.get_app("from-instance") is spec
    assert "from-instance" in app_names()


def test_entry_point_callable_returning_an_app_spec_is_registered(isolated_apps, monkeypatch):
    spec = _spec("from-callable")
    monkeypatch.setattr(importlib.metadata, "entry_points",
                        lambda group: [_entry_point("call", lambda: spec)])
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        app_registry._load_plugins()
    assert app_registry.get_app("from-callable") is spec


def test_entry_point_callable_that_registers_itself_is_quiet(isolated_apps, monkeypatch):
    monkeypatch.setattr(importlib.metadata, "entry_points",
                        lambda group: [_entry_point("self", lambda: register_app(_spec("self-registered")))])
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        app_registry._load_plugins()
    assert "self-registered" in app_names()


def test_entry_point_callable_returning_something_else_warns_and_registers_nothing(isolated_apps, monkeypatch):
    before = app_names()
    monkeypatch.setattr(importlib.metadata, "entry_points",
                        lambda group: [_entry_point("odd", lambda: {"not": "a spec"})])
    with pytest.warns(UserWarning, match=r"'odd'.*registered no new app.*returned dict"):
        app_registry._load_plugins()
    assert app_names() == before


def test_musdk_apps_module_that_registers_no_app_warns(isolated_apps, monkeypatch, tmp_path):
    _write_module(tmp_path, monkeypatch, "quiet_app_plugin", "VALUE = 1\n")
    monkeypatch.setenv("MUSDK_APPS", "quiet_app_plugin")
    with pytest.warns(UserWarning, match=r"quiet_app_plugin.*MUSDK_APPS.*registered no new app"):
        app_registry._load_plugins()


def test_musdk_apps_module_that_registers_an_app_is_quiet(isolated_apps, monkeypatch, tmp_path):
    _write_module(tmp_path, monkeypatch, "good_app_plugin",
                  "from musdk.contract.registry import register_app\n"
                  "from tests.test_registry import _spec\n"
                  "register_app(_spec('good-plugin'))\n")
    monkeypatch.setenv("MUSDK_APPS", "good_app_plugin")
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1]))
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        app_registry._load_plugins()
    assert "good-plugin" in app_names()


def test_resolve_app_by_identity_ignores_a_distinct_app_with_the_same_name(isolated_apps):
    other = _spec("other")
    register_app(other)
    twin = App("other", "same name, different object", table.TOOLS, table.run,
               table.TableState.snapshot, table.APP.item_options)
    assert resolve_app(other.app) is other
    assert resolve_app(twin) is other  # a bare App named like a registered app keeps its spec


def test_resolve_app_prefers_the_spec_named_like_the_app_when_specs_share_an_app(isolated_apps):
    shared = _spec("shared").app
    first = AppSpec("alias", shared, table.STARTING_STATE, table.TOOLS_BY_NAME, table.state_from_snapshot)
    second = AppSpec("shared", shared, table.STARTING_STATE, table.TOOLS_BY_NAME, table.state_from_snapshot)
    register_app(first)
    register_app(second)
    assert resolve_app(shared) is second
    assert resolve_app("alias") is first


def test_resolve_app_does_not_register_or_replace_specs(isolated_apps):
    bare = App("bare-new", "no spec", table.TOOLS, table.run, table.TableState.snapshot,
               table.APP.item_options)
    before = dict(app_registry.APPS_BY_NAME)
    spec = resolve_app(bare)
    assert spec.app is bare
    assert app_registry.APPS_BY_NAME == before


def test_contract_package_exports_registry_names_lazily():
    from musdk import contract

    assert contract.app_names is app_names
    assert contract.AppSpec is AppSpec
    assert contract.App is App
    with pytest.raises(AttributeError):
        _ = contract.no_such_name
