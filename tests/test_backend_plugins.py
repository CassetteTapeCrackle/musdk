"""Backend plugin registration: MUSDK_BACKENDS modules add names to every parser and validator."""

from __future__ import annotations

import importlib.metadata
import json
import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from musdk.backends import registry
from musdk.contract.registry import PluginLoadError
from musdk.resources import RESOURCE_DIRS

ROOT = Path(__file__).resolve().parents[1]
PLUGIN = (
    "from musdk.backends.lexical import LexicalBackend\n"
    "from musdk.backends.registry import register_backend\n"
    "register_backend('fake', lambda path, **kwargs: LexicalBackend())\n"
)


def _run_musdk(tmp_path: Path, *args: str) -> subprocess.CompletedProcess[str]:
    (tmp_path / "fake_backend_plugin.py").write_text(PLUGIN, encoding="utf-8")
    env = {**os.environ, "MUSDK_BACKENDS": "fake_backend_plugin",
           "PYTHONPATH": os.pathsep.join([str(tmp_path), str(ROOT)])}
    return subprocess.run([sys.executable, "-m", "musdk.cli", *args], cwd=ROOT, env=env,
                          capture_output=True, text=True, check=False)


def test_plugin_backend_is_listed_and_runs_eval(tmp_path):
    dev = RESOURCE_DIRS["data"] / "todo" / "dev" / "requests.json"
    listing = _run_musdk(tmp_path, "apps", "--json")
    assert listing.returncode == 0, listing.stderr
    assert "fake" in json.loads(listing.stdout)["backends"]
    run = _run_musdk(tmp_path, "eval", "--app", "todo", "--file", str(dev), "--backend", "fake", "--json")
    assert run.returncode == 0, run.stderr
    assert json.loads(run.stdout)


def test_unknown_backend_is_a_usage_error(tmp_path):
    run = _run_musdk(tmp_path, "eval", "--app", "todo", "--file", "x.json", "--backend", "nope")
    assert run.returncode == 2
    assert "invalid choice" in run.stderr


def test_duplicate_registration_raises():
    with pytest.raises(ValueError):
        registry.register_backend("lexical", lambda path, **kwargs: None)


def test_registered_name_and_builtins_are_listed():
    registry.register_backend("unit-test-plugin", lambda path, **kwargs: ("built", path, kwargs))
    try:
        assert "unit-test-plugin" in registry.backend_names()
        assert registry.backend_names()[: len(registry.BACKEND_NAMES)] == registry.BACKEND_NAMES
        assert registry.build_backend("unit-test-plugin:some/dir", device="cpu") == (
            "built", "some/dir", {"device": "cpu"})
    finally:
        registry._PLUGINS.pop("unit-test-plugin")


@pytest.fixture
def clean_plugins(monkeypatch):
    monkeypatch.setattr(registry, "_PLUGINS", {})
    monkeypatch.delenv("MUSDK_BACKENDS", raising=False)
    monkeypatch.setattr(importlib.metadata, "entry_points", lambda group: [])


def _entry_point(name, loaded, dist_name="demo-dist"):
    def load():
        if isinstance(loaded, Exception):
            raise loaded
        return loaded

    return SimpleNamespace(name=name, value=f"{name}_pkg:thing", dist=SimpleNamespace(name=dist_name), load=load)


def test_register_backend_is_idempotent_for_the_same_name_and_factory(clean_plugins):
    def factory(path, **kwargs):
        return None

    registry.register_backend("same-pair", factory)
    registry.register_backend("same-pair", factory)
    assert registry.backend_names().count("same-pair") == 1


def test_register_backend_rejects_another_factory_under_a_taken_name(clean_plugins):
    registry.register_backend("taken-name", lambda path, **kwargs: None)
    with pytest.raises(ValueError, match="already registered"):
        registry.register_backend("taken-name", lambda path, **kwargs: None)
    with pytest.raises(ValueError, match="already registered"):
        registry.register_backend("lexical", lambda path, **kwargs: None)


def test_broken_musdk_backends_module_raises_plugin_load_error(clean_plugins, monkeypatch, tmp_path):
    (tmp_path / "broken_backend_plugin.py").write_text("raise RuntimeError('no gpu')\n", encoding="utf-8")
    monkeypatch.syspath_prepend(str(tmp_path))
    monkeypatch.setenv("MUSDK_BACKENDS", "broken_backend_plugin")
    with pytest.raises(PluginLoadError, match="MUSDK_BACKENDS") as excinfo:
        registry._load_plugins()
    assert "broken_backend_plugin" in str(excinfo.value) and "no gpu" in str(excinfo.value)
    assert isinstance(excinfo.value.__cause__, RuntimeError)


def test_backend_entry_point_failure_names_entry_point_and_distribution(clean_plugins, monkeypatch):
    broken = _entry_point("fancy", ImportError("missing onnx"), dist_name="fancy-dist")
    monkeypatch.setattr(importlib.metadata, "entry_points", lambda group: [broken])
    with pytest.raises(PluginLoadError) as excinfo:
        registry._load_plugins()
    message = str(excinfo.value)
    assert "fancy" in message and "fancy-dist" in message and "musdk.backends" in message
    assert "missing onnx" in message
    assert isinstance(excinfo.value.__cause__, ImportError)


def test_backend_entry_point_callable_is_called(clean_plugins, monkeypatch):
    factory = lambda path, **kwargs: None
    point = _entry_point("callable-plugin", lambda: registry.register_backend("from-entry", factory))
    monkeypatch.setattr(importlib.metadata, "entry_points", lambda group: [point])
    registry._load_plugins()
    assert "from-entry" in registry.backend_names()


def test_backends_package_exports_registry_names_lazily():
    from musdk import backends

    assert backends.register_backend is registry.register_backend
    assert backends.PluginLoadError is PluginLoadError
    with pytest.raises(AttributeError):
        _ = backends.no_such_name
