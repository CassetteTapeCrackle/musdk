"""Backend plugin registration: MUSDK_BACKENDS modules add names to every parser and validator."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from musdk.backends import registry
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
