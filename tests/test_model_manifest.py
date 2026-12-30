"""The model manifest, the staging tool and `musdk models` fetch, on tiny fake artifacts."""

from __future__ import annotations

import dataclasses
import http.client
import io
import json
import re
import tarfile

import pytest

from musdk import cli
from musdk.models import artifacts, manifest
from musdk.resources import RESOURCE_DIRS
from musdk.tools import stage_model

LAYOUT = artifacts.ARTIFACT_LAYOUTS["crivo-onnx"]


@pytest.fixture
def staged(tmp_path, monkeypatch):
    """A fake crivo-onnx artifact staged into a temporary manifest, with an empty cache."""
    source = tmp_path / "toy-model"
    for name in LAYOUT:
        (source / name).parent.mkdir(parents=True, exist_ok=True)
        (source / name).write_text(f"contents of {name}")
    (source / "._junk").write_text("resource fork")
    path = tmp_path / "manifest.json"
    out = tmp_path / "archives"
    code = stage_model.main(["--artifact", str(source), "--out", str(out), "--family", "crivo",
                             "--backend", "crivo-onnx", "--license", "CC0-1.0", "--description", "toy",
                             "--calibration", "crivo-68m-v2.json", "--manifest", str(path)])
    assert code == 0
    monkeypatch.setattr(manifest, "MANIFEST_PATH", path)
    monkeypatch.setenv("MUSDK_CACHE_DIR", str(tmp_path / "cache"))
    return out / "toy-model.tar.gz"


def test_shipped_manifest_entries_are_consistent_with_the_package():
    entries = manifest.load_manifest()
    assert entries
    for entry in entries.values():
        assert set(artifacts.ARTIFACT_LAYOUTS[entry.backend]) <= set(entry.files)
        assert not [name for name in entry.files if name.startswith("._")]
        assert all(re.fullmatch(r"[0-9a-f]{64}", digest) for digest in (entry.archive_sha256, *entry.files.values()))
        assert entry.calibration is None or (RESOURCE_DIRS["configs"] / entry.calibration).is_file()
        assert entry.license
        assert entry.url is not None
        assert re.fullmatch(
            rf"https://github\.com/CassetteTapeCrackle/musdk/releases/download/v\d+\.\d+\.\d+[a-z0-9]*/{re.escape(entry.archive_name)}",
            entry.url,
        )
        assert entry.archive_name == f"{entry.name}.tar.gz"
    assert entries["crivo-68m-v2-onnx-int8"].app == "todo"
    assert entries["laya-v2-pruned2-onnx-int8"].app == "todo"
    assert entries["crivo-68m-base-onnx-int8"].app is None
    assert entries["laya-base-onnx-int8"].app is None


def test_manifest_entry_app_defaults_to_none_and_rejects_non_string(staged):
    assert manifest.get_entry("toy-model").app is None
    raw = json.loads(manifest.MANIFEST_PATH.read_text(encoding="utf-8"))
    raw["models"][0]["app"] = 123
    manifest.MANIFEST_PATH.write_text(json.dumps(raw), encoding="utf-8")
    with pytest.raises(manifest.ModelFetchError, match="app must be a string or null"):
        manifest.load_manifest()


def test_fetch_installs_a_verified_model_and_doctor_accepts_it(staged, capsys):
    path = manifest.fetch("toy-model", str(staged))
    assert (path / "model.onnx").read_text() == "contents of model.onnx"
    assert not (path / "._junk").exists()
    assert artifacts.verify_checksums(path) == []
    assert manifest.fetch("toy-model", str(staged)) == path  # an installed, verified copy is reused
    assert cli.main(["doctor", "--model", "toy-model", "--verify", "--json"]) == 0
    assert json.loads(capsys.readouterr().out)["model"]["backend"] == "crivo-onnx"


def test_fetch_refuses_an_archive_that_does_not_match_the_manifest(staged, tmp_path):
    tampered = tmp_path / "tampered.tar.gz"
    tampered.write_bytes(staged.read_bytes() + b"x")
    with pytest.raises(manifest.ModelFetchError, match="sha256"):
        manifest.fetch("toy-model", str(tampered))
    assert not manifest.model_dir("toy-model").exists()


def test_fetch_without_a_download_location_asks_for_from(staged):
    with pytest.raises(manifest.ModelFetchError, match="--from"):
        manifest.fetch("toy-model")


class _Response(io.BytesIO):
    def __init__(self, body: bytes, length: int | None = None):
        super().__init__(body)
        self.headers = {} if length is None else {"Content-Length": str(length)}


def _with_url(monkeypatch, url="https://example.invalid/toy-model.tar.gz"):
    entry = dataclasses.replace(manifest.get_entry("toy-model"), url=url)
    monkeypatch.setattr(manifest, "get_entry", lambda name: entry)


def test_an_unreachable_manifest_download_names_the_from_flag(staged, monkeypatch):
    def refuse(url, timeout):
        raise manifest.urllib.error.URLError("offline")

    _with_url(monkeypatch)
    monkeypatch.setattr(manifest.urllib.request, "urlopen", refuse)
    with pytest.raises(manifest.ModelFetchError, match="--from"):
        manifest.fetch("toy-model")


def test_an_unreachable_explicit_source_does_not_ask_for_from_again(staged, monkeypatch):
    def refuse(url, timeout):
        raise manifest.urllib.error.URLError("offline")

    monkeypatch.setattr(manifest.urllib.request, "urlopen", refuse)
    with pytest.raises(manifest.ModelFetchError, match="offline") as raised:
        manifest.fetch("toy-model", "https://example.invalid/toy-model.tar.gz")
    assert "--from" not in str(raised.value)


def test_downloads_pass_a_timeout_and_retry_transient_server_errors(staged, monkeypatch, tmp_path):
    calls = []
    body = staged.read_bytes()

    def flaky(url, timeout):
        calls.append(timeout)
        if len(calls) < 3:
            raise manifest.urllib.error.HTTPError(url, 503, "unavailable", {}, None)
        return _Response(body, len(body))

    monkeypatch.setattr(manifest.urllib.request, "urlopen", flaky)
    monkeypatch.setattr(manifest.time, "sleep", lambda seconds: None)
    manifest.fetch("toy-model", "https://example.invalid/toy-model.tar.gz")
    assert calls == [manifest._DOWNLOAD_TIMEOUT_SECONDS] * 3
    assert manifest.is_installed("toy-model")


def test_a_client_error_is_not_retried_and_a_server_error_gives_up(staged, monkeypatch):
    calls = []

    def fail(code):
        def urlopen(url, timeout):
            calls.append(code)
            raise manifest.urllib.error.HTTPError(url, code, "nope", {}, None)
        return urlopen

    monkeypatch.setattr(manifest.time, "sleep", lambda seconds: None)
    monkeypatch.setattr(manifest.urllib.request, "urlopen", fail(404))
    with pytest.raises(manifest.ModelFetchError, match="404"):
        manifest.fetch("toy-model", "https://example.invalid/a.tar.gz")
    assert calls == [404]
    calls.clear()
    monkeypatch.setattr(manifest.urllib.request, "urlopen", fail(500))
    with pytest.raises(manifest.ModelFetchError, match="500"):
        manifest.fetch("toy-model", "https://example.invalid/a.tar.gz")
    assert len(calls) == manifest._DOWNLOAD_RETRIES + 1


def test_a_truncated_download_is_reported_apart_from_a_checksum_mismatch(staged, monkeypatch):
    body = staged.read_bytes()
    monkeypatch.setattr(manifest.urllib.request, "urlopen",
                        lambda url, timeout: _Response(body[:-10], len(body)))
    with pytest.raises(manifest.ModelFetchError, match="download truncated"):
        manifest.fetch("toy-model", "https://example.invalid/a.tar.gz")

    class Dropped(_Response):
        def read(self, size=-1):
            raise http.client.IncompleteRead(b"x")

    monkeypatch.setattr(manifest.urllib.request, "urlopen", lambda url, timeout: Dropped(body))
    with pytest.raises(manifest.ModelFetchError, match="download truncated"):
        manifest.fetch("toy-model", "https://example.invalid/a.tar.gz")
    assert not manifest.model_dir("toy-model").exists()


def test_is_installed_needs_the_layout_files_not_just_the_checksum_file(staged):
    path = manifest.fetch("toy-model", str(staged))
    assert manifest.is_installed("toy-model")
    (path / "model.onnx").unlink()
    assert not manifest.is_installed("toy-model")
    (path / "model.onnx").write_text("contents of model.onnx")
    assert manifest.is_installed("toy-model")
    for child in path.iterdir():
        if child.name != manifest.CHECKSUM_FILE:
            child.unlink()
    assert not manifest.is_installed("toy-model")
    assert not manifest.is_installed("unknown-model")


def test_verify_files_reports_a_missing_layout_file_once(staged, tmp_path):
    entry = manifest.get_entry("toy-model")
    root = tmp_path / "partial"
    root.mkdir()
    for name in entry.files:
        if name != "model.onnx":
            (root / name).write_text(f"contents of {name}")
    problems = manifest.verify_files(root, entry)
    assert sum("model.onnx" in problem and "data" not in problem for problem in problems) == 1


def test_bekko_layout_checks_the_model_file_named_in_its_manifest(tmp_path):
    (tmp_path / "manifest.json").write_text(json.dumps({"model_file": "graph.onnx"}))
    (tmp_path / "tokenizer.json").write_text("{}")
    assert artifacts.missing_files(tmp_path, "bekko") == ["graph.onnx"]
    (tmp_path / "graph.onnx").write_text("x")
    assert artifacts.missing_files(tmp_path, "bekko") == []
    (tmp_path / "manifest.json").write_text(json.dumps({"model_file": "../escape.onnx"}))
    assert artifacts.missing_files(tmp_path, "bekko") == ["model.onnx"]
    (tmp_path / "manifest.json").write_text("not json")
    assert artifacts.missing_files(tmp_path, "bekko") == ["model.onnx"]


def test_extract_rejects_paths_that_leave_the_directory(tmp_path):
    bad = tmp_path / "bad.tar.gz"
    with tarfile.open(bad, "w:gz") as bundle:
        info = tarfile.TarInfo("../escape.txt")
        info.size = 1
        bundle.addfile(info, io.BytesIO(b"x"))
    (tmp_path / "out").mkdir()
    with pytest.raises(manifest.ModelFetchError, match="unsafe"):
        manifest._extract(bad, tmp_path / "out")
    assert not (tmp_path / "escape.txt").exists()


def test_cli_lists_models_and_reports_a_missing_download(staged, capsys):
    assert cli.main(["models", "list", "--json"]) == 0
    assert [item["name"] for item in json.loads(capsys.readouterr().out)] == ["toy-model"]
    assert cli.main(["models", "fetch", "toy-model"]) == 1
    assert "--from" in capsys.readouterr().err
    assert cli.main(["models", "path", "toy-model"]) == 1
    assert cli.main(["models", "fetch", "toy-model", "--from", str(staged)]) == 0
    assert cli.main(["models", "path", "toy-model"]) == 0
    assert cli.main(["models", "fetch", "nope"]) == 1


def _install(*names):
    """Fake-install manifest models into the cache the environment points at."""
    entries = manifest.load_manifest()
    for name in names:
        root = manifest.model_dir(name)
        for relative in (*entries[name].files, artifacts.CHECKSUM_FILE):
            (root / relative).parent.mkdir(parents=True, exist_ok=True)
            (root / relative).write_text("x")


@pytest.fixture
def cache(tmp_path, monkeypatch):
    monkeypatch.setenv("MUSDK_CACHE_DIR", str(tmp_path / "cache"))
    return tmp_path / "cache" / "models"


def test_short_alias_names_base_and_v2_entries():
    entries = manifest.load_manifest()
    assert manifest.short_alias(entries["crivo-68m-v2-onnx-int8"]) == "crivo-v2"
    assert manifest.short_alias(entries["laya-v2-pruned2-onnx-int8"]) == "laya-v2"
    assert manifest.short_alias(entries["crivo-68m-base-onnx-int8"]) == "crivo-base"
    assert manifest.short_alias(entries["laya-base-onnx-int8"]) == "laya-base"


def test_resolve_entry_is_app_aware_and_rejects_ambiguous_bare_family():
    def name(model, app):
        return manifest.resolve_entry(model, app=app).name

    assert name("laya", "todo") == "laya-v2-pruned2-onnx-int8"
    assert name("laya", "table") == "laya-base-onnx-int8"
    assert name("laya-base", "todo") == "laya-base-onnx-int8"
    assert name("laya-v2", "table") == "laya-v2-pruned2-onnx-int8"
    assert name("laya-todo", None) == "laya-v2-pruned2-onnx-int8"
    with pytest.raises(manifest.ModelFetchError, match="laya-v2.*laya-base|laya-base.*laya-v2"):
        manifest.resolve_entry("laya", app=None)
    assert manifest.resolve_entry("unknown") is None


def test_resolve_entry_prefers_installed_compatible_model_when_requested(cache):
    _install("laya-base-onnx-int8")
    assert manifest.resolve_entry("laya", app="todo", prefer_installed=True).name == "laya-base-onnx-int8"
    assert manifest.resolve_entry("laya", app="todo", prefer_installed=False).name == "laya-v2-pruned2-onnx-int8"


def test_default_installed_model_prefers_app_match_over_base(cache):
    assert manifest.default_installed_model("todo") is None
    _install("laya-base-onnx-int8", "crivo-68m-v2-onnx-int8")
    assert manifest.default_installed_model("todo").name == "crivo-68m-v2-onnx-int8"
    assert manifest.default_installed_model("table").name == "laya-base-onnx-int8"
    assert manifest.default_installed_model("todo", cache_dir=cache / "elsewhere") is None


def test_default_installed_model_ignores_models_fitted_for_another_app(cache):
    _install("crivo-68m-v2-onnx-int8")
    assert manifest.default_installed_model("table") is None


def test_resolve_model_spec_auto_wires_backend_calibration_and_warnings(cache, tmp_path, monkeypatch):
    configs = RESOURCE_DIRS["configs"]
    monkeypatch.chdir(tmp_path)
    (tmp_path / "laya").mkdir()
    _install("laya-v2-pruned2-onnx-int8")

    assert manifest.resolve_model_spec(None, None, "todo") is None
    local = manifest.resolve_model_spec("laya", "laya-onnx", "todo")  # a local directory beats the alias
    assert (local.backend, local.model_path, local.entry) == ("laya-onnx", "laya", None)
    with pytest.raises(ValueError, match="--backend"):
        manifest.resolve_model_spec("laya", None, "todo")
    (tmp_path / "laya").rmdir()

    resolved = manifest.resolve_model_spec("laya", None, "todo")
    assert resolved.backend == "laya-onnx"
    assert resolved.model_path == str(manifest.model_dir("laya-v2-pruned2-onnx-int8"))
    assert resolved.calibration == configs / "laya-v2.json"
    assert resolved.warnings == ()
    assert manifest.resolve_model_spec("laya-v2", None, "todo", no_calibration=True).calibration is None
    assert manifest.resolve_model_spec("laya-v2", None, "todo", allow_calibration=False).calibration is None
    explicit = tmp_path / "mine.json"
    assert manifest.resolve_model_spec("laya-v2", None, "todo", calibration=explicit).calibration == explicit

    other_app = manifest.resolve_model_spec("laya-v2", None, "table")
    assert other_app.calibration is None
    assert any("laya-base" in warning for warning in other_app.warnings)

    with pytest.raises(ValueError, match="crivo-onnx"):
        manifest.resolve_model_spec("laya-v2", "crivo-onnx", "todo")
    with pytest.raises(manifest.ModelFetchError, match="musdk models fetch laya-base"):
        manifest.resolve_model_spec("laya-base", None, "table")
    assert manifest.resolve_model_spec("laya-base", None, "table", require_installed=False).entry.name == "laya-base-onnx-int8"
    passthrough = manifest.resolve_model_spec("some/where", "crivo-onnx", "todo")
    assert (passthrough.backend, passthrough.model_path, passthrough.entry) == ("crivo-onnx", "some/where", None)
    with pytest.raises(ValueError, match="--backend"):
        manifest.resolve_model_spec("some/where", None, "todo")


def test_resolve_model_spec_names_the_fetch_command_for_an_uninstalled_model(cache):
    with pytest.raises(manifest.ModelFetchError, match=r"musdk models fetch laya-v2$"):
        manifest.resolve_model_spec("laya-v2", None, "todo")
    with pytest.raises(manifest.ModelFetchError, match=r"musdk models fetch crivo-v2$"):
        manifest.resolve_model_spec("crivo", None, "todo")
