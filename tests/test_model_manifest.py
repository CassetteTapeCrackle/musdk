"""The model manifest, the staging tool and `musdk models` fetch, on tiny fake artifacts."""

from __future__ import annotations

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
        assert entry.url == f"https://github.com/CassetteTapeCrackle/musdk/releases/download/v0.1.0a1/{entry.archive_name}"
        assert entry.archive_name == f"{entry.name}.tar.gz"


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


def test_an_unreachable_download_names_the_from_flag(staged, monkeypatch):
    def refuse(url):
        raise manifest.urllib.error.URLError("offline")

    monkeypatch.setattr(manifest.urllib.request, "urlopen", refuse)
    with pytest.raises(manifest.ModelFetchError, match="--from"):
        manifest.fetch("toy-model", "https://example.invalid/toy-model.tar.gz")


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
