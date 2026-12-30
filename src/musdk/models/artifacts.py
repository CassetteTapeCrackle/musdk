"""Expected file layout and sha256 checksums for local model artifact directories.

A checksum manifest (``checksums.json``) maps each artifact file, relative to the directory, to its
sha256 hex digest. ``musdk build-onnx`` writes it after a successful build; ``musdk doctor
--model DIR --verify`` checks it.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

from musdk.models.adapters import get_model_adapter, model_adapter_names

CHECKSUM_FILE = "checksums.json"
ARTIFACT_LAYOUTS: dict[str, tuple[str, ...]] = {
    **{backend: files for name in model_adapter_names()
       for backend, files in get_model_adapter(name).artifact_layouts.items()},
    "bekko": ("manifest.json", "model.onnx", "tokenizer.json"),
}
_CHUNK_BYTES = 1 << 20


def missing_files(artifact_dir: Path | str, backend: str) -> list[str]:
    """The files the backend's artifact layout expects that are absent from artifact_dir."""
    if backend not in ARTIFACT_LAYOUTS:
        raise ValueError(f"no artifact layout for backend {backend!r}; known: {', '.join(ARTIFACT_LAYOUTS)}")
    root = Path(artifact_dir)
    return [name for name in _expected_files(root, backend) if not (root / name).is_file()]


def _expected_files(root: Path, backend: str) -> tuple[str, ...]:
    """The backend layout; a bekko artifact names its graph in manifest.json ("model_file")."""
    layout = ARTIFACT_LAYOUTS[backend]
    if backend != "bekko":
        return layout
    try:
        model_file = json.loads((root / "manifest.json").read_text(encoding="utf-8"))["model_file"]
    except (OSError, ValueError, KeyError, TypeError):
        return layout
    if not isinstance(model_file, str) or not model_file or Path(model_file).is_absolute() \
            or ".." in Path(model_file).parts:
        return layout
    return tuple(model_file if name == "model.onnx" else name for name in layout)


def sha256_file(path: Path | str) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as file:
        while chunk := file.read(_CHUNK_BYTES):
            digest.update(chunk)
    return digest.hexdigest()


def _is_os_junk(path: Path) -> bool:
    """macOS resource forks (._name) and .DS_Store never belong to an artifact."""
    return path.name.startswith("._") or path.name == ".DS_Store"


def artifact_checksums(artifact_dir: Path | str) -> dict[str, str]:
    """sha256 of every file under artifact_dir except the checksum manifest itself and OS junk files."""
    root = Path(artifact_dir)
    return {
        path.relative_to(root).as_posix(): sha256_file(path)
        for path in sorted(root.rglob("*"))
        if path.is_file() and not _is_os_junk(path) and path.relative_to(root).as_posix() != CHECKSUM_FILE
    }


def write_checksums(artifact_dir: Path | str) -> Path:
    path = Path(artifact_dir) / CHECKSUM_FILE
    path.write_text(json.dumps(artifact_checksums(artifact_dir), indent=2) + "\n", encoding="utf-8")
    return path


def verify_checksums(artifact_dir: Path | str) -> list[str]:
    """Problems found comparing artifact_dir to its checksum manifest; empty when it matches."""
    root = Path(artifact_dir)
    manifest_path = root / CHECKSUM_FILE
    if not manifest_path.is_file():
        return [f"no {CHECKSUM_FILE} in {root}"]
    expected = json.loads(manifest_path.read_text(encoding="utf-8"))
    actual = artifact_checksums(root)
    problems = [f"missing file {name}" for name in sorted(set(expected) - set(actual))]
    problems += [f"unlisted file {name}" for name in sorted(set(actual) - set(expected))]
    problems += [f"checksum mismatch {name}" for name in sorted(set(expected) & set(actual))
                 if expected[name] != actual[name]]
    return problems
