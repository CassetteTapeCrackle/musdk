"""The model manifest and the user cache: what musdk can download, and how a download is verified.

``manifest.json`` lists the model artifacts musdk knows about. Each entry names the artifact
archive (size, sha256 and a download URL, or null while nothing is published) and every file the
archive holds with its sha256. ``fetch`` downloads or copies the archive, checks it against the
manifest, extracts it into the cache and verifies the layout and every file before the model
directory appears under its final name.
"""

from __future__ import annotations

import hashlib
import http.client
import json
import shutil
import tarfile
import tempfile
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from pathlib import Path

from musdk.models.artifacts import CHECKSUM_FILE, artifact_checksums, missing_files, sha256_file
from musdk.resources import PACKAGE_DIR, RESOURCE_DIRS, models_cache_dir

MANIFEST_PATH = PACKAGE_DIR / "models" / "manifest.json"
_CHUNK_BYTES = 1 << 20
_DOWNLOAD_TIMEOUT_SECONDS = 60
_DOWNLOAD_RETRIES = 2
_RETRY_BACKOFF_SECONDS = 1.0


class ModelFetchError(ValueError):
    """A model could not be fetched or did not match its manifest entry."""


@dataclass(frozen=True)
class ModelEntry:
    name: str
    family: str
    backend: str
    description: str
    license: str
    license_note: str
    calibration: str | None
    status: str
    archive_name: str
    archive_size: int
    archive_sha256: str
    url: str | None
    files: dict[str, str]
    app: str | None = None

    @property
    def size(self) -> int:
        return self.archive_size


def _entry(raw: dict[str, object]) -> ModelEntry:
    archive = raw["archive"]
    assert isinstance(archive, dict)
    raw_app = raw.get("app")
    if raw_app is not None and not isinstance(raw_app, str):
        raise ModelFetchError(f"{raw.get('name', 'manifest entry')}: app must be a string or null")
    return ModelEntry(
        name=str(raw["name"]), family=str(raw["family"]), backend=str(raw["backend"]),
        description=str(raw["description"]), license=str(raw["license"]),
        license_note=str(raw.get("license_note", "")), calibration=raw.get("calibration"),  # type: ignore[arg-type]
        status=str(raw["status"]), archive_name=str(archive["name"]), archive_size=int(archive["size"]),
        archive_sha256=str(archive["sha256"]), url=archive.get("url"), files=dict(raw["files"]),  # type: ignore[arg-type]
        app=raw_app,
    )


def load_manifest(path: Path | None = None) -> dict[str, ModelEntry]:
    raw = json.loads((path or MANIFEST_PATH).read_text(encoding="utf-8"))
    return {entry.name: entry for entry in map(_entry, raw["models"])}


def get_entry(name: str) -> ModelEntry:
    manifest = load_manifest()
    if name not in manifest:
        raise ModelFetchError(f"unknown model {name!r}; choose from {', '.join(manifest) or 'no models'}")
    return manifest[name]


def model_dir(name: str, cache_dir: Path | None = None) -> Path:
    return (cache_dir or models_cache_dir()) / name


def is_installed(name: str, cache_dir: Path | None = None) -> bool:
    """True when the model directory holds its checksum file, its backend layout and every manifest file."""
    entry = load_manifest().get(name)
    root = model_dir(name, cache_dir)
    if entry is None or not (root / CHECKSUM_FILE).is_file() or missing_files(root, entry.backend):
        return False
    return all((root / relative).is_file() for relative in entry.files)


def short_alias(entry: ModelEntry) -> str:
    """The short name for a manifest entry: ``<family>-v2`` or ``<family>-base`` (the full name otherwise)."""
    tokens = entry.name.split("-")
    for variant in ("v2", "base"):
        if variant in tokens:
            return f"{entry.family}-{variant}"
    return entry.name


def _aliases(entry: ModelEntry) -> set[str]:
    return {short_alias(entry)} | ({f"{entry.family}-{entry.app}"} if entry.app else set())


def resolve_entry(name: str, app: str | None = None, *, prefer_installed: bool = False) -> ModelEntry | None:
    """The manifest entry a name stands for, or None when the name is not a manifest model.

    Matches an exact entry name, then a short alias (``laya-v2``, ``laya-base``, ``laya-todo``), then a bare
    family (``laya``). A bare family needs an app: it picks the entry fitted for that app, else the general
    one, and with prefer_installed the first of those that is installed.
    """
    entries = load_manifest()
    if name in entries:
        return entries[name]
    for entry in entries.values():
        if name in _aliases(entry):
            return entry
    family = [entry for entry in entries.values() if entry.family == name]
    if not family:
        return None
    if app is None:
        if len(family) > 1:
            raise ModelFetchError(
                f"{name!r} names several models; choose one of {', '.join(map(short_alias, family))} or pass --app"
            )
        return family[0]
    ordered = [e for e in family if e.app == app] + [e for e in family if e.app is None]
    if not ordered:
        raise ModelFetchError(f"no {name} model fits the {app} app; choose from {', '.join(map(short_alias, family))}")
    if prefer_installed:
        return next((entry for entry in ordered if is_installed(entry.name)), ordered[0])
    return ordered[0]


def default_installed_model(app: str, *, cache_dir: Path | None = None) -> ModelEntry | None:
    """The first installed model fitted for app, else the first installed general one, else None."""
    entries = load_manifest().values()
    installed = [entry for entry in entries if is_installed(entry.name, cache_dir)]
    return next((e for e in installed if e.app == app), None) or next((e for e in installed if e.app is None), None)


@dataclass(frozen=True)
class ResolvedModel:
    backend: str
    model_path: str | None
    calibration: Path | None
    entry: ModelEntry | None
    warnings: tuple[str, ...] = ()


def resolve_model_spec(
    model: str | None, backend: str | None, app: str, *, require_installed: bool = True,
    allow_calibration: bool = True, calibration: Path | None = None, no_calibration: bool = False,
) -> ResolvedModel | None:
    """Turn a --model value into a backend, a model path and a calibration, or None when no model is given.

    An existing path wins over any manifest name and needs --backend. A manifest name or alias fills in
    its backend, its cache path and its fitted calibration; an explicit calibration always wins and
    no_calibration drops it. A model fitted for another app gets no automatic calibration and a warning.
    """
    if model is None:
        return None
    chosen = None if no_calibration else calibration
    entry = None if Path(model).exists() else resolve_entry(model, app=app, prefer_installed=require_installed)
    if entry is None:
        if backend is None:
            raise ValueError(f"cannot tell which backend runs {model!r}: pass --backend, or use a manifest model name")
        return ResolvedModel(backend, model, chosen, None)
    if backend is not None and backend != entry.backend:
        raise ValueError(f"--backend {backend} conflicts with {entry.name}, which runs on {entry.backend}")
    if require_installed and not is_installed(entry.name):
        raise ModelFetchError(f"{entry.name} is not installed; run musdk models fetch {short_alias(entry)}")
    warnings: list[str] = []
    fitted = entry.app in (None, app)
    if not fitted:
        general = next((e for e in load_manifest().values() if e.family == entry.family and e.app is None), None)
        hint = f"; use {short_alias(general)} for {app}" if general else ""
        warnings.append(f"{entry.name} is fitted for the {entry.app} app only, so its calibration is not applied to {app}{hint}")
    if chosen is None and not no_calibration and allow_calibration and fitted and entry.calibration:
        chosen = RESOURCE_DIRS["configs"] / entry.calibration
    return ResolvedModel(entry.backend, str(model_dir(entry.name)), chosen, entry, tuple(warnings))


def verify_files(root: Path, entry: ModelEntry) -> list[str]:
    """Problems with an extracted model directory: layout files, then every manifest checksum."""
    missing_layout = missing_files(root, entry.backend)
    problems = [f"missing {name}" for name in missing_layout]
    actual = artifact_checksums(root)
    problems += [f"missing file {name}" for name in sorted(set(entry.files) - set(actual) - set(missing_layout))]
    problems += [f"unlisted file {name}" for name in sorted(set(actual) - set(entry.files) - {CHECKSUM_FILE})]
    problems += [f"checksum mismatch {name}" for name in sorted(set(entry.files) & set(actual))
                 if entry.files[name] != actual[name]]
    return problems


def _open_url(source: str, hint_from: bool):
    """Open a URL with a timeout, retrying transient HTTP 5xx answers."""
    for attempt in range(_DOWNLOAD_RETRIES + 1):
        try:
            return urllib.request.urlopen(source, timeout=_DOWNLOAD_TIMEOUT_SECONDS)
        except urllib.error.HTTPError as error:
            if error.code >= 500 and attempt < _DOWNLOAD_RETRIES:
                time.sleep(_RETRY_BACKOFF_SECONDS * (attempt + 1))
                continue
            failure: Exception = error
        except (urllib.error.URLError, TimeoutError) as error:
            failure = error
        break
    hint = "; if you have the archive, pass --from" if hint_from else ""
    raise ModelFetchError(f"could not download {source}: {failure}{hint}") from failure


def _download(source: str, target: Path, hint_from: bool = True) -> str:
    """Copy a local archive or stream a URL into target and return its sha256.

    hint_from is False when the caller already passed --from, so the error does not suggest it again."""
    digest = hashlib.sha256()
    expected: int | None = None
    if source.startswith(("http://", "https://")):
        opener = _open_url(source, hint_from)
        length = opener.headers.get("Content-Length")
        expected = int(length) if length and length.isdigit() else None
    else:
        opener = Path(source).expanduser().open("rb")
    received = 0
    try:
        with opener as incoming, target.open("wb") as outgoing:
            while chunk := incoming.read(_CHUNK_BYTES):
                digest.update(chunk)
                outgoing.write(chunk)
                received += len(chunk)
    except (http.client.IncompleteRead, TimeoutError) as error:
        raise ModelFetchError(f"download truncated: {source} stopped after {received} bytes ({error})") from error
    if expected is not None and received != expected:
        raise ModelFetchError(f"download truncated: got {received} of {expected} bytes from {source}")
    return digest.hexdigest()


def _extract(archive: Path, into: Path) -> None:
    """Extract a tar.gz, refusing links, absolute paths and paths that leave the directory."""
    root = into.resolve()
    with tarfile.open(archive, "r:gz") as bundle:
        for member in bundle.getmembers():
            target = (root / member.name).resolve()
            if not (member.isfile() or member.isdir()) or not target.is_relative_to(root):
                raise ModelFetchError(f"unsafe archive member {member.name!r}")
        for member in bundle.getmembers():
            if member.isfile():
                target = root / member.name
                target.parent.mkdir(parents=True, exist_ok=True)
                with bundle.extractfile(member) as source, target.open("wb") as outgoing:  # type: ignore[union-attr]
                    shutil.copyfileobj(source, outgoing)


def fetch(name: str, source: str | None = None, force: bool = False) -> Path:
    """Install the named model into the cache from source (a path or URL) or the manifest URL."""
    entry = get_entry(name)
    destination = model_dir(name)
    if destination.exists() and not force:
        problems = verify_files(destination, entry)
        if not problems:
            return destination
        raise ModelFetchError(f"{destination} exists but does not verify ({'; '.join(problems)}); use --force")
    explicit_source = source is not None
    source = source or entry.url
    if source is None:
        raise ModelFetchError(
            f"{name} has no download location yet (status: {entry.status}); pass --from ARCHIVE_PATH_OR_URL")
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=destination.parent, prefix=f".{name}-") as work:
        archive = Path(work) / entry.archive_name
        digest = _download(source, archive, hint_from=not explicit_source)
        if digest != entry.archive_sha256:
            raise ModelFetchError(f"archive sha256 {digest} does not match the manifest for {name}")
        staged = Path(work) / "model"
        staged.mkdir()
        _extract(archive, staged)
        problems = verify_files(staged, entry)
        if problems:
            raise ModelFetchError(f"{name} failed verification: {'; '.join(problems)}")
        (staged / CHECKSUM_FILE).write_text(json.dumps(entry.files, indent=2) + "\n", encoding="utf-8")
        if destination.exists():
            shutil.rmtree(destination)
        staged.rename(destination)
    return destination


def pack(artifact_dir: Path, out_dir: Path) -> tuple[Path, str, int]:
    """Write <name>.tar.gz of an artifact directory (junk files left out); return path, sha256, size."""
    files = artifact_checksums(artifact_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    archive = out_dir / f"{artifact_dir.name}.tar.gz"
    with tarfile.open(archive, "w:gz", compresslevel=6) as bundle:
        for relative in files:
            bundle.add(artifact_dir / relative, arcname=relative, filter=_clean_member)
    return archive, sha256_file(archive), archive.stat().st_size


def _clean_member(member: tarfile.TarInfo) -> tarfile.TarInfo:
    member.uid = member.gid = 0
    member.uname = member.gname = ""
    member.mtime = 0
    return member
