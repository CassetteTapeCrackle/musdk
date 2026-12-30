"""Where the files that ship inside the musdk package live, and where downloaded models are cached."""

from __future__ import annotations

import json
import os
import re
from pathlib import Path

PACKAGE_DIR = Path(__file__).resolve().parent
RESOURCE_DIRS = {
    "data": PACKAGE_DIR / "data",
    "configs": PACKAGE_DIR / "configs",
    "recipes": PACKAGE_DIR / "recipes",
    "examples": PACKAGE_DIR / "examples",
}


def models_cache_dir() -> Path:
    """The user cache directory for downloaded models; MUSDK_CACHE_DIR overrides it."""
    override = os.environ.get("MUSDK_CACHE_DIR")
    base = Path(override) if override else Path.home() / ".cache" / "musdk"
    return base / "models"


_TOKEN = re.compile(r"\$MUSDK_(DATA|CONFIGS|EXAMPLES|RECIPES)\b")


def expand_recipe_tokens(text: str) -> str:
    """Replace $MUSDK_DATA, $MUSDK_CONFIGS, $MUSDK_EXAMPLES and $MUSDK_RECIPES in recipe JSON text
    with installed paths. A longer name such as $MUSDK_DATAFOO is left alone."""
    return _TOKEN.sub(lambda match: json.dumps(str(RESOURCE_DIRS[match[1].lower()]))[1:-1], text)


_DATASET_ALIASES = {
    "todo": {
        "dev": "todo/dev/requests.json",
        "dev-wide": "todo/dev/requests_wide.json",
        "dev-wider": "todo/dev/requests_wider.json",
        "stress": "todo/stress/requests.json",
        "stress-wide": "todo/stress/requests_wide.json",
    },
    "table": {"dev": "table/requests.json"},
}
_NOTES_REQUESTS = RESOURCE_DIRS["examples"] / "notes_app" / "data" / "requests.json"
_DEFAULT_DATASETS = {
    "todo": ["todo/dev/requests.json", "todo/stress/requests.json"],
    "table": ["table/requests.json"],
}


def _resolve_in_dir(raw: str | Path, base: Path, suffix: str = ".json") -> Path:
    """An existing file wins. Otherwise try base/raw, then base/raw+suffix, else return raw as is."""
    path = Path(raw)
    if path.is_file() or path.is_absolute():
        return path
    candidates = [base / path]
    if suffix and path.suffix == "":
        candidates.append(base / f"{raw}{suffix}")
    return next((c for c in candidates if c.is_file()), path)


def resolve_dataset(raw: str | Path, app: str) -> Path:
    """Resolve a request file: an existing path, a split alias such as dev or stress-wide,
    a path relative to the bundled data folder, or raw unchanged."""
    path = Path(raw)
    if path.is_file():
        return path
    if app == "notes" and str(raw) == "dev":
        return _NOTES_REQUESTS
    alias = _DATASET_ALIASES.get(app, {}).get(str(raw))
    if alias:
        return RESOURCE_DIRS["data"] / alias
    return _resolve_in_dir(raw, RESOURCE_DIRS["data"], suffix="")


def default_datasets(app: str, *, all_splits: bool = False) -> list[Path]:
    """The bundled request files for an app: the dev set, or dev plus stress with all_splits."""
    if app == "notes":
        return [_NOTES_REQUESTS]
    if app not in _DEFAULT_DATASETS:
        raise ValueError(f"no bundled datasets for app {app!r}; pass --file")
    names = _DEFAULT_DATASETS[app] if all_splits else _DEFAULT_DATASETS[app][:1]
    return [RESOURCE_DIRS["data"] / name for name in names]


def resolve_calibration(raw: str | Path) -> Path:
    """Resolve a calibration config by path or bundled name (laya-v2 or laya-v2.json)."""
    return _resolve_in_dir(raw, RESOURCE_DIRS["configs"])


def resolve_known_cases(raw: str | Path) -> Path:
    """Resolve a known-cases file by path or bundled name (todo or todo.json)."""
    return _resolve_in_dir(raw, RESOURCE_DIRS["examples"] / "known_cases")


def resolve_recipe(raw: str | Path) -> Path:
    """Resolve a recipe by path or bundled name (todo-smoke or todo-smoke.json)."""
    return _resolve_in_dir(raw, RESOURCE_DIRS["recipes"])
