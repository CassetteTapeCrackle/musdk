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
