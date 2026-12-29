"""The public tree holds no private paths, sealed sets, weights, course material or stray dashes.

Checks every file git would track (tracked plus untracked and not ignored). Outside a git checkout,
for example an sdist, the test is skipped.
"""

from __future__ import annotations

import re
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
WEIGHT_SUFFIXES = {".onnx", ".safetensors", ".bin", ".pt", ".pth", ".gguf", ".ckpt", ".otf", ".ttf", ".woff2"}
FORBIDDEN_NAMES = {"heldout", ".claude", "CLAUDE.md", "final_test.py", "design.html"}
MAX_BYTES = 2_000_000
# Patterns are built from pieces so this file does not match itself.
PRIVATE_TEXT = [
    re.compile("/" + "Users/"), re.compile("/" + "home/(?!debian/\\.cache)"), re.compile("/" + "work/"),
    re.compile("/" + "tmp/claude"), re.compile("\\.t" + "3/"), re.compile("part" + "2-results"),
    re.compile("Departure" + "Mono"), re.compile("agent[-_ ]?in[-_ ]?" + "app", re.IGNORECASE), re.compile("\\bRu" + "st\\b.{0,40}\\bort\\b"),
]
DASHES = ("—", "–")
DASH_FREE_SUFFIXES = {".md", ".py", ".toml", ".yml"}
SKIP_DASH_PREFIXES = ("LICENSE", "licenses/", "src/musdk/tools/laya_onnx/")


def _public_files() -> list[Path]:
    try:
        listing = subprocess.run(["git", "ls-files", "--cached", "--others", "--exclude-standard", "-z"],
                                 cwd=ROOT, capture_output=True, check=True).stdout
    except (OSError, subprocess.CalledProcessError):
        pytest.skip("not a git checkout")
    return [ROOT / name for name in listing.decode().split("\0") if name and (ROOT / name).is_file()]


FILES = _public_files()


def _relative(path: Path) -> str:
    return path.relative_to(ROOT).as_posix()


def test_no_sealed_sets_course_files_or_agent_rules_are_tracked():
    bad = [_relative(path) for path in FILES if FORBIDDEN_NAMES & set(path.relative_to(ROOT).parts)]
    assert bad == []


def test_no_weights_fonts_or_large_files_are_tracked():
    bad = [_relative(path) for path in FILES
           if path.suffix in WEIGHT_SUFFIXES or path.stat().st_size > MAX_BYTES]
    assert bad == []


def test_no_private_paths_or_unverified_claims_in_text_files():
    hits = []
    for path in FILES:
        if (path.suffix in {".py", ".md", ".json", ".toml", ".yml", ".html", ".txt", ""}) and path != Path(__file__):
            text = path.read_text(encoding="utf-8", errors="replace")
            hits += [f"{_relative(path)}: {pattern.pattern}" for pattern in PRIVATE_TEXT if pattern.search(text)]
    assert hits == []


def test_prose_and_code_files_use_no_em_or_en_dashes():
    hits = []
    for path in FILES:
        relative = _relative(path)
        if path.suffix in DASH_FREE_SUFFIXES and not relative.startswith(SKIP_DASH_PREFIXES) and path != Path(__file__):
            text = path.read_text(encoding="utf-8")
            hits += [f"{relative}: U+{ord(dash):04X}" for dash in DASHES if dash in text]
    assert hits == []
