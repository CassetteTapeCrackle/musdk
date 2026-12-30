"""Build a JSON known-case store from one or more labelled request dataset files.

Only records with expected_outcome "done" and nonempty expected_calls are saved. Every input
dataset is validated with the request dataset rules before writing the output path.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Iterable
from pathlib import Path

from musdk.contract import registry
from musdk.contract.registry import AppSpec, resolve_app
from musdk.eval import validate_dataset
from musdk.eval.folds import ensure_not_heldout


def _normalize(request: str) -> str:
    return " ".join(request.lower().split())


def load_cases(path: Path, app: AppSpec | str = "todo") -> dict[str, list[dict[str, object]]]:
    path = ensure_not_heldout(path)
    try:
        dataset = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise ValueError(f"cannot read {path}: {error}") from error
    try:
        _, records = validate_dataset(dataset, app=app)
    except ValueError as error:
        raise ValueError(f"{path}: {error}") from error
    cases: dict[str, list[dict[str, object]]] = {}
    for record in records:
        if record.expected_outcome == "done" and record.expected_calls:
            cases[_normalize(record.request)] = [
                {"tool": call.tool, "args": dict(call.args)} for call in record.expected_calls
            ]
    return cases


def build_cases(paths: Iterable[Path | str],
                app: AppSpec | str = "todo") -> dict[str, list[dict[str, object]]]:
    spec = resolve_app(app)
    cases: dict[str, list[dict[str, object]]] = {}
    for path in paths:
        cases.update(load_cases(Path(path), spec))
    return cases


def write_cases(cases: dict[str, list[dict[str, object]]], out: Path) -> None:
    out = ensure_not_heldout(out)
    try:
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(cases, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    except OSError as error:
        raise ValueError(f"cannot write known cases to {out}: {error}") from error


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Build a known-case store from labelled dataset files.")
    parser.add_argument("datasets", nargs="+", type=Path, help="labelled dataset JSON files")
    parser.add_argument("--app", choices=registry.APP_NAMES, default="todo", help="app the datasets target")
    parser.add_argument("--out", required=True, type=Path, help="output known-case JSON path")
    args = parser.parse_args(argv)
    try:
        ensure_not_heldout(args.out)
        cases = build_cases(args.datasets, args.app)
        write_cases(cases, args.out)
    except ValueError as error:
        print(f"error: {error}", file=sys.stderr)
        return 1
    print(f"Wrote {len(cases)} known cases to {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
