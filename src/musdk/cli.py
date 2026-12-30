"""musdk: one command line for the app contract, data, evaluation, calibration, gates and artifacts.

Each subcommand is a thin wrapper over an existing module or script, so a run here gives the same
result as the underlying command. See docs/sdk-guide.md for the workflow.

Exit codes: 0 success, 1 a failed check, gate or command, 2 a usage error.
"""

from __future__ import annotations

import argparse
import importlib.metadata
import importlib.util
import json
import platform
import re
import shlex
import subprocess
import sys
import traceback
from collections.abc import Callable, Mapping, Sequence
from datetime import date
from pathlib import Path
from types import SimpleNamespace
from typing import TYPE_CHECKING

from musdk.resources import (
    PACKAGE_DIR,
    RESOURCE_DIRS,
    default_datasets,
    resolve_calibration,
    resolve_dataset,
    resolve_known_cases,
    resolve_recipe,
)

if TYPE_CHECKING:
    from types import ModuleType

    from musdk.models.manifest import ModelEntry

OPTIONAL_PACKAGES = ("numpy", "onnxruntime", "tokenizers", "gradio", "torch", "transformers", "onnx",
                     "onnxscript", "safetensors", "huggingface_hub", "laya", "gliner2")
# The extra that installs each optional module, for the hint printed after an ImportError.
EXTRA_FOR_MODULE = {"numpy": "model", "onnxruntime": "model", "tokenizers": "model", "torch": "onnx",
                    "transformers": "onnx", "onnx": "onnx", "onnxscript": "onnx", "safetensors": "onnx",
                    "huggingface_hub": "onnx", "gradio": "demo", "laya": "laya", "gliner2": "gliner2"}
_PLUGIN_ERRORS = (ImportError, ValueError, RuntimeError, SyntaxError)
_PLUGIN_SOURCES = (("contract/registry.py", "MUSDK_APPS", "musdk.apps"),
                   ("backends/registry.py", "MUSDK_BACKENDS", "musdk.backends"),
                   ("models/adapters.py", "MUSDK_MODELS", "musdk.models"))
_NO_REGISTRY_COMMANDS = ("resources", "doctor")


def version() -> str:
    try:
        return importlib.metadata.version("musdk-ai")
    except importlib.metadata.PackageNotFoundError:
        return "unknown"


_core: SimpleNamespace | None = None
_core_error: str | None = None


def _plugin_failure_text(error: BaseException) -> str:
    """Say which plugin (env var module or entry point) raised while the registries loaded."""
    if type(error).__name__ == "PluginLoadError":  # its message already names the plugin
        return str(error)
    detail = f"{type(error).__name__}: {error}"
    for frame, _ in traceback.walk_tb(error.__traceback__):
        if frame.f_code.co_name != "_load_plugins":
            continue
        path = Path(frame.f_code.co_filename).as_posix()
        for suffix, variable, group in _PLUGIN_SOURCES:
            if path.endswith(suffix):
                local = frame.f_locals
                if "plugin" in local:
                    return f"could not load entry point {getattr(local['plugin'], 'name', '?')} " \
                           f"(group {group}): {detail}"
                return f"could not load plugin module {local.get('module')} named in {variable}: {detail}"
    return (f"could not load a musdk plugin: {detail}; check MUSDK_APPS, MUSDK_BACKENDS, MUSDK_MODELS "
            "and the musdk.* entry points")


def _load_core() -> SimpleNamespace | None:
    """Import the plugin-loading registries once; None, with _core_error set, when a plugin is broken."""
    global _core, _core_error
    if _core is None and _core_error is None:
        try:
            from musdk.backends import registry as backends
            from musdk.contract import registry
            from musdk.eval import folds
            from musdk.models import adapters
        except _PLUGIN_ERRORS as error:
            _core_error = _plugin_failure_text(error)
        else:
            _core = SimpleNamespace(registry=registry, backend_names=backends.backend_names,
                                    ensure_not_heldout=folds.ensure_not_heldout,
                                    load_fold_map=folds.load_fold_map, adapters=adapters)
    return _core


def _require_core() -> SimpleNamespace:
    core = _load_core()
    if core is None:
        raise RuntimeError(_core_error)
    return core


def ensure_not_heldout(path: Path | str) -> Path:
    return _require_core().ensure_not_heldout(path)


def _choices(values: Sequence[str]) -> Sequence[str] | None:
    """Argparse choices, or None (any value) when a broken plugin keeps the registries from loading."""
    return values if _load_core() is not None else None


def _import_error_text(error: ImportError) -> str:
    """The error text plus the pip extra that provides the missing module."""
    named = re.search(r"No module named '([^']+)'", str(error))
    missing = error.name or (named.group(1) if named else "")
    extra = EXTRA_FOR_MODULE.get(missing.split(".")[0])
    return f"{error}. Install the {extra} extra: pip install 'musdk-ai[{extra}]'" if extra else str(error)


def _print_error(error: BaseException) -> int:
    text = _import_error_text(error) if isinstance(error, ImportError) else str(error)
    print(f"error: {text}", file=sys.stderr)
    return 1


def _write_json(path: Path, payload: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")


def _read_dataset(path: Path) -> object:
    with ensure_not_heldout(path).open(encoding="utf-8") as file:
        return json.load(file)


def _app_choice(parser: argparse.ArgumentParser, *, positional: bool = False) -> None:
    """Add --app; with positional, also an optional APP argument that --app must agree with."""
    if positional:
        parser.add_argument("app_pos", nargs="?", metavar="APP", choices=_choices(_app_names()),
                            help="registered app (default: todo)")
    parser.add_argument("--app", choices=_choices(_app_names()), default=None if positional else "todo",
                        help="registered app (default: todo)")


def _resolve_app(parser: argparse.ArgumentParser, args: argparse.Namespace) -> None:
    """Fold the positional APP and --app into args.app; a mismatch is a usage error."""
    if args.app_pos and args.app and args.app_pos != args.app:
        parser.error(f"app {args.app_pos!r} conflicts with --app {args.app}")
    args.app = args.app_pos or args.app or "todo"


def _shortcut_path(raw: str | Path, resolve: Callable[[str | Path], Path]) -> Path:
    """Resolve a bundled-name shortcut; the sealed-set guard sees the path before and after."""
    ensure_not_heldout(raw)
    return ensure_not_heldout(resolve(raw))


def _dataset_path(raw: str | Path, app: str) -> Path:
    return _shortcut_path(raw, lambda value: resolve_dataset(value, app))


def _print_warnings(warnings: Sequence[str]) -> None:
    for warning in warnings:
        print(f"warning: {warning}", file=sys.stderr)


def _add_agent_flags(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--calibration", type=Path, help="calibration report or temperatures JSON")
    parser.add_argument("--reasoning", action="store_true", help="run the reasoning layer")
    parser.add_argument("--known-cases", type=Path, help="known case JSON path for --reasoning")
    parser.add_argument("--search", action="store_true",
                        help="plan search in the reasoning layer (implies --reasoning)")
    parser.add_argument("--search-depth", type=int, default=1,
                        help="maximum plan steps for --search (default: 1)")
    parser.add_argument("--search-width", type=int, default=3,
                        help="candidate and beam width for --search (default: 3)")
    parser.add_argument("--fuzzy-known-cases", action="store_true", help="fuzzy matching for --known-cases")


def _print_json(payload: object) -> None:
    print(json.dumps(payload, indent=2))


# apps / doctor


def _app_names() -> tuple[str, ...]:
    core = _load_core()
    return tuple(core.registry.APP_NAMES) if core is not None else ()


def _backend_names() -> tuple[str, ...]:
    core = _load_core()
    return tuple(core.backend_names()) if core is not None else ()


def _eval_backends() -> tuple[str, ...]:
    return ("oracle", *_backend_names())


def cmd_apps(args: argparse.Namespace) -> int:
    apps = []
    for name in _app_names():
        app = _require_core().registry.get_app(name).app
        apps.append({"name": name, "description": app.description,
                     "tools": [{"name": tool.name, "risk": tool.risk} for tool in app.tools]})
    if args.json:
        _print_json({"apps": apps, "backends": list(_eval_backends())})
        return 0
    for app in apps:
        tools = ", ".join(f"{tool['name']} ({tool['risk']})" for tool in app["tools"])
        print(f"{app['name']}: {app['description']}\n  tools: {tools}")
    print("backends: " + ", ".join(_eval_backends()))
    return 0


def cmd_resources(args: argparse.Namespace) -> int:
    if args.name is not None:
        print(RESOURCE_DIRS[args.name])
    elif args.json:
        _print_json({name: str(path) for name, path in RESOURCE_DIRS.items()})
    else:
        for name, path in RESOURCE_DIRS.items():
            print(f"{name}: {path}")
    return 0


def _mib(size: int) -> str:
    return f"{size / (1 << 20):.0f} MiB"


def _fetch_hint(entry: ModelEntry) -> str:
    from musdk.models import manifest

    alias = manifest.short_alias(entry)
    app = f" {entry.app}" if getattr(entry, "app", None) else ""
    return f"use it: musdk serve{app} --model {alias}  or  musdk eval{app} --model {alias}"


def cmd_models(args: argparse.Namespace) -> int:
    from musdk.models import manifest

    try:
        if args.action == "list":
            entries = [{"name": e.name, "alias": manifest.short_alias(e), "backend": e.backend, "description": e.description,
                        "license": e.license, "license_note": e.license_note, "status": e.status,
                        "download": _mib(e.archive_size), "calibration": e.calibration,
                        "installed": manifest.is_installed(e.name)} for e in manifest.load_manifest().values()]
            if args.json:
                _print_json(entries)
                return 0
            for entry in entries:
                print(f"{entry['name']}  alias {entry['alias']}  backend {entry['backend']}  license {entry['license']}  "
                      f"{entry['status']}  {entry['download']}  {'installed' if entry['installed'] else 'not installed'}")
                print(f"  {entry['description']}")
                if entry["license_note"]:
                    print(f"  license note: {entry['license_note']}")
            return 0
        if args.name is None:
            print(f"error: musdk models {args.action} needs a model name", file=sys.stderr)
            return 2
        entry = manifest.resolve_entry(args.name, app=args.app) or manifest.get_entry(args.name)
        if args.action == "path":
            if not manifest.is_installed(entry.name):
                print(f"error: {entry.name} is not installed; run musdk models fetch {manifest.short_alias(entry)}",
                      file=sys.stderr)
                return 1
            path = manifest.model_dir(entry.name)
            if args.json:
                _print_json({"name": entry.name, "path": str(path), "installed": True})
            else:
                print(path)
            return 0
        if entry.license_note and not args.json:
            print(f"license {entry.license}: {entry.license_note}")
        path = manifest.fetch(entry.name, args.source, args.force)
    except (OSError, ValueError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 1
    hint = _fetch_hint(entry)
    if args.json:
        _print_json({"name": entry.name, "path": str(path), "backend": entry.backend,
                     "description": entry.description, "license": entry.license,
                     "license_note": entry.license_note, "use_it": hint.removeprefix("use it: ")})
        return 0
    print(f"installed {entry.name} at {path}")
    print(hint)
    app_scope = getattr(entry, "app", None)
    if app_scope:
        print(f"note: this model and calibration are fitted for the {app_scope} app only")
    return 0


def _infer_backend(model: Path, artifacts: ModuleType) -> str | None:
    """The one artifact layout the files in model complete, or None when none or several do."""
    matches = [name for name in artifacts.ARTIFACT_LAYOUTS if not artifacts.missing_files(model, name)]
    return matches[0] if len(matches) == 1 else None


def cmd_doctor(args: argparse.Namespace) -> int:
    core = _load_core()
    resources = {name: path.is_dir() for name, path in RESOURCE_DIRS.items()}
    report: dict[str, object] = {
        "python": platform.python_version(),
        "version": version(),
        "package_root": str(PACKAGE_DIR),
        "resources": resources,
        "apps": list(_app_names()),
        "backends": list(_eval_backends()) if core is not None else [],
        "packages": {name: importlib.util.find_spec(name) is not None for name in OPTIONAL_PACKAGES},
    }
    environment_problems = [f"missing resource directory {name}" for name, ok in resources.items() if not ok]
    if core is None:
        environment_problems.append(f"plugin load failed: {_core_error}")
    report["problems"] = environment_problems
    problems: list[str] = []
    warnings: list[str] = []
    model, backend = args.model, args.backend
    if core is not None:
        from musdk.models import artifacts

        if backend is not None:
            layout = artifacts.ARTIFACT_LAYOUTS.get(backend)
            report["backend"] = {"name": backend, "registered": backend in _backend_names(),
                                 "artifact_layout": None if layout is None else list(layout)}
        if model is not None and not model.exists():
            from musdk.models import manifest

            try:  # a manifest name or alias stands for its cache directory
                known = manifest.resolve_entry(str(model), app=args.app, prefer_installed=True)
            except ValueError as error:
                known = None
                problems.append(str(error))
            if known is not None:
                model, backend = manifest.model_dir(known.name), backend or known.backend
        if model is not None:
            if problems:
                pass
            elif not model.is_dir():
                problems.append(f"model directory {model} does not exist")
            else:
                if backend is None and args.verify:
                    backend = _infer_backend(model, artifacts)
                    if backend is None:
                        warnings.append("backend layout could not be inferred, so only checksums.json was "
                                        "checked; pass --backend to check the required files")
                if backend is None:
                    pass
                elif backend in artifacts.ARTIFACT_LAYOUTS:
                    problems += [f"missing {name}" for name in artifacts.missing_files(model, backend)]
                else:
                    warnings.append(f"backend {backend} has no artifact layout, so its files were not checked")
                if args.verify:
                    problems += artifacts.verify_checksums(model)
            report["model"] = {"path": str(model), "backend": backend, "problems": problems,
                               "warnings": warnings}
    if args.json:
        _print_json(report)
    else:
        print(f"musdk {report['version']}, python {report['python']}, package root {PACKAGE_DIR}")
        print("resources: " + ", ".join(f"{name} {'yes' if ok else 'MISSING'}" for name, ok in resources.items()))
        print("apps: " + ", ".join(_app_names()))
        print("backends: " + ", ".join(_eval_backends() if core is not None else ()))
        packages = report["packages"]
        assert isinstance(packages, Mapping)
        print("packages: " + ", ".join(f"{name} {'yes' if ok else 'no'}" for name, ok in packages.items()))
        if environment_problems:
            print("problems: " + "; ".join(environment_problems))
        info = report.get("backend")
        if isinstance(info, Mapping):
            layout_text = ("artifact layout " + ", ".join(info["artifact_layout"]) if info["artifact_layout"]
                           else "no artifact layout")
            print(f"backend {info['name']}: {'registered' if info['registered'] else 'not registered'}, "
                  f"{layout_text}")
        if "model" in report:
            print(f"model {model}: " + ("ok" if not problems else "; ".join(problems)))
            for warning in warnings:
                print(f"warning: {warning}", file=sys.stderr)
    return 1 if problems or environment_problems else 0


# check / eval


def _oracle_summary(report: Mapping[str, object]) -> dict[str, object]:
    records = report["records"]
    assert isinstance(records, list)
    failed = [record for record in records if not record["task_success"]]
    summary: dict[str, object] = {
        "total": report["total"],
        "task_successes": report["task_successes"],
        "wrong_actions": report["wrong_actions"],
        "failed_ids": [record["id"] for record in failed],
    }
    if failed:  # shortcut: the key only appears on failure so a clean report keeps its original shape
        summary["failed_reasons"] = {
            record["id"]: f"expected {record['expected_outcome']}, got {record['outcome']}"
                          + (f" ({record['reason']})" if record.get("reason") else "")
                          + f", {record['wrong_actions']} wrong actions"
            for record in failed}
    return summary


def check_file(path: Path, app: str, today: date | None = None, lexical: bool = False) -> dict[str, object]:
    """Validate one dataset against the app contract and replay it with the oracle (and lexical)."""
    from musdk.eval import evaluate_dataset

    result: dict[str, object] = {"file": str(path), "app": app}
    try:
        path = _dataset_path(path, app)
        result["file"] = str(path)
        dataset = _read_dataset(path)
        result["oracle"] = _oracle_summary(evaluate_dataset(dataset, "oracle", today, app=app))
        if lexical:
            result["lexical"] = _oracle_summary(evaluate_dataset(dataset, "lexical", today, app=app))
    except (OSError, ValueError) as error:
        result.update(valid=False, passed=False, error=str(error))
        return result
    oracle = result["oracle"]
    assert isinstance(oracle, Mapping)
    result["valid"] = True
    result["passed"] = oracle["task_successes"] == oracle["total"] and oracle["wrong_actions"] == 0
    return result


def cmd_check(args: argparse.Namespace) -> int:
    try:
        files = args.files or default_datasets(args.app, all_splits=True)
    except ValueError as error:
        return _print_error(error)
    results = [check_file(path, args.app, args.today, args.lexical) for path in files]
    passed = all(result["passed"] for result in results)
    report = {"passed": passed, "files": results}
    if args.out is not None:
        _write_json(args.out, report)
    if args.json:
        _print_json(report)
        return 0 if passed else 1
    for result in results:
        if not result["valid"]:
            print(f"FAIL {result['file']}: {result['error']}")
            continue
        for name in ("oracle", "lexical"):
            if name in result:
                stats = result[name]
                if name == "lexical":
                    mark, failed = "info", ""
                else:
                    mark = "ok  " if result["passed"] else "FAIL"
                    failed = f", failed {', '.join(stats['failed_ids'])}" if stats["failed_ids"] else ""
                print(f"{mark} {result['file']} {name}: {stats['task_successes']}/{stats['total']} success, "
                      f"{stats['wrong_actions']} wrong actions{failed}")
                if name == "oracle":
                    for record_id, reason in stats.get("failed_reasons", {}).items():
                        print(f"     {record_id}: {reason}")
    return 0 if passed else 1


def cmd_eval(args: argparse.Namespace) -> int:
    from musdk.eval import evaluate_dataset, print_summary
    from musdk.models import manifest

    calibration = thresholds = None
    try:
        path = (ensure_not_heldout(default_datasets(args.app)[0]) if args.file is None
                else _dataset_path(args.file, args.app))
        calibration_file = (None if args.calibration is None
                            else _shortcut_path(args.calibration, resolve_calibration))
        known_cases = (None if args.known_cases is None
                       else _shortcut_path(args.known_cases, resolve_known_cases))
        resolved = manifest.resolve_model_spec(args.model, args.backend, args.app, calibration=calibration_file,
                                               no_calibration=args.no_calibration)
        if resolved is None:
            backend, model_path = args.backend or "oracle", None
            calibration_file = None if args.no_calibration else calibration_file
        else:
            backend, model_path, calibration_file = resolved.backend, resolved.model_path, resolved.calibration
            _print_warnings(resolved.warnings)
        if calibration_file is not None:
            from musdk.eval.calibration import load_calibration_file

            calibration, thresholds = load_calibration_file(ensure_not_heldout(calibration_file))
        report = evaluate_dataset(
            _read_dataset(path), backend, args.today, model_path,
            reasoning=args.reasoning or args.search, known_cases=known_cases, search=args.search,
            search_depth=args.search_depth, search_width=args.search_width,
            fuzzy_known_cases=args.fuzzy_known_cases, calibration=calibration, thresholds=thresholds,
            app=args.app)
    except (OSError, ValueError, ImportError) as error:
        return _print_error(error)
    meta = {"app": args.app, "dataset": str(path), "backend": backend, "model": model_path,
            "calibration": None if calibration_file is None else str(calibration_file)}
    if args.split is not None:
        meta["split"] = args.split
    report = {**meta, **report}
    if args.out is not None:
        _write_json(args.out, report)
    if args.json:
        _print_json(report)
    else:
        print_summary(report)
    return 0


# calibrate


def cmd_calibrate(args: argparse.Namespace) -> int:
    from musdk.backends.registry import build_backend
    from musdk.eval import calibration as cal
    from musdk.eval import validate_dataset
    from musdk.models import manifest

    if args.max_wrong_actions is not None and args.max_wrong_actions < 0:
        print("error: --max-wrong-actions must be non-negative", file=sys.stderr)
        return 1
    if args.backend is None and args.model is None:
        print("error: musdk calibrate needs --backend or --model", file=sys.stderr)
        return 2
    if args.fold is not None and args.folds is None:
        print("error: --fold needs --folds PATH", file=sys.stderr)
        return 2
    fold = args.fold or "calibration"
    try:
        path = (ensure_not_heldout(default_datasets(args.app)[0]) if args.file is None
                else _dataset_path(args.file, args.app))
        resolved = manifest.resolve_model_spec(args.model, args.backend, args.app, allow_calibration=False)
        if resolved is None:
            backend_name, model_path = args.backend, None
        else:
            backend_name, model_path = resolved.backend, resolved.model_path
            _print_warnings(resolved.warnings)
        backend = build_backend(backend_name, model_path)
        today, records = validate_dataset(_read_dataset(path), args.today, args.app)
        if args.folds is not None:
            fold_map = _require_core().load_fold_map(args.folds, expected_ids=[record.id for record in records])
            chosen = fold_map.ids_in(fold)
            records = [record for record in records if record.id in chosen]
    except (OSError, ValueError, ImportError) as error:
        return _print_error(error)
    pairs = cal.collect_calibration_pairs(records, backend, today, app=args.app)
    if not pairs.pairs:
        print("error: no calibration pairs collected", file=sys.stderr)
        for reason in pairs.errors:
            print(f"  {reason}", file=sys.stderr)
        return 1
    fitted = cal.fit_temperatures(pairs.pairs)
    metrics = cal.compare_calibration(pairs.pairs, fitted)
    result = cal.fit_risk_thresholds(records, cal.CalibratedBackend(backend, fitted), today,
                                     max_wrong_actions=args.max_wrong_actions, app=args.app)
    # The report shape is the one `python -m musdk.eval.calibration --json` prints, which
    # load_calibration_file reads back for --calibration.
    report = {"app": args.app, "dataset": str(path), "model": model_path,
              **({"folds": str(args.folds), "fold": fold} if args.folds is not None else {}),
              **cal._report(pairs, fitted, metrics, result, backend.name)}
    if args.out is not None:
        _write_json(args.out, report)
    if args.json:
        _print_json(report)
    else:
        cal._print_report(report)
    if args.max_wrong_actions is not None and not result.feasible:
        print(f"warning: --max-wrong-actions {args.max_wrong_actions} is infeasible: the safest thresholds "
              f"still make {result.wrong_actions} wrong actions, so they are not a safe fit", file=sys.stderr)
        return 1
    return 0


# teacher / export


def cmd_teacher(args: argparse.Namespace) -> int:
    from musdk.eval import teacher

    try:
        argv = ["--app", args.app, "--count", str(args.count)]
        if args.print_prompt:
            argv.append("--print-prompt")
        elif args.validate is not None:
            argv += ["--validate", str(ensure_not_heldout(args.validate))]
        else:
            argv.append("--generate")
        for flag, value in (("--out", args.out), ("--base-url", args.base_url), ("--model", args.model)):
            if value is not None:
                argv += [flag, str(value)]
        return teacher.main(argv)
    except ValueError as error:
        return _print_error(error)


def cmd_export(args: argparse.Namespace) -> int:
    from musdk.eval import training_data

    try:
        argv = ["--app", args.app, "--out", str(args.out), "--summary"]
        for path in args.files:
            argv += ["--file", str(ensure_not_heldout(path))]
        return training_data.main(argv)
    except ValueError as error:
        return _print_error(error)


def cmd_known_cases(args: argparse.Namespace) -> int:
    try:
        paths = [str(ensure_not_heldout(path)) for path in args.files]
        out = ensure_not_heldout(args.out)
        from musdk.tools import build_known_cases

        return build_known_cases.main(["--app", args.app, "--out", str(out), *paths])
    except (OSError, ValueError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 1


# build-onnx


def onnx_command(args: argparse.Namespace) -> list[str]:
    options = {"block_size": args.block_size, "accuracy_level": args.accuracy_level, "keep_work": args.keep_work}
    return _require_core().adapters.get_model_adapter(args.family).build_onnx_command(args.checkpoint, args.out, options, args.python)


def _file_stamp(path: Path) -> tuple[int, int, int]:
    stat = path.stat()
    return (stat.st_ino, stat.st_mtime_ns, stat.st_size)


def _dir_stamps(root: Path) -> dict[str, tuple[int, int, int]]:
    return {
        path.relative_to(root).as_posix(): _file_stamp(path)
        for path in root.rglob("*")
        if path.is_file()
    }


def cmd_build_onnx(args: argparse.Namespace) -> int:
    from musdk.models import artifacts

    command = onnx_command(args)
    print("+ " + shlex.join(command))
    if args.dry_run:
        return 0
    adapter = _require_core().adapters.get_model_adapter(args.family)
    expected = {name for layout in adapter.artifact_layouts.values() for name in layout}
    before = _dir_stamps(args.out) if args.out.is_dir() else {}
    try:
        completed = subprocess.run(command, check=False)
    except OSError as error:
        print(f"error: could not run {args.python}: {error}", file=sys.stderr)
        return 1
    if completed.returncode != 0:
        return completed.returncode
    missing = [name for layout in adapter.artifact_layouts.values() for name in layout
               if not (args.out / name).is_file()]
    if missing:
        print(f"error: {args.out} is missing {', '.join(missing)}", file=sys.stderr)
        return 1
    checksums = artifacts.artifact_checksums(args.out)
    stale = sorted(
        name for name in checksums
        if name not in expected and name in before and _file_stamp(args.out / name) == before[name]
    )
    if stale:
        checksum_path = args.out / artifacts.CHECKSUM_FILE
        _write_json(checksum_path, {name: digest for name, digest in checksums.items() if name not in stale})
        print(f"warning: left pre-existing file(s) out of {artifacts.CHECKSUM_FILE}: {', '.join(stale)}",
              file=sys.stderr)
    else:
        checksum_path = artifacts.write_checksums(args.out)
    print(f"wrote {checksum_path}")
    return 0


# gate


def cmd_gate(args: argparse.Namespace) -> int:
    mode = args.mode or ("compression" if args.max_accuracy_drop is not None else "strict")
    try:
        from musdk.tools import promotion_gate as gate

        result = gate.evaluate_gate(gate.load_report(args.champion), gate.load_report(args.candidate),
                                    args.split, mode=args.mode, max_accuracy_drop=args.max_accuracy_drop)
        report = {"passed": result.passed, "failures": list(result.failures), "details": list(result.details),
                  "champion": str(args.champion), "candidate": str(args.candidate), "mode": mode}
    except (OSError, ValueError) as error:
        report = {"passed": False, "failures": [str(error)], "details": [],
                  "champion": str(args.champion), "candidate": str(args.candidate), "mode": mode}
    if args.out is not None:
        _write_json(args.out, report)
    if args.json:
        _print_json(report)
    else:
        print("PASS" if report["passed"] else "FAIL")
        for line in [*report["failures"], *report["details"]]:
            print(f"- {line}")
    return 0 if report["passed"] else 1


# serve


def launch_web(agent: object, session_file: Path | None,
               launch_kwargs: Mapping[str, object] | None = None) -> None:
    import gradio as gr

    from musdk.runtime import web
    from musdk.runtime.session_store import SessionStoreError

    theme = gr.themes.Default(font=["system-ui", "sans-serif"], font_mono=["ui-monospace", "monospace"])
    try:
        page = web.build(agent, session_file)
    except SessionStoreError as error:
        raise SystemExit(f"Could not load session file: {error}") from error
    page.launch(theme=theme, **(launch_kwargs or {}))


def cmd_serve(args: argparse.Namespace, web_argv: Sequence[str]) -> int:
    try:
        from musdk.runtime import web

        options = web.choose_web_options(list(web_argv))
        for path in (options.calibration, options.known_cases, options.session_file):
            if path is not None:
                ensure_not_heldout(path)
        agent = web.prepare_agent(options)
    except (OSError, ValueError, ImportError) as error:
        return _print_error(error)
    _print_warnings(options.warnings)
    print(web.format_startup_summary(options))
    try:
        launch_web(agent, options.session_file, web.launch_kwargs(options))
    except ImportError as error:
        print(f"error: {error}. The chat demo needs the demo extra: pip install 'musdk-ai[demo]'", file=sys.stderr)
        return 1
    return 0


# pipeline


def _find_ui_script() -> Path | None:
    """ui/app.py in a source checkout: next to the package, else under the working directory."""
    for root in (PACKAGE_DIR.parents[1], Path.cwd()):
        script = root / "ui" / "app.py"
        if script.is_file():
            return script
    return None


def cmd_ui(_args: argparse.Namespace, ui_argv: Sequence[str]) -> int:
    script = _find_ui_script()
    if script is None:
        print("error: musdk ui needs a source checkout (ui/app.py); use musdk serve for the chat demo",
              file=sys.stderr)
        return 1
    try:
        spec = importlib.util.spec_from_file_location("musdk_ui_app", script)
        assert spec is not None and spec.loader is not None
        module = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = module
        if str(script.parent) not in sys.path:
            sys.path.insert(0, str(script.parent))
        spec.loader.exec_module(module)
        return int(module.main(list(ui_argv)) or 0)
    except (OSError, ImportError) as error:
        return _print_error(error)


def cmd_pipeline(args: argparse.Namespace) -> int:
    from musdk import pipeline

    def stage_list(raw: str | None) -> tuple[str, ...] | None:
        return None if raw is None else tuple(name.strip() for name in raw.split(",") if name.strip())

    if args.recipe_pos and args.recipe and args.recipe_pos != args.recipe:
        print(f"error: recipe {args.recipe_pos!r} conflicts with --recipe {args.recipe}", file=sys.stderr)
        return 2
    raw = args.recipe_pos or args.recipe
    if raw is None:
        print("error: musdk pipeline needs a recipe: musdk pipeline RECIPE", file=sys.stderr)
        return 2
    only = stage_list(args.only)
    if args.only is not None and not only:
        print("error: --only needs at least one stage name", file=sys.stderr)
        return 2
    try:
        recipe = _shortcut_path(raw, resolve_recipe)
        return pipeline.run_recipe(recipe, only=only, skip=stage_list(args.skip) or (),
                                   dry_run=args.dry_run, out=args.out)
    except (OSError, ValueError, ImportError) as error:
        return _print_error(error)


def build_parser() -> argparse.ArgumentParser:
    _load_core()
    parser = argparse.ArgumentParser(prog="musdk", description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--version", action="version", version=f"musdk {version()}")
    commands = parser.add_subparsers(dest="command", required=True, metavar="COMMAND")

    apps = commands.add_parser("apps", help="list registered apps, their tools and the backends")
    apps.add_argument("--json", action="store_true")
    apps.set_defaults(handler=cmd_apps)

    resources = commands.add_parser("resources", help="print where the bundled datasets, configs, recipes and "
                                                      "examples are installed")
    resources.add_argument("name", nargs="?", choices=tuple(RESOURCE_DIRS), help="print only this path")
    resources.add_argument("--json", action="store_true")
    resources.set_defaults(handler=cmd_resources)

    models = commands.add_parser("models", help="list the known model artifacts, fetch one into the user cache")
    models.add_argument("action", choices=("list", "fetch", "path"))
    models.add_argument("name", nargs="?", help="model name or alias from musdk models list")
    models.add_argument("--from", dest="source", metavar="ARCHIVE",
                        help="fetch from this archive path or URL instead of the manifest URL")
    models.add_argument("--app", choices=_choices(_app_names()), help="pick the model fitted for this app")
    models.add_argument("--force", action="store_true", help="replace an installed copy")
    models.add_argument("--json", action="store_true")
    models.set_defaults(handler=cmd_models)

    doctor = commands.add_parser("doctor", help="check the environment and an optional model directory")
    doctor.add_argument("--model", type=Path, help="model artifact directory, or a name from musdk models list")
    doctor.add_argument("--app", choices=_choices(_app_names()), help="app that picks between model aliases")
    doctor.add_argument("--backend", choices=_choices(_doctor_backends()),
                        help="registered backend; its artifact layout is checked when it has one")
    doctor.add_argument("--verify", action="store_true", help="verify the model's checksums.json")
    doctor.add_argument("--json", action="store_true")
    doctor.set_defaults(handler=cmd_doctor)

    check = commands.add_parser("check", help="validate datasets against an app contract with the oracle")
    _app_choice(check, positional=True)
    check.add_argument("--file", action="append", type=Path, dest="files",
                       help="labelled dataset JSON or split name (dev, stress); repeat for several "
                            "(default: the bundled dev and stress sets)")
    check.add_argument("--today", type=date.fromisoformat, help="override the dataset reference_date")
    check.add_argument("--lexical", action="store_true", help="also run the word-overlap smoke backend")
    check.add_argument("--out", type=Path, help="write the check report JSON here")
    check.add_argument("--json", action="store_true")
    check.set_defaults(handler=cmd_check)

    evaluate = commands.add_parser("eval", help="run an app agent on a labelled dataset")
    _app_choice(evaluate, positional=True)
    evaluate.add_argument("--file", type=Path, help="dataset JSON or split name (default: the bundled dev set)")
    evaluate.add_argument("--backend", choices=_choices(_eval_backends()),
                          help="decision backend (default: oracle, or the model's own)")
    evaluate.add_argument("--model", help="model path, or a manifest model name or alias")
    evaluate.add_argument("--no-calibration", action="store_true", help="skip the model's bundled calibration")
    evaluate.add_argument("--today", type=date.fromisoformat, help="override the dataset reference_date")
    _add_agent_flags(evaluate)
    evaluate.add_argument("--split", help="split name stored in the report, for musdk gate")
    evaluate.add_argument("--out", type=Path, help="write the full report JSON here")
    evaluate.add_argument("--json", action="store_true")
    evaluate.set_defaults(handler=cmd_eval)

    calibrate = commands.add_parser("calibrate", help="fit temperatures and risk thresholds on dev data")
    _app_choice(calibrate, positional=True)
    calibrate.add_argument("--file", type=Path, help="labelled dev dataset JSON (default: the bundled dev set)")
    calibrate.add_argument("--backend", choices=_choices(_backend_names()),
                           help="registered backend (needed unless --model is a manifest model)")
    calibrate.add_argument("--model", help="model path, or a manifest model name or alias")
    calibrate.add_argument("--today", type=date.fromisoformat, help="override the dataset reference_date")
    calibrate.add_argument("--max-wrong-actions", type=int, metavar="INT", help="wrong-action budget")
    calibrate.add_argument("--folds", type=Path, metavar="PATH", help="fold map JSON; fit on one fold only")
    calibrate.add_argument("--fold", choices=("tuning", "calibration"),
                           help="fold to fit on (default: calibration; needs --folds)")
    calibrate.add_argument("--out", type=Path, help="write the calibration config JSON here")
    calibrate.add_argument("--json", action="store_true")
    calibrate.set_defaults(handler=cmd_calibrate)

    teacher = commands.add_parser("teacher", help="print the teacher prompt, validate or generate a batch")
    _app_choice(teacher)
    action = teacher.add_mutually_exclusive_group(required=True)
    action.add_argument("--print-prompt", action="store_true")
    action.add_argument("--validate", type=Path, metavar="PATH", help="validate a teacher JSON batch")
    action.add_argument("--generate", action="store_true", help="call an OpenAI-compatible endpoint")
    teacher.add_argument("--count", type=int, default=20, help="requests to ask for (default: 20)")
    teacher.add_argument("--out", type=Path, help="output path for --generate")
    teacher.add_argument("--base-url", help="API base URL for --generate (key in TEACHER_API_KEY)")
    teacher.add_argument("--model", help="teacher model name for --generate")
    teacher.set_defaults(handler=cmd_teacher)

    export = commands.add_parser("export", help="export decision examples from labelled datasets")
    _app_choice(export)
    export.add_argument("--file", required=True, action="append", type=Path, dest="files",
                        help="labelled dataset JSON; repeat for several")
    export.add_argument("--out", required=True, type=Path, help="output JSONL path")
    export.set_defaults(handler=cmd_export)

    known = commands.add_parser("known-cases", help="build a known-case store from labelled datasets")
    _app_choice(known)
    known.add_argument("--file", required=True, action="append", type=Path, dest="files",
                       help="labelled dataset JSON; repeat for several")
    known.add_argument("--out", required=True, type=Path, help="output known-case JSON path")
    known.set_defaults(handler=cmd_known_cases)

    onnx = commands.add_parser("build-onnx", help="build a weight-only int8 ONNX artifact directory")
    onnx.add_argument("--family", required=True, choices=_choices(_adapter_names()))
    onnx.add_argument("--checkpoint", required=True, type=Path, help="fine-tuned checkpoint directory")
    onnx.add_argument("--out", required=True, type=Path, help="artifact output directory")
    onnx.add_argument("--block-size", type=_positive_int, default=32, help="crivo quantizer block size (default: 32)")
    onnx.add_argument("--accuracy-level", type=int, default=4, help="crivo MatMulNBits accuracy (default: 4)")
    onnx.add_argument("--keep-work", action="store_true", help="laya: keep the temporary fp32 export")
    onnx.add_argument("--python", default=sys.executable, help="interpreter with torch and onnx installed")
    onnx.add_argument("--dry-run", action="store_true", help="print the build command only")
    onnx.set_defaults(handler=cmd_build_onnx)

    gate = commands.add_parser("gate", help="compare champion and candidate eval reports")
    gate.add_argument("--champion", required=True, type=Path)
    gate.add_argument("--candidate", required=True, type=Path)
    gate.add_argument("--split", default="validation", help="split name for a single-records report")
    gate.add_argument("--mode", choices=("strict", "compression"), help="default strict")
    gate.add_argument("--max-accuracy-drop", type=int, help="allowed drop in requests (implies compression)")
    gate.add_argument("--out", type=Path, help="write the gate result JSON here")
    gate.add_argument("--json", action="store_true")
    gate.set_defaults(handler=cmd_gate)

    commands.add_parser(
        "serve", add_help=False,
        help="local chat demo; takes the flags of python -m musdk.runtime.web (musdk serve --help)",
    ).set_defaults(handler=cmd_serve)

    commands.add_parser(
        "ui", add_help=False,
        help="desktop demo from a source checkout; takes the flags of ui/app.py (musdk ui --help)",
    ).set_defaults(handler=cmd_ui)

    pipe = commands.add_parser("pipeline", help="run a JSON recipe: check, export, known-cases, mix, rows, "
                                                "train, calibrate, eval, gate, build-onnx")
    pipe.add_argument("recipe_pos", nargs="?", metavar="RECIPE", help="recipe path or bundled name (todo-smoke)")
    pipe.add_argument("--recipe", help="recipe path or bundled name; same as the positional RECIPE")
    pipe.add_argument("--only", help="comma-separated stages to run")
    pipe.add_argument("--skip", help="comma-separated stages to skip")
    pipe.add_argument("--dry-run", action="store_true", help="print the stage commands only")
    pipe.add_argument("--out", type=Path, help="provenance JSON path (default: <workdir>/provenance.json)")
    pipe.set_defaults(handler=cmd_pipeline)
    return parser


def _positive_int(raw: str) -> int:
    value = int(raw)
    if value <= 0:
        raise argparse.ArgumentTypeError(f"must be greater than 0, got {value}")
    return value


def _adapter_names() -> tuple[str, ...]:
    core = _load_core()
    return tuple(core.adapters.model_adapter_names()) if core is not None else ()


def _doctor_backends() -> tuple[str, ...]:
    """Every artifact layout, then the registered backends that have none (plugins, lexical)."""
    if _load_core() is None:
        return ()
    from musdk.models.artifacts import ARTIFACT_LAYOUTS

    return (*ARTIFACT_LAYOUTS, *(name for name in _backend_names() if name not in ARTIFACT_LAYOUTS))


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args, extra = parser.parse_known_args(argv)
    if args.command not in _NO_REGISTRY_COMMANDS and _load_core() is None:
        print(f"error: {_core_error}", file=sys.stderr)
        return 1
    if args.command == "serve":
        return cmd_serve(args, extra)
    if args.command == "ui":
        return cmd_ui(args, extra)
    if "app_pos" in args:
        _resolve_app(parser, args)
    if extra:
        parser.error(f"unrecognized arguments: {' '.join(extra)}")
    return args.handler(args)


if __name__ == "__main__":
    sys.exit(main())
