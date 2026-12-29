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
import shlex
import subprocess
import sys
from collections.abc import Mapping, Sequence
from datetime import date
from pathlib import Path

from musdk.backends.registry import backend_names
from musdk.contract import registry
from musdk.eval.folds import ensure_not_heldout
from musdk.models.adapters import get_model_adapter, model_adapter_names
from musdk.resources import PACKAGE_DIR, RESOURCE_DIRS

OPTIONAL_PACKAGES = ("numpy", "onnxruntime", "tokenizers", "gradio", "torch", "transformers", "onnx",
                     "safetensors")


def version() -> str:
    try:
        return importlib.metadata.version("musdk-ai")
    except importlib.metadata.PackageNotFoundError:
        return "unknown"


def _write_json(path: Path, payload: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")


def _read_dataset(path: Path) -> object:
    with ensure_not_heldout(path).open(encoding="utf-8") as file:
        return json.load(file)


def _app_choice(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--app", choices=registry.APP_NAMES, default="todo",
                        help="registered app (default: todo)")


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


def _eval_backends() -> tuple[str, ...]:
    return ("oracle", *backend_names())


def cmd_apps(args: argparse.Namespace) -> int:
    apps = []
    for name in registry.APP_NAMES:
        app = registry.get_app(name).app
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


def cmd_models(args: argparse.Namespace) -> int:
    from musdk.models import manifest

    try:
        if args.action == "list":
            entries = [{"name": e.name, "backend": e.backend, "license": e.license, "status": e.status,
                        "download": _mib(e.archive_size), "calibration": e.calibration,
                        "installed": manifest.is_installed(e.name)} for e in manifest.load_manifest().values()]
            if args.json:
                _print_json(entries)
            for entry in () if args.json else entries:
                print(f"{entry['name']}  backend {entry['backend']}  license {entry['license']}  "
                      f"{entry['status']}  {entry['download']}  {'installed' if entry['installed'] else 'not installed'}")
            return 0
        if args.name is None:
            print(f"error: musdk models {args.action} needs a model name", file=sys.stderr)
            return 2
        if args.action == "path":
            entry = manifest.get_entry(args.name)
            if not manifest.is_installed(entry.name):
                print(f"error: {entry.name} is not installed; run musdk models fetch {entry.name}", file=sys.stderr)
                return 1
            print(manifest.model_dir(entry.name))
            return 0
        entry = manifest.get_entry(args.name)
        if entry.license_note:
            print(f"license {entry.license}: {entry.license_note}")
        path = manifest.fetch(args.name, args.source, args.force)
    except (OSError, ValueError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 1
    print(f"installed {entry.name} at {path}")
    if entry.calibration:
        print(f"use it: --backend {entry.backend} --model {path} --calibration "
              f"{RESOURCE_DIRS['configs'] / entry.calibration}")
    return 0


def cmd_doctor(args: argparse.Namespace) -> int:
    from musdk.models import artifacts


    report: dict[str, object] = {
        "python": platform.python_version(),
        "version": version(),
        "package_root": str(PACKAGE_DIR),
        "resources": {name: path.is_dir() for name, path in RESOURCE_DIRS.items()},
        "apps": list(registry.APP_NAMES),
        "backends": list(_eval_backends()),
        "packages": {name: importlib.util.find_spec(name) is not None for name in OPTIONAL_PACKAGES},
    }
    problems: list[str] = []
    model, backend = args.model, args.backend
    if model is not None and not model.exists():
        from musdk.models import manifest

        known = manifest.load_manifest().get(str(model))  # a manifest name stands for its cache directory
        if known is not None:
            model, backend = manifest.model_dir(known.name), backend or known.backend
    if model is not None:
        if not model.is_dir():
            problems.append(f"model directory {model} does not exist")
        elif backend is not None:
            problems += [f"missing {name}" for name in artifacts.missing_files(model, backend)]
        if args.verify and model.is_dir():
            problems += artifacts.verify_checksums(model)
        report["model"] = {"path": str(model), "backend": backend, "problems": problems}
    if args.json:
        _print_json(report)
    else:
        print(f"musdk {report['version']}, python {report['python']}, package root {PACKAGE_DIR}")
        resources = report["resources"]
        assert isinstance(resources, Mapping)
        print("resources: " + ", ".join(f"{name} {'yes' if ok else 'MISSING'}" for name, ok in resources.items()))
        print("apps: " + ", ".join(registry.APP_NAMES))
        print("backends: " + ", ".join(_eval_backends()))
        packages = report["packages"]
        assert isinstance(packages, Mapping)
        print("packages: " + ", ".join(f"{name} {'yes' if ok else 'no'}" for name, ok in packages.items()))
        if model is not None:
            print(f"model {model}: " + ("ok" if not problems else "; ".join(problems)))
    return 1 if problems else 0


# check / eval


def _oracle_summary(report: Mapping[str, object]) -> dict[str, object]:
    records = report["records"]
    assert isinstance(records, list)
    return {
        "total": report["total"],
        "task_successes": report["task_successes"],
        "wrong_actions": report["wrong_actions"],
        "failed_ids": [record["id"] for record in records if not record["task_success"]],
    }


def check_file(path: Path, app: str, today: date | None = None, lexical: bool = False) -> dict[str, object]:
    """Validate one dataset against the app contract and replay it with the oracle (and lexical)."""
    from musdk.eval import evaluate_dataset

    result: dict[str, object] = {"file": str(path), "app": app}
    try:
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
    results = [check_file(path, args.app, args.today, args.lexical) for path in args.files]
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
    return 0 if passed else 1


def cmd_eval(args: argparse.Namespace) -> int:
    from musdk.eval import evaluate_dataset, print_summary

    calibration = thresholds = None
    try:
        if args.calibration is not None:
            from musdk.eval.calibration import load_calibration_file

            calibration, thresholds = load_calibration_file(args.calibration)
        report = evaluate_dataset(
            _read_dataset(args.file), args.backend, args.today, args.model,
            reasoning=args.reasoning or args.search, known_cases=args.known_cases, search=args.search,
            search_depth=args.search_depth, search_width=args.search_width,
            fuzzy_known_cases=args.fuzzy_known_cases, calibration=calibration, thresholds=thresholds,
            app=args.app)
    except (OSError, ValueError, ImportError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 1
    meta = {"app": args.app, "dataset": str(args.file), "backend": args.backend, "model": args.model,
            "calibration": None if args.calibration is None else str(args.calibration)}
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

    if args.max_wrong_actions is not None and args.max_wrong_actions < 0:
        print("error: --max-wrong-actions must be non-negative", file=sys.stderr)
        return 1
    try:
        backend = build_backend(args.backend, args.model)
        today, records = validate_dataset(_read_dataset(args.file), args.today, args.app)
    except (OSError, ValueError, ImportError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 1
    pairs = cal.collect_calibration_pairs(records, backend, today, app=args.app)
    if not pairs.pairs:
        print("error: no calibration pairs collected", file=sys.stderr)
        return 1
    fitted = cal.fit_temperatures(pairs.pairs)
    metrics = cal.compare_calibration(pairs.pairs, fitted)
    result = cal.fit_risk_thresholds(records, cal.CalibratedBackend(backend, fitted), today,
                                     max_wrong_actions=args.max_wrong_actions, app=args.app)
    # The report shape is the one `python -m musdk.eval.calibration --json` prints, which
    # load_calibration_file reads back for --calibration.
    report = {"app": args.app, "dataset": str(args.file), "model": args.model,
              **cal._report(pairs, fitted, metrics, result, backend.name)}
    if args.out is not None:
        _write_json(args.out, report)
    if args.json:
        _print_json(report)
    else:
        cal._print_report(report)
    return 0


# teacher / export


def cmd_teacher(args: argparse.Namespace) -> int:
    from musdk.eval import teacher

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


def cmd_export(args: argparse.Namespace) -> int:
    from musdk.eval import training_data

    argv = ["--app", args.app, "--out", str(args.out), "--summary"]
    for path in args.files:
        argv += ["--file", str(ensure_not_heldout(path))]
    return training_data.main(argv)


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
    return get_model_adapter(args.family).build_onnx_command(args.checkpoint, args.out, options, args.python)


def cmd_build_onnx(args: argparse.Namespace) -> int:
    from musdk.models import artifacts


    command = onnx_command(args)
    print("+ " + shlex.join(command))
    if args.dry_run:
        return 0
    completed = subprocess.run(command, check=False)
    if completed.returncode != 0:
        return completed.returncode
    missing = [name for layout in get_model_adapter(args.family).artifact_layouts.values() for name in layout
               if not (args.out / name).is_file()]
    if missing:
        print(f"error: {args.out} is missing {', '.join(missing)}", file=sys.stderr)
        return 1
    print(f"wrote {artifacts.write_checksums(args.out)}")
    return 0


# gate


def cmd_gate(args: argparse.Namespace) -> int:
    try:
        from musdk.tools import promotion_gate as gate

        result = gate.evaluate_gate(gate.load_report(args.champion), gate.load_report(args.candidate),
                                    args.split, mode=args.mode, max_accuracy_drop=args.max_accuracy_drop)
        report = {"passed": result.passed, "failures": list(result.failures), "details": list(result.details),
                  "champion": str(args.champion), "candidate": str(args.candidate), "mode": args.mode}
    except (OSError, ValueError) as error:
        report = {"passed": False, "failures": [str(error)], "details": [],
                  "champion": str(args.champion), "candidate": str(args.candidate), "mode": args.mode}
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


def launch_web(agent: object, session_file: Path | None) -> None:
    import gradio as gr

    from musdk.runtime import web
    from musdk.runtime.session_store import SessionStoreError

    theme = gr.themes.Default(font=["system-ui", "sans-serif"], font_mono=["ui-monospace", "monospace"])
    try:
        page = web.build(agent, session_file)
    except SessionStoreError as error:
        raise SystemExit(f"Could not load session file: {error}") from error
    page.launch(theme=theme)


def cmd_serve(args: argparse.Namespace, web_argv: Sequence[str]) -> int:
    try:
        from musdk.runtime import web

        options = web.choose_web_options(list(web_argv))
        agent = web.prepare_agent(options)
    except (OSError, ValueError, ImportError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 1
    try:
        launch_web(agent, options.session_file)
    except ImportError as error:
        print(f"error: {error}. The chat demo needs the demo extra: pip install 'musdk-ai[demo]'", file=sys.stderr)
        return 1
    return 0


# pipeline


def cmd_pipeline(args: argparse.Namespace) -> int:
    from musdk import pipeline

    def stage_list(raw: str | None) -> tuple[str, ...] | None:
        return None if raw is None else tuple(name.strip() for name in raw.split(",") if name.strip())

    try:
        return pipeline.run_recipe(args.recipe, only=stage_list(args.only), skip=stage_list(args.skip) or (),
                                   dry_run=args.dry_run, out=args.out)
    except (OSError, ValueError, ImportError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 1


def build_parser() -> argparse.ArgumentParser:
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
    models.add_argument("name", nargs="?", help="model name from musdk models list")
    models.add_argument("--from", dest="source", metavar="ARCHIVE",
                        help="fetch from this archive path or URL instead of the manifest URL")
    models.add_argument("--force", action="store_true", help="replace an installed copy")
    models.add_argument("--json", action="store_true")
    models.set_defaults(handler=cmd_models)

    doctor = commands.add_parser("doctor", help="check the environment and an optional model directory")
    doctor.add_argument("--model", type=Path, help="model artifact directory, or a name from musdk models list")
    doctor.add_argument("--backend", choices=_artifact_layouts(), help="artifact layout to expect")
    doctor.add_argument("--verify", action="store_true", help="verify the model's checksums.json")
    doctor.add_argument("--json", action="store_true")
    doctor.set_defaults(handler=cmd_doctor)

    check = commands.add_parser("check", help="validate datasets against an app contract with the oracle")
    _app_choice(check)
    check.add_argument("--file", required=True, action="append", type=Path, dest="files",
                       help="labelled dataset JSON; repeat for several")
    check.add_argument("--today", type=date.fromisoformat, help="override the dataset reference_date")
    check.add_argument("--lexical", action="store_true", help="also run the word-overlap smoke backend")
    check.add_argument("--out", type=Path, help="write the check report JSON here")
    check.add_argument("--json", action="store_true")
    check.set_defaults(handler=cmd_check)

    evaluate = commands.add_parser("eval", help="run an app agent on a labelled dataset")
    _app_choice(evaluate)
    evaluate.add_argument("--file", required=True, type=Path, help="dev or stress dataset JSON")
    evaluate.add_argument("--backend", choices=_eval_backends(), default="oracle", help="decision backend")
    evaluate.add_argument("--model", help="model path or id passed to the backend")
    evaluate.add_argument("--today", type=date.fromisoformat, help="override the dataset reference_date")
    _add_agent_flags(evaluate)
    evaluate.add_argument("--split", help="split name stored in the report, for musdk gate")
    evaluate.add_argument("--out", type=Path, help="write the full report JSON here")
    evaluate.add_argument("--json", action="store_true")
    evaluate.set_defaults(handler=cmd_eval)

    calibrate = commands.add_parser("calibrate", help="fit temperatures and risk thresholds on dev data")
    _app_choice(calibrate)
    calibrate.add_argument("--file", required=True, type=Path, help="labelled dev dataset JSON")
    calibrate.add_argument("--backend", required=True, choices=backend_names())
    calibrate.add_argument("--model", help="model path or id passed to the backend")
    calibrate.add_argument("--today", type=date.fromisoformat, help="override the dataset reference_date")
    calibrate.add_argument("--max-wrong-actions", type=int, metavar="INT", help="wrong-action budget")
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
    onnx.add_argument("--family", required=True, choices=model_adapter_names())
    onnx.add_argument("--checkpoint", required=True, type=Path, help="fine-tuned checkpoint directory")
    onnx.add_argument("--out", required=True, type=Path, help="artifact output directory")
    onnx.add_argument("--block-size", type=int, default=32, help="crivo quantizer block size (default: 32)")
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

    pipe = commands.add_parser("pipeline", help="run a JSON recipe: check, export, known-cases, mix, rows, "
                                                "train, calibrate, eval, gate, build-onnx")
    pipe.add_argument("--recipe", required=True, type=Path)
    pipe.add_argument("--only", help="comma-separated stages to run")
    pipe.add_argument("--skip", help="comma-separated stages to skip")
    pipe.add_argument("--dry-run", action="store_true", help="print the stage commands only")
    pipe.add_argument("--out", type=Path, help="provenance JSON path (default: <workdir>/provenance.json)")
    pipe.set_defaults(handler=cmd_pipeline)
    return parser


def _artifact_layouts() -> tuple[str, ...]:
    from musdk.models.artifacts import ARTIFACT_LAYOUTS

    return tuple(ARTIFACT_LAYOUTS)


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args, extra = parser.parse_known_args(argv)
    if args.command == "serve":
        return cmd_serve(args, extra)
    if extra:
        parser.error(f"unrecognized arguments: {' '.join(extra)}")
    return args.handler(args)


if __name__ == "__main__":
    sys.exit(main())
