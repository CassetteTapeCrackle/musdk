"""Run a JSON recipe through the musdk stages in a fixed order and write a provenance record.

Stages run in STAGES order. A stage runs only when the recipe configures it and --only/--skip
select it. Every stage is a list of explicit commands: ``musdk ...`` commands run in process
through musdk.cli.main. The mix, rows and train stages run subprocesses: the model adapter
named by the recipe's ``model_adapter`` builds the rows and train commands, and a recipe without one
keeps running ``train.command`` as before. The first failing command stops the run. Paths in a recipe are relative to the working directory.
The recipe schema is documented in docs/sdk-guide.md. $MUSDK_DATA, $MUSDK_CONFIGS, $MUSDK_EXAMPLES and $MUSDK_RECIPES in a recipe stand for the installed resource directories.
"""

from __future__ import annotations

import json
import os
import platform
import shlex
import subprocess
import sys
import time
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path

from musdk.eval.folds import ensure_not_heldout
from musdk.models.adapters import get_model_adapter
from musdk.models.artifacts import CHECKSUM_FILE, sha256_file
from musdk.resources import expand_recipe_tokens

STAGES = ("check", "export", "known-cases", "mix", "rows", "train", "calibrate", "eval", "gate", "build-onnx")
_RECIPE_SECTION_BY_STAGE = {"export": "export", "known-cases": "known_cases", "mix": "mix", "rows": "rows",
                            "train": "train", "calibrate": "calibrate", "eval": "eval", "gate": "gate",
                            "build-onnx": "onnx"}
_ENVIRONMENT = ("MUSDK_APPS", "MUSDK_BACKENDS", "MUSDK_MODELS")
_EVAL_FLAGS = (("reasoning", "--reasoning"), ("search", "--search"),
               ("fuzzy_known_cases", "--fuzzy-known-cases"))


@dataclass(frozen=True)
class Stage:
    name: str
    commands: tuple[tuple[str, ...], ...]
    outputs: tuple[str, ...] = ()
    runner: str = "musdk"
    error: str | None = None  # a configuration problem found while planning, recorded when the stage runs


@dataclass
class StageRecord:
    name: str
    status: str
    commands: list[str] = field(default_factory=list)
    outputs: list[str] = field(default_factory=list)
    seconds: float = 0.0
    metrics: dict[str, object] = field(default_factory=dict)
    error: str | None = None


_PATH_KEYS = frozenset({"workdir", "splits", "files", "file", "input", "inputs", "out", "out_dir", "outputs",
                        "data", "eval_data", "stage2_data", "base", "checkpoint", "calibration", "known_cases",
                        "champion", "command", "options", "model"})


def _path_strings(value: object, key: str | None = None) -> Iterable[str]:
    """Strings held under path-bearing recipe keys; a name such as "no-heldout-leak" is not one."""
    if isinstance(value, str):
        if key in _PATH_KEYS:
            yield value
    elif isinstance(value, Mapping):
        for name, item in value.items():
            yield from _path_strings(item, name if name in _PATH_KEYS else key)
    elif isinstance(value, list):
        for item in value:
            yield from _path_strings(item, key)


def load_recipe(path: Path | str) -> dict[str, object]:
    recipe = json.loads(expand_recipe_tokens(Path(path).read_text(encoding="utf-8")))
    if not isinstance(recipe, dict):
        raise ValueError(f"{path}: recipe must be a JSON object")  # noqa: TRY004
    for key in ("name", "app"):
        if not isinstance(recipe.get(key), str) or not recipe[key]:
            raise ValueError(f"{path}: recipe needs a non-empty string {key!r}")
    for value in _path_strings(recipe):
        ensure_not_heldout(value)
    return recipe


def _section(recipe: Mapping[str, object], name: str) -> dict[str, object]:
    raw = recipe.get(name) or {}
    if not isinstance(raw, Mapping):
        raise ValueError(f"recipe {name!r} must be an object")  # noqa: TRY004
    return dict(raw)


def workdir(recipe: Mapping[str, object]) -> Path:
    return Path(str(recipe.get("workdir") or f"runs/{recipe['name']}"))


def _splits(recipe: Mapping[str, object]) -> dict[str, str]:
    splits = _section(recipe, "eval").get("splits") or {}
    if not isinstance(splits, Mapping) or not all(isinstance(path, str) for path in splits.values()):
        raise ValueError("recipe eval.splits must map split names to dataset paths")
    return dict(splits)


def _eval_calibration(recipe: Mapping[str, object]) -> str | None:
    if "calibrate" in recipe:
        return str(workdir(recipe) / "calibration.json")
    calibration = recipe.get("calibration")
    return None if calibration is None else str(calibration)


def _dataset_files(recipe: Mapping[str, object]) -> list[str]:
    """Every labelled dataset the recipe reads: eval splits, export inputs and the calibration set."""
    files = [*_splits(recipe).values(), *(str(path) for path in _section(recipe, "export").get("files", []))]
    calibrate_file = _section(recipe, "calibrate").get("file")
    if calibrate_file is not None:
        files.append(str(calibrate_file))
    return list(dict.fromkeys(files))


def is_configured(name: str, recipe: Mapping[str, object]) -> bool:
    if name == "check":
        return bool(_dataset_files(recipe))
    return _RECIPE_SECTION_BY_STAGE[name] in recipe


def _backend_args(recipe: Mapping[str, object]) -> list[str]:
    args = ["--backend", str(recipe.get("backend", "lexical"))]
    if recipe.get("model") is not None:
        args += ["--model", str(recipe["model"])]
    return args


def plan_stage(name: str, recipe: Mapping[str, object]) -> Stage:
    """The commands one stage runs for this recipe; call only for a configured stage."""
    app = str(recipe["app"])
    out = workdir(recipe)
    if name == "check":
        file_args = [arg for path in _dataset_files(recipe) for arg in ("--file", path)]
        report = str(out / "check.json")
        return Stage(name, (("check", "--app", app, *file_args, "--out", report),), (report,))
    if name == "export":
        export = _section(recipe, "export")
        file_args = [arg for path in export["files"] for arg in ("--file", str(path))]
        return Stage(name, (("export", "--app", app, *file_args, "--out", str(export["out"])),),
                     (str(export["out"]),))
    if name == "known-cases":
        known = _section(recipe, "known_cases")
        file_args = [arg for path in known["files"] for arg in ("--file", str(path))]
        return Stage(name, (("known-cases", "--app", app, *file_args, "--out", str(known["out"])),),
                     (str(known["out"]),))
    if name == "mix":
        mix = _section(recipe, "mix")
        command = (sys.executable, "-m", "musdk.tools.build_training_mix", str(mix["input"]),
                   "--out", str(mix["out"]), *(str(option) for option in mix.get("options", [])))
        return Stage(name, (command,), (str(mix["out"]),), runner="subprocess")
    if name == "rows":
        rows = _section(recipe, "rows")
        adapter = get_model_adapter(str(rows.get("adapter") or recipe["model_adapter"]))
        command = adapter.rows_command(Path(str(rows["input"])), Path(str(rows["out_dir"])),
                                       float(rows.get("val_fraction", 0.1)), sys.executable)
        return Stage(name, (tuple(command),), (str(rows["out_dir"]),), runner="subprocess")
    if name == "train":
        train = _section(recipe, "train")
        if recipe.get("model_adapter") is not None:
            outputs = tuple(str(path) for path in train.get("outputs", [train["out"]] if "out" in train else []))
            try:
                command = get_model_adapter(str(recipe["model_adapter"])).train_command(train, sys.executable)
            except ValueError as error:
                return Stage(name, (), outputs, runner="subprocess", error=str(error))
            return Stage(name, (tuple(command),), outputs, runner="subprocess")
        command = train.get("command")
        if not isinstance(command, list) or not command or not all(isinstance(part, str) for part in command):
            raise ValueError("recipe train.command must be a non-empty list of strings")
        return Stage(name, (tuple(command),), tuple(str(path) for path in train.get("outputs", [])),
                     runner="subprocess")
    if name == "calibrate":
        calibrate = _section(recipe, "calibrate")
        command = ["calibrate", "--app", app, "--file", str(calibrate["file"]), *_backend_args(recipe)]
        if calibrate.get("max_wrong_actions") is not None:
            command += ["--max-wrong-actions", str(calibrate["max_wrong_actions"])]
        report = str(out / "calibration.json")
        return Stage(name, ((*command, "--out", report),), (report,))
    if name == "eval":
        options = _section(recipe, "eval")
        flags = [flag for key, flag in _EVAL_FLAGS if options.get(key)]
        if options.get("known_cases"):
            flags += ["--known-cases", str(options["known_cases"])]
        calibration = _eval_calibration(recipe)
        if calibration is not None:
            flags += ["--calibration", calibration]
        splits = _splits(recipe)
        if not splits:
            raise ValueError("recipe eval.splits must name at least one dataset")
        commands, outputs = [], []
        for split, path in splits.items():
            report = str(out / f"eval-{split}.json")
            commands.append(("eval", "--app", app, "--file", path, *_backend_args(recipe), *flags,
                             "--split", split, "--out", report))
            outputs.append(report)
        return Stage(name, tuple(commands), (*outputs, str(out / "report.json")))
    if name == "gate":
        gate = _section(recipe, "gate")
        command = ["gate", "--champion", str(gate["champion"]), "--candidate", str(out / "report.json")]
        if gate.get("mode"):
            command += ["--mode", str(gate["mode"])]
        if gate.get("max_accuracy_drop") is not None:
            command += ["--max-accuracy-drop", str(gate["max_accuracy_drop"])]
        report = str(out / "gate.json")
        return Stage(name, ((*command, "--out", report),), (report,))
    if name == "build-onnx":
        onnx = _section(recipe, "onnx")
        family = onnx.get("adapter") or onnx.get("family") or recipe.get("model_adapter")
        if family is None:
            raise KeyError("adapter")
        command = ["build-onnx", "--family", str(family), "--checkpoint", str(onnx["checkpoint"]),
                   "--out", str(onnx["out"])]
        for key, flag in (("block_size", "--block-size"), ("accuracy_level", "--accuracy-level")):
            if onnx.get(key) is not None:
                command += [flag, str(onnx[key])]
        if onnx.get("keep_work"):
            command.append("--keep-work")
        return Stage(name, (tuple(command),), (str(onnx["out"]),))
    raise ValueError(f"unknown stage {name!r}; choose from {', '.join(STAGES)}")


def _command_text(stage: Stage, command: Sequence[str]) -> str:
    return shlex.join(command if stage.runner == "subprocess" else ("musdk", *command))


def _run_command(stage: Stage, command: Sequence[str]) -> int:
    if stage.runner == "subprocess":
        return subprocess.run(list(command), check=False).returncode
    from musdk.cli import main as musdk

    try:
        return musdk(list(command))
    except SystemExit as exit_error:
        return exit_error.code if isinstance(exit_error.code, int) else 1


def _read_json(path: str) -> dict[str, object]:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _combine_eval_reports(recipe: Mapping[str, object]) -> None:
    out = workdir(recipe)
    splits = {split: _read_json(str(out / f"eval-{split}.json")) for split in _splits(recipe)}
    (out / "report.json").write_text(json.dumps({"splits": splits}, indent=2) + "\n", encoding="utf-8")


def stage_metrics(stage: Stage) -> dict[str, object]:
    """Measured numbers read back from a finished stage's outputs."""
    if stage.name == "check":
        report = _read_json(stage.outputs[0])
        return {item["file"]: item.get("oracle", {"error": item.get("error")}) for item in report["files"]}
    if stage.name == "export":
        with Path(stage.outputs[0]).open(encoding="utf-8") as file:
            return {"examples": sum(1 for line in file if line.strip())}
    if stage.name == "known-cases":
        return {"cases": len(_read_json(stage.outputs[0]))}
    if stage.name == "calibrate":
        report = _read_json(stage.outputs[0])
        keys = ("temperatures", "thresholds", "outcomes", "ece", "brier", "feasible")
        return {key: report[key] for key in keys}
    if stage.name == "eval":
        report = _read_json(stage.outputs[-1])
        keys = ("total", "task_successes", "task_success_rate", "wrong_actions", "ask", "decline", "stuck")
        return {split: {key: split_report[key] for key in keys}
                for split, split_report in report["splits"].items()}
    if stage.name == "gate":
        report = _read_json(stage.outputs[0])
        return {"passed": report["passed"], "failures": report["failures"]}
    if stage.name == "build-onnx":
        checksums = Path(stage.outputs[0]) / CHECKSUM_FILE
        if checksums.is_file():
            return {"files": len(_read_json(str(checksums))), "checksums": str(checksums)}
    return {}


def run_stage(stage: Stage, recipe: Mapping[str, object]) -> StageRecord:
    if stage.error is not None:
        return StageRecord(stage.name, "failed", outputs=list(stage.outputs), error=f"ValueError: {stage.error}")
    record = StageRecord(stage.name, "ok", [_command_text(stage, command) for command in stage.commands],
                         list(stage.outputs))
    started = time.monotonic()
    try:
        for command in stage.commands:
            print(f"[{stage.name}] {_command_text(stage, command)}", flush=True)
            code = _run_command(stage, command)
            if code != 0:
                record.status, record.error = "failed", f"exit code {code}: {_command_text(stage, command)}"
                break
        if record.status == "ok":
            if stage.name == "eval":
                _combine_eval_reports(recipe)
            record.metrics = stage_metrics(stage)
        elif stage.name == "gate" and Path(stage.outputs[0]).is_file():
            record.metrics = stage_metrics(stage)
    except Exception as error:  # noqa: BLE001 - any stage error is recorded so provenance.json is still written
        record.status, record.error = "failed", f"{type(error).__name__}: {error}"
    record.seconds = round(time.monotonic() - started, 3)
    return record


def _git_commit() -> str | None:
    try:
        completed = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True, check=False)
    except OSError:
        return None
    return completed.stdout.strip() or None


def _input_files(recipe: Mapping[str, object]) -> list[str]:
    candidates = _dataset_files(recipe)
    train = _section(recipe, "train")
    for path in (*_section(recipe, "known_cases").get("files", []), _section(recipe, "mix").get("input"),
                 _section(recipe, "rows").get("input"), train.get("data"), *train.get("inputs", []),
                 recipe.get("calibration"), _section(recipe, "eval").get("known_cases"),
                 _section(recipe, "gate").get("champion")):
        if path is not None:
            candidates.append(str(path))
    return list(dict.fromkeys(candidates))


def _is_full_ok_run(path: Path) -> bool:
    try:
        earlier = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return False
    return isinstance(earlier, dict) and earlier.get("status") == "ok" and earlier.get("partial") is False


def _selected(only: Sequence[str] | None, skip: Sequence[str]) -> set[str]:
    if only is not None and not only:
        raise ValueError(f"--only needs at least one stage name; choose from {', '.join(STAGES)}")
    unknown = [name for name in (*(only or ()), *skip) if name not in STAGES]
    if unknown:
        raise ValueError(f"unknown stage(s) {', '.join(unknown)}; choose from {', '.join(STAGES)}")
    return set(only or STAGES) - set(skip)


def run_recipe(recipe_path: Path | str, *, only: Sequence[str] | None = None, skip: Sequence[str] = (),
               dry_run: bool = False, out: Path | None = None) -> int:
    """Run the recipe's selected stages; return 0 when every stage that ran succeeded."""
    recipe = load_recipe(recipe_path)
    selected = _selected(only, skip)
    plans: dict[str, Stage] = {}
    for name in STAGES:
        if name in selected and is_configured(name, recipe):
            try:
                plans[name] = plan_stage(name, recipe)
            except KeyError as error:
                raise ValueError(f"{recipe_path}: stage {name!r} is missing recipe key {error}") from None
    if dry_run:
        for stage in plans.values():
            if stage.error is not None:
                raise ValueError(stage.error)
            for command in stage.commands:
                print(f"[{stage.name}] {_command_text(stage, command)}")
        return 0
    records: list[StageRecord] = []
    started_at = datetime.now(UTC).isoformat(timespec="seconds")
    error_stage = next((stage for stage in plans.values() if stage.error is not None), None)
    failed = error_stage is not None
    if error_stage is not None:
        for name in STAGES:
            if name not in plans:
                reason = "not configured" if not is_configured(name, recipe) else "not selected"
                records.append(StageRecord(name, "skipped", error=reason))
            elif name == error_stage.name:
                records.append(StageRecord(name, "failed", outputs=list(error_stage.outputs),
                                           error=f"ValueError: {error_stage.error}"))
            elif STAGES.index(name) < STAGES.index(error_stage.name):
                records.append(StageRecord(name, "not run",
                                           error=f"configuration error in stage {error_stage.name!r}"))
            else:
                records.append(StageRecord(name, "not run", error="an earlier stage failed"))
    else:
        for name in STAGES:
            if name not in plans:
                reason = "not configured" if not is_configured(name, recipe) else "not selected"
                records.append(StageRecord(name, "skipped", error=reason))
                continue
            stage = plans[name]
            if failed:
                records.append(StageRecord(name, "not run", error="an earlier stage failed"))
                continue
            record = run_stage(stage, recipe)
            records.append(record)
            failed = record.status != "ok"
    partial = bool(set(STAGES) - selected)
    provenance = {
        "recipe": str(recipe_path),
        "recipe_sha256": sha256_file(recipe_path),
        "name": recipe["name"],
        "app": recipe["app"],
        "backend": recipe.get("backend", "lexical"),
        "model": recipe.get("model"),
        "model_adapter": recipe.get("model_adapter"),
        "environment": {name: os.environ.get(name) for name in _ENVIRONMENT},
        "git_commit": _git_commit(),
        "python": platform.python_version(),
        "started_at": started_at,
        "finished_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "status": "failed" if failed else "ok",
        "partial": partial,
        "inputs": {path: sha256_file(path) if Path(path).is_file() else None
                   for path in _input_files(recipe)},
        "stages": [vars(record) for record in records],
    }
    target = out or workdir(recipe) / "provenance.json"
    if out is None and partial and _is_full_ok_run(target):
        target = target.with_name("provenance-partial.json")  # keep the earlier full run's record
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(provenance, indent=2) + "\n", encoding="utf-8")
    for record in records:
        if record.status == "failed":
            print(f"error: stage {record.name!r} failed: {record.error}", file=sys.stderr)
    print(f"pipeline {provenance['status']}: wrote {target}")
    return 1 if failed else 0
