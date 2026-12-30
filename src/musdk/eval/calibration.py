"""Temperature calibration and risk threshold fitting from labelled dev requests.

Calibration pairs come from oracle replay: the oracle drives the agent loop and the target backend
answers the same closed questions for their raw probabilities. Each question belongs to a group
(capability, done, tool, argument, other) with its own temperature, so a model that is overconfident
on tool questions can be softened without touching the rest.

Temperature scaling maps probabilities p to softmax(log(p) / T) per question group. Brier and ECE are
computed on each decision's top-1 probability paired with whether the top-1 option is the true option
(argmax before and after calibration, so correctness does not change; only confidence does).

Risk thresholds are fit by coordinate descent over the act_at bars for add, edit and delete. Each
candidate reruns Agent(spec.app, backend).run on every labelled request, so pass a backend with an
AnswerStore (decision.py) to replay cached model answers across candidates instead of calling the
model again for each one. App-specific plumbing comes from the app registry, defaulting to todo.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import date
from pathlib import Path

from musdk.backends.registry import backend_names, build_backend
from musdk.contract import registry
from musdk.contract.registry import AppSpec, resolve_app
from musdk.contract.schema import Risk
from musdk.eval import (
    OracleBackend,
    RequestRecord,
    _parse_record,
    brier_score,
    evaluate_record,
    expected_calibration_error,
    validate_dataset,
)
from musdk.eval.folds import ensure_not_heldout, load_fold_map
from musdk.eval.teacher import REFERENCE_DATE
from musdk.runtime.agent import (
    CAPABLE_QUESTION,
    DONE_QUESTION,
    TOOL_QUESTION,
    Agent,
    Settings,
)
from musdk.runtime.decision import Backend, Decision, Kind, State

GROUPS = ("capability", "done", "tool", "argument", "other")
RISKS: tuple[Risk, ...] = ("add", "edit", "delete")
DEFAULT_TEMPERATURE_GRID = tuple(round(0.25 * step, 2) for step in range(1, 17))
DEFAULT_THRESHOLD_GRID = (0.3, 0.35, 0.4, 0.45, 0.5, 0.55, 0.6, 0.65, 0.7, 0.75, 0.8, 0.85, 0.9, 0.95)
MIN_GROUP_EXAMPLES = 2
FIT_FOLDS = ("tuning", "calibration")
TEMPERATURE_PENALTY = 0.01
PROBABILITY_FLOOR = 1e-12


def question_group(question: str) -> str:
    """Which calibration group a closed question belongs to."""
    if question == CAPABLE_QUESTION:
        return "capability"
    if question == DONE_QUESTION:
        return "done"
    if question == TOOL_QUESTION:
        return "tool"
    if "argument `" in question:
        return "argument"
    return "other"


def _positive_probs(probs: Sequence[float]) -> list[float]:
    if not probs:
        raise ValueError("probabilities must not be empty")
    checked = []
    for probability in probs:
        if not math.isfinite(probability) or probability <= 0:
            raise ValueError(f"probabilities must be positive and finite, got {probability!r}")
        checked.append(float(probability))
    total = sum(checked)
    return [probability / total for probability in checked]


def floor_probabilities(probs: Sequence[float]) -> list[float]:
    """Lift finite non-negative probabilities to PROBABILITY_FLOOR so a model's 0.0 never reaches a log.

    Negative, NaN and infinite values are left alone for the positive-and-finite check to reject.
    """
    return [max(probability, PROBABILITY_FLOOR) if math.isfinite(probability) and probability >= 0
            else probability for probability in probs]


def temperature_scale(probs: Sequence[float], temperature: float) -> list[float]:
    """Softmax(log(probs) / temperature), after checking positive finite probs and normalising."""
    if not math.isfinite(temperature) or temperature <= 0:
        raise ValueError(f"temperature must be positive and finite, got {temperature!r}")
    normalized = _positive_probs(probs)
    logs = [math.log(probability) / temperature for probability in normalized]
    top = max(logs)
    weights = [max(math.exp(value - top), PROBABILITY_FLOOR) for value in logs]
    total = sum(weights)
    return [weight / total for weight in weights]


@dataclass(frozen=True)
class Calibration:
    temperatures: dict[str, float] = field(default_factory=dict)

    def __post_init__(self) -> None:
        for group, temperature in self.temperatures.items():
            if group not in GROUPS:
                raise ValueError(f"unknown calibration group {group!r}; choose from {', '.join(GROUPS)}")
            if not math.isfinite(temperature) or temperature <= 0:
                raise ValueError(f"temperature for {group!r} must be positive and finite, got {temperature!r}")

    def temperature_for(self, question: str) -> float:
        return self.temperatures.get(question_group(question), 1.0)


class CalibratedBackend(Backend):
    """Wraps a Backend and temperature-scales its probabilities by question group."""

    def __init__(self, backend: Backend, calibration: Calibration):
        super().__init__()
        self.backend = backend
        self.calibration = calibration
        self.name = f"calibrated:{backend.name}"

    def _choice(self, state: State, question: str, options: list[str], kind: Kind) -> Decision:
        decision = self.backend.choice(state, question, options, kind)
        probs = temperature_scale(floor_probabilities(decision.probs),
                                  self.calibration.temperature_for(question))
        return Decision(question, options, probs, kind, prompt_tokens=decision.prompt_tokens,
                        is_replayed=decision.is_replayed)


@dataclass(frozen=True)
class CalibrationPair:
    probs: tuple[float, ...]
    true_index: int
    question: str
    record_id: str = ""


def _as_pair(item: CalibrationPair | Mapping[str, object] | tuple[Sequence[float], int, str]) -> CalibrationPair:
    if isinstance(item, CalibrationPair):
        return item
    if isinstance(item, Mapping):
        return CalibrationPair(tuple(item["probs"]), int(item["true_index"]), str(item["question"]),
                               str(item.get("record_id", "")))
    probs, true_index, question = item
    return CalibrationPair(tuple(probs), int(true_index), str(question))


def _checked_pair(item: CalibrationPair | Mapping[str, object]
                  | tuple[Sequence[float], int, str]) -> tuple[CalibrationPair, list[float]]:
    pair = _as_pair(item)
    probs = _positive_probs(pair.probs)
    if not 0 <= pair.true_index < len(probs):
        raise ValueError(f"true_index {pair.true_index} is out of range for {len(probs)} options")
    return pair, probs


def _nll(probs: list[float], true_index: int, temperature: float) -> float:
    return -math.log(max(temperature_scale(probs, temperature)[true_index], PROBABILITY_FLOOR))


def _temperature_objective(examples: list[tuple[list[float], int]], temperature: float) -> float:
    mean_nll = sum(_nll(probs, index, temperature) for probs, index in examples) / len(examples)
    return mean_nll + TEMPERATURE_PENALTY * math.log(temperature) ** 2


def fit_temperatures_from_decisions(
    decisions: Iterable[CalibrationPair | Mapping[str, object] | tuple[Sequence[float], int, str]],
    grid: Sequence[float] = DEFAULT_TEMPERATURE_GRID,
    min_examples: int = MIN_GROUP_EXAMPLES,
) -> Calibration:
    """Fit one temperature per question group by minimising NLL of the true option on a grid.

    Groups with fewer than min_examples decisions keep temperature 1.0. The objective adds a small
    penalty on (log T)^2 so small groups stay near 1.0, and ties go to the temperature closest to 1.0.
    """
    if min_examples < 1:
        raise ValueError("min_examples must be at least 1")
    checked_grid = sorted({float(value) for value in grid})
    if not checked_grid:
        raise ValueError("temperature grid must not be empty")
    for temperature in checked_grid:
        if not math.isfinite(temperature) or temperature <= 0:
            raise ValueError(f"temperature grid values must be positive and finite, got {temperature!r}")
    grouped: dict[str, list[tuple[list[float], int]]] = {}
    for item in decisions:
        pair, probs = _checked_pair(item)
        grouped.setdefault(question_group(pair.question), []).append((probs, pair.true_index))
    temperatures: dict[str, float] = {}
    for group, examples in grouped.items():
        if len(examples) < min_examples:
            temperatures[group] = 1.0
            continue

        temperatures[group] = min(
            checked_grid,
            key=lambda t: (_temperature_objective(examples, t), abs(math.log(t))),
        )
    return Calibration(temperatures)


def fit_temperatures(
    examples: Iterable[CalibrationPair | Mapping[str, object] | tuple[Sequence[float], int, str]],
    grid: Sequence[float] = DEFAULT_TEMPERATURE_GRID,
    min_examples: int = MIN_GROUP_EXAMPLES,
) -> Calibration:
    return fit_temperatures_from_decisions(examples, grid, min_examples)


def calibration_metrics(
    pairs: Iterable[CalibrationPair | Mapping[str, object] | tuple[Sequence[float], int, str]],
    calibration: Calibration | None = None,
) -> dict[str, float]:
    """Brier and ECE of top-1 confidence against top-1 correctness.

    Each decision contributes (probability of its highest-probability option, whether that option is the
    true option). With calibration None the raw normalised probs are scored; otherwise the calibrated
    probs are scored. Temperature scaling keeps the argmax, so only the confidence values change.
    """
    metric_pairs = []
    for item in pairs:
        pair, probs = _checked_pair(item)
        if calibration is not None:
            probs = temperature_scale(probs, calibration.temperature_for(pair.question))
        top = max(range(len(probs)), key=probs.__getitem__)
        metric_pairs.append((probs[top], top == pair.true_index))
    return {
        "brier": brier_score(metric_pairs),
        "ece": expected_calibration_error(metric_pairs),
    }


def compare_calibration(
    pairs: Iterable[CalibrationPair | Mapping[str, object] | tuple[Sequence[float], int, str]],
    calibration: Calibration,
) -> dict[str, dict[str, float]]:
    items = list(pairs)
    return {"before": calibration_metrics(items, None), "after": calibration_metrics(items, calibration)}


@dataclass(frozen=True)
class CalibrationPairs:
    pairs: list[CalibrationPair]
    errors: list[str]


class _ReplayCollector(Backend):
    """Drives the loop with the oracle and records the target backend's probabilities for each question."""

    name = "calibration-collector"

    def __init__(self, oracle: OracleBackend, target: Backend, record_id: str,
                 collected: list[CalibrationPair], errors: list[str]):
        super().__init__()
        self.oracle = oracle
        self.target = target
        self.record_id = record_id
        self.collected = collected
        self.errors = errors

    def _choice(self, state: State, question: str, options: list[str], kind: Kind) -> Decision:
        truth = self.oracle.choice(state, question, options, kind)
        try:
            answer = self.target.choice(state, question, options, kind)
        except Exception as error:  # noqa: BLE001 - one bad backend answer is recorded, not fatal
            self.errors.append(f"{self.record_id}: target backend failed for {question!r}: {error}")
            return truth
        if len(answer.probs) != len(options):
            self.errors.append(
                f"{self.record_id}: {len(answer.probs)} probabilities for {len(options)} options on {question!r}"
            )
            return truth
        try:
            probs = tuple(_positive_probs(floor_probabilities(answer.probs)))
        except ValueError as error:
            self.errors.append(f"{self.record_id}: invalid probabilities on {question!r}: {error}")
            return truth
        self.collected.append(CalibrationPair(probs, truth.index, question, self.record_id))
        return truth


def collect_calibration_pairs(
    records: Iterable[RequestRecord | Mapping[str, object]],
    backend: Backend,
    today: date | None = None,
    app: AppSpec | str = "todo",
) -> CalibrationPairs:
    """Replay each labelled request with the oracle and ask backend for its probabilities.

    today defaults to the dev reference date (2026-12-28); pass the dataset's reference date for
    another dataset. App defaults to todo. Records or questions that fail are skipped and listed in
    errors.
    """
    spec = resolve_app(app)
    effective_today = REFERENCE_DATE if today is None else today
    pairs: list[CalibrationPair] = []
    errors: list[str] = []
    for raw in records:
        try:
            record = raw if isinstance(raw, RequestRecord) else _parse_record(raw, spec)
        except (ValueError, TypeError, KeyError) as error:
            errors.append(f"record: {error}")
            continue
        collected: list[CalibrationPair] = []
        collector = _ReplayCollector(OracleBackend(record, spec), backend, record.id, collected, errors)
        try:
            Agent(spec.app, collector).run(record.request, spec.starting_state, effective_today)
        except Exception as error:  # noqa: BLE001 - a broken record is recorded and skipped
            errors.append(f"{record.id}: oracle replay failed: {error}")
            continue
        pairs.extend(collected)
    return CalibrationPairs(pairs, errors)


@dataclass(frozen=True)
class ThresholdResult:
    thresholds: dict[str, float]
    task_success_rate: float
    wrong_actions: int
    ask_rate: float
    per_risk: dict[str, dict[str, float | int]]
    feasible: bool = True
    max_wrong_actions: int | dict[str, int] | None = None


@dataclass(frozen=True)
class _Evaluation:
    task_success_rate: float
    wrong_actions: int
    ask_rate: float
    records: list[dict[str, object]]


def _as_record(raw: RequestRecord | Mapping[str, object], spec: AppSpec) -> RequestRecord:
    return raw if isinstance(raw, RequestRecord) else _parse_record(raw, spec)


def _record_risks(record: RequestRecord, spec: AppSpec) -> set[str]:
    risks = {spec.tools_by_name[call.tool].risk for call in record.expected_calls}
    if record.expected_pending is not None:
        risks.add(spec.tools_by_name[record.expected_pending.tool].risk)
    return risks


def _rate(count: int, total: int) -> float:
    return count / total if total else 0.0


def _evaluate_thresholds(records: list[RequestRecord], backend: Backend, today: date,
                         thresholds: Mapping[str, float], spec: AppSpec) -> _Evaluation:
    settings = Settings(act_at={risk: thresholds[risk] for risk in RISKS})
    results = [evaluate_record(record, backend, today, settings, app=spec) for record in records]
    total = len(results)
    successes = sum(bool(result["task_success"]) for result in results)
    wrong_actions = sum(int(result["wrong_actions"]) for result in results)
    asks = sum(result["outcome"] == "ask" for result in results)
    return _Evaluation(_rate(successes, total), wrong_actions, _rate(asks, total), results)


def _score(evaluation: _Evaluation) -> tuple[float, int, float]:
    return (evaluation.task_success_rate, -evaluation.wrong_actions, -evaluation.ask_rate)


def _constrained_score(evaluation: _Evaluation, feasible: bool) -> tuple[int, float, float, int]:
    if feasible:
        return (1, evaluation.task_success_rate, -evaluation.ask_rate, -evaluation.wrong_actions)
    return (0, float(evaluation.task_success_rate), -evaluation.ask_rate, -evaluation.wrong_actions)


def _checked_wrong_action_budget(value: int) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ValueError(f"max_wrong_actions must be a non-negative integer, got {value!r}")
    return value


def _normalize_budget(
    max_wrong_actions: int | Mapping[str, int] | None,
) -> int | dict[str, int] | None:
    if max_wrong_actions is None:
        return None
    if isinstance(max_wrong_actions, Mapping):
        checked: dict[str, int] = {}
        for risk, limit in max_wrong_actions.items():
            if risk not in RISKS:
                raise ValueError(f"unknown risk {risk!r} in max_wrong_actions; choose from {', '.join(RISKS)}")
            checked[risk] = _checked_wrong_action_budget(limit)
        return checked
    return _checked_wrong_action_budget(max_wrong_actions)


def _per_risk_breakdown(records: list[RequestRecord], results: list[dict[str, object]],
                        thresholds: Mapping[str, float], spec: AppSpec) -> dict[str, dict[str, float | int]]:
    breakdown = {}
    for risk in RISKS:
        subset = [result for record, result in zip(records, results, strict=True)
                  if risk in _record_risks(record, spec)]
        total = len(subset)
        successes = sum(bool(result["task_success"]) for result in subset)
        breakdown[risk] = {
            "threshold": thresholds[risk],
            "total": total,
            "task_success_rate": _rate(successes, total),
            "wrong_actions": sum(int(result["wrong_actions"]) for result in subset),
            "ask_rate": _rate(sum(result["outcome"] == "ask" for result in subset), total),
        }
    return breakdown


def fit_risk_thresholds(
    records: Iterable[RequestRecord | Mapping[str, object]],
    backend: Backend,
    today: date,
    candidate_grid: Sequence[float] | None = None,
    max_wrong_actions: int | Mapping[str, int] | None = None,
    app: AppSpec | str = "todo",
) -> ThresholdResult:
    """Coordinate-descent search for act_at thresholds per risk.

    With max_wrong_actions None, candidates are ranked lexicographically by task_success_rate (higher),
    wrong_actions (lower), then ask_rate (lower), starting from the default Settings thresholds. With a
    budget, the search starts from the highest grid thresholds (the safest baseline) and keeps only
    candidates within budget: an int caps total wrong actions; a mapping caps wrong actions per named
    risk using the per_risk record buckets. Feasible candidates rank by task_success_rate (higher),
    ask_rate (lower), then wrong_actions (lower); infeasible candidates never beat feasible ones. If the
    safest baseline itself exceeds the budget, the result keeps those thresholds, reports feasible=False
    and does not search. Each coordinate keeps the current value on a tie, so the search is
    deterministic. per_risk buckets records by the risks of their expected calls and pending call, then
    reports the same metrics for each bucket at the chosen thresholds.
    """
    spec = resolve_app(app)
    parsed = [_as_record(record, spec) for record in records]
    grid = DEFAULT_THRESHOLD_GRID if candidate_grid is None else tuple(candidate_grid)
    values = sorted({float(value) for value in grid})
    if not values:
        raise ValueError("candidate grid must not be empty")
    for value in values:
        if not math.isfinite(value) or not 0 <= value <= 1:
            raise ValueError(f"thresholds must be in [0, 1], got {value!r}")
    budget = _normalize_budget(max_wrong_actions)
    if budget is None:
        thresholds = {risk: Settings().act_at[risk] for risk in RISKS}
    else:
        thresholds = {risk: values[-1] for risk in RISKS}
    if not parsed:
        empty = {risk: {"threshold": thresholds[risk], "total": 0, "task_success_rate": 0.0,
                        "wrong_actions": 0, "ask_rate": 0.0} for risk in RISKS}
        return ThresholdResult(dict(thresholds), 0.0, 0, 0.0, empty, True, budget)
    cache: dict[tuple[float, ...], _Evaluation] = {}

    def evaluate(candidate: Mapping[str, float]) -> _Evaluation:
        key = tuple(candidate[risk] for risk in RISKS)
        if key not in cache:
            cache[key] = _evaluate_thresholds(parsed, backend, today, candidate, spec)
        return cache[key]

    def is_feasible(candidate: Mapping[str, float], evaluation: _Evaluation) -> bool:
        if budget is None:
            return True
        if isinstance(budget, int):
            return evaluation.wrong_actions <= budget
        per_risk = _per_risk_breakdown(parsed, evaluation.records, candidate, spec)
        return all(int(per_risk[risk]["wrong_actions"]) <= limit for risk, limit in budget.items())

    def rank(candidate: Mapping[str, float], evaluation: _Evaluation) -> tuple:
        if budget is None:
            return _score(evaluation)
        return _constrained_score(evaluation, is_feasible(candidate, evaluation))

    if budget is not None:
        baseline = evaluate(thresholds)
        if not is_feasible(thresholds, baseline):
            per_risk = _per_risk_breakdown(parsed, baseline.records, thresholds, spec)
            return ThresholdResult(dict(thresholds), baseline.task_success_rate, baseline.wrong_actions,
                                   baseline.ask_rate, per_risk, False, budget)

    changed = True
    while changed:
        changed = False
        for risk in RISKS:
            chosen_value = thresholds[risk]
            chosen_candidate = dict(thresholds)
            chosen = evaluate(chosen_candidate)
            for value in values:
                if value == thresholds[risk]:
                    continue
                trial = {**thresholds, risk: value}
                score = evaluate(trial)
                if rank(trial, score) > rank(chosen_candidate, chosen):
                    chosen_value = value
                    chosen_candidate = trial
                    chosen = score
            if chosen_value != thresholds[risk]:
                thresholds[risk] = chosen_value
                changed = True
    final = evaluate(thresholds)
    per_risk = _per_risk_breakdown(parsed, final.records, thresholds, spec)
    return ThresholdResult(dict(thresholds), final.task_success_rate, final.wrong_actions, final.ask_rate,
                           per_risk, is_feasible(thresholds, final), budget)


def fit_risk_thresholds_on_fold(
    dataset_path: Path | str,
    folds_path: Path | str,
    backend: Backend,
    fold: str = "calibration",
    today: date | None = None,
    candidate_grid: Sequence[float] | None = None,
    max_wrong_actions: int | Mapping[str, int] | None = None,
    app: AppSpec | str = "todo",
) -> ThresholdResult:
    """Fit thresholds on one tuning or calibration fold; validation and heldout paths are refused."""
    if fold not in FIT_FOLDS:
        raise ValueError(f"threshold fitting fold must be 'tuning' or 'calibration', got {fold!r}")
    spec = resolve_app(app)
    source = ensure_not_heldout(dataset_path)
    with source.open(encoding="utf-8") as file:
        dataset = json.load(file)
    effective_today, records = validate_dataset(dataset, today, spec)
    folds = load_fold_map(folds_path, expected_ids=[record.id for record in records])
    chosen_ids = folds.ids_in(fold)
    chosen = [record for record in records if record.id in chosen_ids]
    return fit_risk_thresholds(chosen, backend, effective_today, candidate_grid=candidate_grid,
                               max_wrong_actions=max_wrong_actions, app=spec)


def _number_mapping(raw: object, where: str) -> dict[str, float]:
    if not isinstance(raw, Mapping):
        raise ValueError(f"{where} must be a JSON object")  # noqa: TRY004
    values: dict[str, float] = {}
    for key, value in raw.items():
        if not isinstance(key, str) or isinstance(value, bool) or not isinstance(value, (int, float)):
            raise ValueError(f"{where} must map names to numbers")  # noqa: TRY004
        values[key] = float(value)
    return values


def load_calibration_file(path: Path | str) -> tuple[dict[str, float], dict[str, float] | None]:
    """Read temperatures and optional thresholds from a report or a plain temperatures dict."""
    source = ensure_not_heldout(path)
    try:
        raw = json.loads(source.read_text(encoding="utf-8"))
    except OSError as error:
        raise ValueError(f"cannot read calibration file {source}: {error}") from error
    except json.JSONDecodeError as error:
        raise ValueError(f"calibration file {source} is not valid JSON: {error}") from error
    if not isinstance(raw, Mapping):
        raise ValueError(f"calibration file {source} must contain a JSON object")  # noqa: TRY004
    if "temperatures" in raw:
        temperatures = _number_mapping(raw["temperatures"], f"calibration file {source}: temperatures")
        raw_thresholds = raw.get("thresholds")
        thresholds = None if raw_thresholds is None else _number_mapping(
            raw_thresholds, f"calibration file {source}: thresholds")
        return temperatures, thresholds
    return _number_mapping(raw, f"calibration file {source}"), None


def filter_records_by_fold(
    records: Iterable[RequestRecord | Mapping[str, object]],
    folds_path: Path | str,
    fold: str,
) -> list[RequestRecord | Mapping[str, object]]:
    """Keep the records a fold map assigns to the tuning or calibration fold.

    Validation and heldout folds and heldout paths are refused. The fold map must cover exactly the
    given record ids.
    """
    if fold not in FIT_FOLDS:
        raise ValueError(f"fold must be one of {', '.join(FIT_FOLDS)}, got {fold!r}")
    source = ensure_not_heldout(folds_path)
    items = list(records)
    ids = [item.id if isinstance(item, RequestRecord) else str(item["id"]) for item in items]
    chosen = load_fold_map(source, expected_ids=ids).ids_in(fold)
    return [item for item, request_id in zip(items, ids, strict=True) if request_id in chosen]


def _progress(message: str) -> None:
    print(message, file=sys.stderr, flush=True)


def _load_backend(name: str, model_path: Path | str | None) -> Backend:
    return build_backend(name, None if model_path is None else str(model_path))


def _report(pairs: CalibrationPairs, calibration: Calibration, metrics: Mapping[str, Mapping[str, float]],
            result: ThresholdResult, backend_name: str) -> dict[str, object]:
    return {
        "backend": backend_name,
        "pairs": len(pairs.pairs),
        "errors": pairs.errors,
        "brier": {
            "before": metrics["before"]["brier"],
            "after": metrics["after"]["brier"],
        },
        "ece": {
            "before": metrics["before"]["ece"],
            "after": metrics["after"]["ece"],
        },
        "temperatures": calibration.temperatures,
        "thresholds": result.thresholds,
        "outcomes": {
            "task_success_rate": result.task_success_rate,
            "wrong_actions": result.wrong_actions,
            "ask_rate": result.ask_rate,
        },
        "max_wrong_actions": result.max_wrong_actions,
        "feasible": result.feasible,
        "per_risk": result.per_risk,
    }


def _print_report(report: Mapping[str, object]) -> None:
    print(f"backend {report['backend']}: {report['pairs']} calibration pairs, "
          f"{len(report['errors'])} skipped")
    for error in report["errors"]:
        print(f"  skipped: {error}")
    brier = report["brier"]
    ece = report["ece"]
    print(f"Brier before {brier['before']:.4f}, after {brier['after']:.4f}")
    print(f"ECE before {ece['before']:.4f}, after {ece['after']:.4f}")
    temperatures = report["temperatures"]
    print("temperatures: " + ", ".join(f"{group}={value:.2f}" for group, value in sorted(temperatures.items())))
    thresholds = report["thresholds"]
    print("thresholds: " + ", ".join(f"{risk}={thresholds[risk]:.2f}" for risk in RISKS))
    outcomes = report["outcomes"]
    print(f"outcomes: task success {outcomes['task_success_rate']:.1%}, "
          f"ask {outcomes['ask_rate']:.1%}, wrong actions {outcomes['wrong_actions']}")
    budget = report["max_wrong_actions"]
    if isinstance(budget, Mapping):
        budget_text = ", ".join(f"{risk}<={limit}" for risk, limit in budget.items())
    else:
        budget_text = "none" if budget is None else str(budget)
    print(f"wrong-action budget: {budget_text}; feasible: {'yes' if report['feasible'] else 'no'}")
    for risk, stats in report["per_risk"].items():
        print(f"  {risk}: {stats['total']} requests, success {stats['task_success_rate']:.1%}, "
              f"ask {stats['ask_rate']:.1%}, wrong actions {stats['wrong_actions']}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Fit temperature calibration and risk thresholds on dev data.")
    parser.add_argument("--app", choices=registry.APP_NAMES, default="todo", help="app to calibrate for")
    parser.add_argument("--file", required=True, type=Path, help="labelled dataset JSON path")
    parser.add_argument("--backend", required=True, choices=backend_names(), help="backend registry name")
    parser.add_argument("--model", type=Path, help="model path for a model backend, when one is available")
    parser.add_argument("--today", type=date.fromisoformat, help="override the dataset reference_date")
    parser.add_argument("--max-wrong-actions", type=int, default=None, metavar="INT",
                        help="maximum total wrong actions allowed when fitting thresholds")
    parser.add_argument("--folds", type=Path, help="fold map JSON; fit on one of its folds only")
    parser.add_argument("--fold", choices=FIT_FOLDS,
                        help="fold to fit on (needs --folds; defaults to calibration)")
    parser.add_argument("--json", action="store_true", help="print the report as JSON")
    args = parser.parse_args(argv)
    if args.fold is not None and args.folds is None:
        print("error: --fold needs --folds", file=sys.stderr)
        return 1
    if args.max_wrong_actions is not None and args.max_wrong_actions < 0:
        print("error: --max-wrong-actions must be non-negative", file=sys.stderr)
        return 1
    try:
        source = ensure_not_heldout(args.file)
        if args.folds is not None:
            ensure_not_heldout(args.folds)
        backend = _load_backend(args.backend, args.model)
        with source.open(encoding="utf-8") as file:
            dataset = json.load(file)
        today, records = validate_dataset(dataset, args.today, args.app)
        if args.folds is not None:
            records = filter_records_by_fold(records, args.folds, args.fold or "calibration")
            if not records:
                raise ValueError(f"fold {args.fold or 'calibration'!r} has no requests in {args.folds}")
    except (OSError, ValueError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 1
    _progress(f"collecting calibration pairs from {len(records)} requests")
    pairs = collect_calibration_pairs(records, backend, today, app=args.app)
    if not pairs.pairs:
        print("error: no calibration pairs collected", file=sys.stderr)
        for error in pairs.errors:
            print(error, file=sys.stderr)
        return 1
    _progress(f"fitting temperatures on {len(pairs.pairs)} pairs")
    calibration = fit_temperatures(pairs.pairs)
    metrics = compare_calibration(pairs.pairs, calibration)
    calibrated = CalibratedBackend(backend, calibration)
    _progress("fitting risk thresholds")
    result = fit_risk_thresholds(records, calibrated, today,
                                 max_wrong_actions=args.max_wrong_actions, app=args.app)
    report = _report(pairs, calibration, metrics, result, backend.name)
    if args.json:
        print(json.dumps(report, indent=2))
    else:
        _print_report(report)
    return 0


if __name__ == "__main__":
    sys.exit(main())
