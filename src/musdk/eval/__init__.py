"""Oracle backend, dataset evaluation and calibration metrics for each app.

The oracle answers every closed question from one labelled record, so it measures the compiler and
loop ceiling without a model. Dataset validation replays the expected calls against the app's
starting state and checks that dates and text values are candidates the compiler can offer.
"""

from __future__ import annotations

import argparse
import json
import math
import re
import sys
from collections import Counter
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from datetime import date
from pathlib import Path

from musdk.backends.registry import backend_names, build_backend
from musdk.contract import registry
from musdk.contract.registry import AppSpec, resolve_app
from musdk.contract.schema import AppError
from musdk.eval.folds import ensure_not_heldout
from musdk.runtime.agent import (
    ALL_DONE,
    CAPABLE_QUESTION,
    DONE_QUESTION,
    NONE_FITS,
    TOOL_QUESTION,
    Agent,
    Call,
    Result,
    Settings,
)
from musdk.runtime.compiler import NOT_SPECIFIED, value_options
from musdk.runtime.decision import Backend, Decision, Kind, State

CATEGORIES = ("complete_single", "multi_step", "missing_value", "impossible")
EXPECTED_OUTCOME_BY_CATEGORY = {
    "complete_single": "done",
    "multi_step": "done",
    "missing_value": "ask",
    "impossible": "decline",
}
EXPECTED_CALL_COUNTS = {
    "complete_single": (1, 1),
    "multi_step": (2, 3),
    "missing_value": (0, 0),
    "impossible": (0, 0),
}
_ARG_QUESTION = re.compile(r"argument `([^`]+)` of `([^`]+)`")
_ISO_DATE = re.compile(r"\d{4}-\d{2}-\d{2}")


@dataclass(frozen=True)
class ExpectedCall:
    tool: str
    args: dict[str, object]


@dataclass(frozen=True)
class RequestRecord:
    id: str
    request: str
    category: str
    expected_outcome: str
    expected_calls: tuple[ExpectedCall, ...]
    expected_pending: ExpectedCall | None
    expected_ask_for: tuple[str, ...]
    notes: str = ""


def _parse_call(raw: object, where: str, spec: AppSpec) -> ExpectedCall:
    if not isinstance(raw, Mapping):
        raise ValueError(f"{where}: call must be an object")  # noqa: TRY004
    tool = raw.get("tool")
    args = raw.get("args")
    if not isinstance(tool, str) or tool not in spec.tools_by_name:
        raise ValueError(f"{where}: unknown tool {tool!r}")
    if not isinstance(args, Mapping):
        raise ValueError(f"{where}: call args must be an object")  # noqa: TRY004
    if not all(isinstance(name, str) for name in args):
        raise ValueError(f"{where}: call argument names must be strings")
    return ExpectedCall(tool, dict(args))


def _parse_record(raw: object, spec: AppSpec, where: str = "record") -> RequestRecord:
    if not isinstance(raw, Mapping):
        raise ValueError(f"{where}: request record must be an object")  # noqa: TRY004
    record_id = raw.get("id")
    if not isinstance(record_id, str) or not record_id:
        raise ValueError(f"{where}: id must be a non-empty string")
    label = f"{where} ({record_id})"
    request = raw.get("request")
    if not isinstance(request, str) or not request.strip():
        raise ValueError(f"{label}: request must be a non-empty string")
    category = raw.get("category")
    if category not in CATEGORIES:
        raise ValueError(f"{label}: unknown category {category!r}")
    expected_outcome = raw.get("expected_outcome")
    if not isinstance(expected_outcome, str):
        raise ValueError(f"{label}: expected_outcome must be a string")  # noqa: TRY004
    raw_calls = raw.get("expected_calls", [])
    if not isinstance(raw_calls, list):
        raise ValueError(f"{label}: expected_calls must be a list")  # noqa: TRY004
    calls = tuple(_parse_call(call, f"{label} call {index}", spec) for index, call in enumerate(raw_calls))
    raw_pending = raw.get("expected_pending")
    pending = None if raw_pending is None else _parse_call(raw_pending, f"{label} pending", spec)
    raw_ask_for = raw.get("expected_ask_for", [])
    if not isinstance(raw_ask_for, list) or not all(isinstance(name, str) for name in raw_ask_for):
        raise ValueError(f"{label}: expected_ask_for must be a list of strings")
    notes = raw.get("notes", "")
    if not isinstance(notes, str):
        raise ValueError(f"{label}: notes must be a string")  # noqa: TRY004
    return RequestRecord(record_id, request, category, expected_outcome, calls, pending,
                         tuple(raw_ask_for), notes)


def _parse_reference_date(dataset: Mapping[str, object]) -> date:
    raw = dataset.get("reference_date")
    if not isinstance(raw, str) or not _ISO_DATE.fullmatch(raw):
        raise ValueError("reference_date must be an ISO date string")
    return _parse_iso_date(raw, "reference_date")


def _parse_iso_date(value: str, where: str) -> date:
    if not isinstance(value, str) or not _ISO_DATE.fullmatch(value):
        raise ValueError(f"{where}: expected an ISO date string, got {value!r}")
    try:
        return date.fromisoformat(value)
    except ValueError as error:
        raise ValueError(f"{where}: invalid date {value!r}") from error


def _run_args(call: ExpectedCall, where: str, spec: AppSpec) -> dict[str, object]:
    tool = spec.tools_by_name[call.tool]
    kind_by_arg = {arg.name: arg.kind for arg in tool.args}
    return {
        name: _parse_iso_date(value, f"{where} argument {name!r}") if kind_by_arg.get(name) == "date" else value
        for name, value in call.args.items()
    }


def _validate_call_args(call: ExpectedCall, where: str, request: str, today: date, spec: AppSpec,
                        state: object, step: int = 0) -> None:
    tool = spec.tools_by_name[call.tool]
    arg_by_name = {arg.name: arg for arg in tool.args}
    unknown = set(call.args) - set(arg_by_name)
    if unknown:
        raise ValueError(f"{where}: {call.tool} has no argument {sorted(unknown)}")
    for name, value in call.args.items():
        arg = arg_by_name[name]
        if arg.kind not in ("text", "date"):
            _validate_item_value(arg.kind, value, where, spec, state, step)
            continue
        offered = [option for _, option in
                   value_options(arg, request, state, today, spec.app.item_options, spec.app.hints)]
        if arg.kind == "text":
            if not isinstance(value, str) or value not in offered:
                raise ValueError(f"{where}: {arg.name} {value!r} is not offered by the request")
        elif _parse_iso_date(value, f"{where} argument {name!r}") not in offered:
            raise ValueError(f"{where}: date {value!r} is not parsed from the request on {today.isoformat()}")


def _validate_item_value(kind: str, value: object, where: str, spec: AppSpec, state: object,
                         step: int) -> None:
    if kind not in spec.app.item_options:
        raise ValueError(f"{where}: app {spec.name!r} has no item kind {kind!r}")
    values = spec.item_values(kind, state)
    if values and type(value) is not type(values[0]):
        raise ValueError(f"{where}: {kind} must be {_item_type_phrase(values[0])}, got {value!r}")
    if value not in values:
        item = f"with id {value}" if isinstance(value, int) else repr(value)
        known_in = "STARTING_STATE" if step == 0 else "the state after the earlier calls"
        raise ValueError(f"{where}: no {kind} {item} in {known_in}")


def _item_type_phrase(sample: object) -> str:
    if isinstance(sample, int) and not isinstance(sample, bool):
        return "an integer id"
    if isinstance(sample, str):
        return "a string"
    return f"a {type(sample).__name__}"


def _apply_call(state: object, call: ExpectedCall, where: str, spec: AppSpec) -> object:
    try:
        return spec.app.run(state, call.tool, _run_args(call, where, spec))
    except AppError as error:
        raise ValueError(f"{where}: expected call rejected: {error}") from error


def _validate_pending(record: RequestRecord, today: date, spec: AppSpec) -> None:
    assert record.expected_pending is not None
    pending = record.expected_pending
    where = f"record ({record.id}) pending"
    _validate_call_args(pending, where, record.request, today, spec, spec.starting_state)
    tool = spec.tools_by_name[pending.tool]
    missing_required = [arg.name for arg in tool.args if arg.is_required and arg.name not in pending.args]
    if not missing_required:
        raise ValueError(f"{where}: missing_value needs at least one missing required argument")
    if len(record.expected_ask_for) != len(set(record.expected_ask_for)):
        raise ValueError(f"{where}: expected_ask_for has duplicates")
    if set(record.expected_ask_for) != set(missing_required):
        raise ValueError(
            f"{where}: expected_ask_for {list(record.expected_ask_for)} does not match missing required "
            f"arguments {missing_required}"
        )


def _validate_record(record: RequestRecord, today: date, spec: AppSpec) -> None:
    label = f"record ({record.id})"
    expected_outcome = EXPECTED_OUTCOME_BY_CATEGORY[record.category]
    if record.expected_outcome != expected_outcome:
        raise ValueError(f"{label}: {record.category} expects outcome {expected_outcome!r}, "
                         f"got {record.expected_outcome!r}")
    low, high = EXPECTED_CALL_COUNTS[record.category]
    if not low <= len(record.expected_calls) <= high:
        raise ValueError(f"{label}: {record.category} needs {low}..{high} calls, "
                         f"got {len(record.expected_calls)}")
    if record.category == "missing_value":
        if record.expected_pending is None:
            raise ValueError(f"{label}: missing_value needs expected_pending")
    elif record.expected_pending is not None:
        raise ValueError(f"{label}: {record.category} expects expected_pending null")
    if record.category != "missing_value" and record.expected_ask_for:
        raise ValueError(f"{label}: expected_ask_for must be empty for {record.category}")

    state = spec.starting_state
    for index, call in enumerate(record.expected_calls):
        where = f"{label} call {index}"
        _validate_call_args(call, where, record.request, today, spec, state, index)
        state = _apply_call(state, call, where, spec)
    if record.category == "missing_value":
        _validate_pending(record, today, spec)


def validate_dataset(dataset: object, today: date | None = None,
                     app: AppSpec | str = "todo") -> tuple[date, list[RequestRecord]]:
    spec = resolve_app(app)
    if not isinstance(dataset, Mapping):
        raise ValueError("dataset must be a JSON object")  # noqa: TRY004
    reference_date = _parse_reference_date(dataset)
    effective_today = today or reference_date
    raw_requests = dataset.get("requests")
    if not isinstance(raw_requests, list):
        raise ValueError("requests must be a list")  # noqa: TRY004
    records = []
    seen_ids: set[str] = set()
    for index, raw in enumerate(raw_requests):
        record = _parse_record(raw, spec, f"request {index}")
        if record.id in seen_ids:
            raise ValueError(f"duplicate request id {record.id!r}")
        seen_ids.add(record.id)
        _validate_record(record, effective_today, spec)
        records.append(record)
    return effective_today, records


def _expected_calls_json(record: RequestRecord) -> list[dict[str, object]]:
    return [{"tool": call.tool, "args": dict(call.args)} for call in record.expected_calls]


def _expected_final_state(record: RequestRecord, spec: AppSpec) -> object:
    state = spec.starting_state
    for index, call in enumerate(record.expected_calls):
        state = _apply_call(state, call, f"record ({record.id}) call {index}", spec)
    return state


def _count_wrong_actions(actual_calls: list[Call], expected_calls: list[dict[str, object]]) -> int:
    actual = [call.as_json() for call in actual_calls]
    return sum(1 for index, call in enumerate(actual)
               if index >= len(expected_calls) or call != expected_calls[index])


def evaluate_record(record: RequestRecord | Mapping[str, object], backend: Backend, today: date,
                    settings: Settings | None = None, *, reasoning: bool = False,
                    known_cases: Path | str | None = None, search: bool = False,
                    search_depth: int = 1, search_width: int = 3,
                    fuzzy_known_cases: bool = False,
                    app: AppSpec | str = "todo") -> dict[str, object]:
    spec = resolve_app(app)
    parsed = record if isinstance(record, RequestRecord) else _parse_record(record, spec)
    if reasoning or search:
        from musdk.runtime.reasoning import KnownCaseStore, ReasoningAgent

        store = (KnownCaseStore(ensure_not_heldout(known_cases), fuzzy=fuzzy_known_cases)
                 if known_cases else None)
        search_options = {}
        if search_depth != 1 or search_width != 3:
            search_options = {"search_depth": search_depth, "search_width": search_width}
        runner = ReasoningAgent(Agent(spec.app, backend, settings), known_cases=store, split=True,
                                search=search, app=spec.app, **search_options)
    else:
        runner = Agent(spec.app, backend, settings)
    result = runner.run(parsed.request, spec.starting_state, today)
    return score_result(parsed, result, spec)


def score_result(record: RequestRecord | Mapping[str, object], result: Result,
                 app: AppSpec | str = "todo") -> dict[str, object]:
    spec = resolve_app(app)
    parsed = record if isinstance(record, RequestRecord) else _parse_record(record, spec)
    actual_calls = [call.as_json() for call in result.calls]
    expected_calls = _expected_calls_json(parsed)
    final_snapshot = spec.app.snapshot(result.state)
    initial_snapshot = spec.app.snapshot(spec.starting_state)
    wrong_actions = _count_wrong_actions(result.calls, expected_calls)
    if parsed.expected_outcome == "done":
        task_success = (
            result.outcome == "done"
            and actual_calls == expected_calls
            and final_snapshot == spec.app.snapshot(_expected_final_state(parsed, spec))
        )
    elif parsed.expected_outcome == "ask":
        task_success = (
            result.outcome == "ask"
            and set(result.ask_for) == set(parsed.expected_ask_for)
            and final_snapshot == initial_snapshot
        )
    else:
        task_success = result.outcome == "decline" and final_snapshot == initial_snapshot
    return {
        "id": parsed.id,
        "category": parsed.category,
        "expected_outcome": parsed.expected_outcome,
        "outcome": result.outcome,
        "outcome_match": result.outcome == parsed.expected_outcome,
        "task_success": task_success,
        "wrong_actions": wrong_actions,
        "calls": actual_calls,
        "ask_for": list(result.ask_for),
        "reason": result.reason,
    }


def _rate(count: int, total: int) -> float:
    return count / total if total else 0.0


def _settings_with_thresholds(thresholds: Mapping[str, float] | None) -> Settings:
    if thresholds is None:
        return Settings()
    return Settings(act_at={**Settings().act_at, **dict(thresholds)})


def _calibrated_backend(backend: Backend, calibration: Mapping[str, float] | None) -> Backend:
    if calibration is None:
        return backend
    from musdk.eval.calibration import CalibratedBackend, Calibration

    return CalibratedBackend(backend, Calibration(dict(calibration)))


def evaluate_dataset(dataset: object, backend: str = "oracle",
                     today: date | None = None, model_path: str | None = None, *,
                     reasoning: bool = False, known_cases: Path | str | None = None,
                     search: bool = False, search_depth: int = 1, search_width: int = 3,
                     fuzzy_known_cases: bool = False,
                     calibration: Mapping[str, float] | None = None,
                     thresholds: Mapping[str, float] | None = None,
                     app: AppSpec | str = "todo") -> dict[str, object]:
    spec = resolve_app(app)
    eval_backends = ("oracle", *backend_names())
    if backend not in eval_backends:
        raise ValueError(f"unknown backend {backend!r}; choose from {', '.join(eval_backends)}")
    effective_today, records = validate_dataset(dataset, today, spec)
    settings = _settings_with_thresholds(thresholds)
    if backend == "oracle":
        record_backends = [OracleBackend(record, spec) for record in records]
    else:
        model_backend = _calibrated_backend(build_backend(backend, model_path), calibration)
        record_backends = [model_backend] * len(records)
    results = [
        evaluate_record(record, record_backend, effective_today, settings,
                        reasoning=reasoning, known_cases=known_cases, search=search,
                        search_depth=search_depth, search_width=search_width,
                        fuzzy_known_cases=fuzzy_known_cases, app=spec)
        for record, record_backend in zip(records, record_backends, strict=True)
    ]
    outcome_counts = Counter(result["outcome"] for result in results)
    successes = sum(bool(result["task_success"]) for result in results)
    outcome_matches = sum(bool(result["outcome_match"]) for result in results)
    per_category = {}
    for category in CATEGORIES:
        in_category = [result for result in results if result["category"] == category]
        category_successes = sum(bool(result["task_success"]) for result in in_category)
        per_category[category] = {
            "total": len(in_category),
            "successes": category_successes,
            "success_rate": _rate(category_successes, len(in_category)),
        }
    total = len(results)
    return {
        "total": total,
        "outcome_matches": outcome_matches,
        "outcome_match_rate": _rate(outcome_matches, total),
        "task_successes": successes,
        "task_success_rate": _rate(successes, total),
        "wrong_actions": sum(int(result["wrong_actions"]) for result in results),
        "done": outcome_counts["done"],
        "ask": outcome_counts["ask"],
        "decline": outcome_counts["decline"],
        "stuck": outcome_counts["stuck"],
        "per_category": per_category,
        "latency": _latency_stats(record_backends),
        "records": results,
    }


def _latency_stats(backends: Iterable[Backend]) -> dict[str, float | int]:
    """Mean and p95 of the model decision latency in ms, over every decision the backends answered."""
    unique = {id(backend): backend for backend in backends}.values()
    latencies = sorted(decision.latency_s * 1000 for backend in unique
                       for decision in getattr(backend, "trace", []) if not decision.is_replayed)
    if not latencies:
        return {"decisions": 0, "mean_ms": 0.0, "p95_ms": 0.0}
    p95 = latencies[min(len(latencies) - 1, math.ceil(0.95 * len(latencies)) - 1)]
    return {"decisions": len(latencies), "mean_ms": sum(latencies) / len(latencies), "p95_ms": p95}


def evaluate_file(path: Path | str, backend: str = "oracle", today: date | None = None,
                  model_path: str | None = None, *, reasoning: bool = False,
                  known_cases: Path | str | None = None, search: bool = False,
                  search_depth: int = 1, search_width: int = 3,
                  fuzzy_known_cases: bool = False,
                  calibration: Mapping[str, float] | None = None,
                  thresholds: Mapping[str, float] | None = None,
                  app: AppSpec | str = "todo") -> dict[str, object]:
    with ensure_not_heldout(path).open(encoding="utf-8") as file:
        dataset = json.load(file)
    return evaluate_dataset(dataset, backend, today, model_path, reasoning=reasoning,
                            known_cases=known_cases, search=search,
                            search_depth=search_depth, search_width=search_width,
                            fuzzy_known_cases=fuzzy_known_cases, calibration=calibration,
                            thresholds=thresholds, app=app)


class OracleBackend(Backend):
    """Answers each closed question from one labelled request record."""

    name = "oracle"

    def __init__(self, record: RequestRecord | Mapping[str, object],
                 app: AppSpec | str = "todo"):
        super().__init__()
        self.app = resolve_app(app)
        self.record = record if isinstance(record, RequestRecord) else _parse_record(record, self.app)

    def _choice(self, state: State, question: str, options: list[str], kind: Kind) -> Decision:
        if question == CAPABLE_QUESTION:
            answer = "no" if self.record.expected_outcome == "decline" else "yes"
            return self._pick(options, question, kind, answer)
        if question == DONE_QUESTION:
            done_calls = state.get("done_so_far", [])
            expected_calls = _expected_calls_json(self.record)
            is_done = (
                self.record.expected_outcome == "done"
                and isinstance(done_calls, list)
                and len(done_calls) >= len(expected_calls)
                and done_calls[:len(expected_calls)] == expected_calls
            )
            return self._pick(options, question, kind, "yes" if is_done else "no")
        if question == TOOL_QUESTION:
            target = self._next_expected_call(state)
            if target is not None:
                label = next((option for option in options if option.startswith(f"{target.tool}: ")), None)
                if label is None:
                    raise ValueError(f"oracle: tool {target.tool!r} is not offered")
                return self._pick(options, question, kind, label)
            no_tool = ALL_DONE if "done_so_far" in state else NONE_FITS
            return self._pick(options, question, kind, no_tool)
        match = _ARG_QUESTION.search(question)
        if match:
            return self._answer_arg_question(state, question, options, kind, match)
        raise ValueError(f"oracle: unknown question {question!r}")

    def _answer_arg_question(self, state: State, question: str, options: list[str], kind: Kind,
                             match: re.Match[str]) -> Decision:
        arg_name, tool_name = match.group(1), match.group(2)
        target = self._next_expected_call(state)
        expected_args = target.args if target is not None else {}
        if arg_name not in expected_args:
            return self._pick(options, question, kind, NOT_SPECIFIED)
        arg = next(arg for arg in self.app.tools_by_name[tool_name].args if arg.name == arg_name)
        label = self._option_for_value(options, arg.kind, expected_args[arg_name], state)
        return self._pick(options, question, kind, label)

    def _next_expected_call(self, state: State) -> ExpectedCall | None:
        done_calls = state.get("done_so_far", [])
        done_count = len(done_calls) if isinstance(done_calls, list) else 0
        if done_count < len(self.record.expected_calls):
            return self.record.expected_calls[done_count]
        if self.record.expected_outcome == "ask" and done_count == 0:
            return self.record.expected_pending
        return None

    def _option_for_value(self, options: list[str], arg_kind: str, value: object, state: State) -> str:
        if arg_kind == "text":
            label = f'"{value}"'
        elif arg_kind == "date":
            iso = value.isoformat() if isinstance(value, date) else str(value)
            label = next((option for option in options if option.endswith(f" {iso})")), "")
        else:
            label = self.app.option_label(arg_kind, value, state)
        if label not in options:
            raise ValueError(f"oracle: expected value {value!r} is not offered in {options!r}")
        return label

    @staticmethod
    def _pick(options: list[str], question: str, kind: Kind, choice: str) -> Decision:
        try:
            index = options.index(choice)
        except ValueError:
            raise ValueError(f"oracle: option {choice!r} is not offered for {question!r}") from None
        probs = [0.0] * len(options)
        probs[index] = 1.0
        return Decision(question, options, probs, kind)


def _calibration_pairs(pairs: Iterable[tuple[float, bool]]) -> list[tuple[float, bool]]:
    checked = []
    for probability, outcome in pairs:
        if not 0.0 <= probability <= 1.0:
            raise ValueError(f"probability must be in [0, 1], got {probability!r}")
        checked.append((float(probability), bool(outcome)))
    if not checked:
        raise ValueError("metrics need at least one (probability, outcome) pair")
    return checked


def brier_score(pairs: Iterable[tuple[float, bool]]) -> float:
    checked = _calibration_pairs(pairs)
    return sum((probability - float(outcome)) ** 2 for probability, outcome in checked) / len(checked)


def expected_calibration_error(pairs: Iterable[tuple[float, bool]], bins: int = 10) -> float:
    if bins < 1:
        raise ValueError("bins must be at least 1")
    checked = _calibration_pairs(pairs)
    in_bin: dict[int, list[tuple[float, bool]]] = {}
    for probability, outcome in checked:
        bin_index = min(int(probability * bins), bins - 1)
        in_bin.setdefault(bin_index, []).append((probability, outcome))
    total = len(checked)
    return sum(
        len(bin_pairs) / total * abs(
            sum(outcome for _, outcome in bin_pairs) / len(bin_pairs)
            - sum(probability for probability, _ in bin_pairs) / len(bin_pairs)
        )
        for bin_pairs in in_bin.values()
    )


def print_summary(report: Mapping[str, object]) -> None:
    print(f"{report['total']} requests: {report['task_successes']} task successes "
          f"({report['task_success_rate']:.1%})")
    print(f"outcome matches: {report['outcome_matches']}/{report['total']}; "
          f"wrong actions: {report['wrong_actions']}")
    print(f"done {report['done']}, ask {report['ask']}, decline {report['decline']}, stuck {report['stuck']}")
    per_category = report["per_category"]
    assert isinstance(per_category, Mapping)
    for category in CATEGORIES:
        stats = per_category[category]
        print(f"  {category}: {stats['successes']}/{stats['total']} ({stats['success_rate']:.1%})")
    records = report["records"]
    assert isinstance(records, list)
    for record in records:
        mark = "ok" if record["task_success"] else "FAIL"
        print(f"  [{mark}] {record['id']} ({record['category']}): outcome {record['outcome']}, "
              f"wrong actions {record['wrong_actions']}")


def __getattr__(name: str) -> object:
    if name == "APP_NAMES":  # read live: apps registered after import still appear
        return registry.APP_NAMES
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m musdk.eval",
                                     description="Evaluate an app agent on a labelled request dataset.")
    parser.add_argument("--app", choices=registry.APP_NAMES, default="todo", help="app to evaluate")
    parser.add_argument("--file", required=True, type=Path, help="dataset JSON path")
    parser.add_argument("--backend", required=True, choices=("oracle", *backend_names()), help="decision backend")
    parser.add_argument("--model", help="model path or id passed to the backend")
    parser.add_argument("--today", type=date.fromisoformat, help="override the dataset reference_date")
    parser.add_argument("--reasoning", action="store_true", help="run the reasoning layer")
    parser.add_argument("--known-cases", type=Path, help="known case JSON path for --reasoning")
    parser.add_argument("--search", action="store_true",
                        help="enable plan search in the reasoning layer (implies --reasoning)")
    parser.add_argument("--search-depth", type=int, default=1,
                        help="maximum plan steps for --search (default: 1)")
    parser.add_argument("--search-width", type=int, default=3,
                        help="tool candidate and beam width for --search (default: 3)")
    parser.add_argument("--fuzzy-known-cases", action="store_true",
                        help="use fuzzy matching for --known-cases instead of exact matching")
    parser.add_argument("--calibration", type=Path, help="calibration report or temperatures JSON")
    parser.add_argument("--json", action="store_true", help="print the report as JSON")
    args = parser.parse_args(argv)
    calibration = thresholds = None
    try:
        if args.calibration is not None:
            from musdk.eval.calibration import load_calibration_file

            calibration, thresholds = load_calibration_file(ensure_not_heldout(args.calibration))
        search_options = {}
        if args.search_depth != 1 or args.search_width != 3:
            search_options = {"search_depth": args.search_depth, "search_width": args.search_width}
        report = evaluate_file(args.file, args.backend, args.today, args.model,
                               reasoning=args.reasoning or args.search,
                               known_cases=args.known_cases, search=args.search,
                               fuzzy_known_cases=args.fuzzy_known_cases,
                               calibration=calibration, thresholds=thresholds,
                               app=args.app, **search_options)
    except (OSError, ValueError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 1
    if args.json:
        print(json.dumps(report, indent=2))
    else:
        print_summary(report)
    return 0


if __name__ == "__main__":
    sys.exit(main())
