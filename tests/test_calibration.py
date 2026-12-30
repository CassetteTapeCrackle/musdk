"""Temperature calibration, pair collection and risk threshold fitting on tiny fixtures."""

import json
import math
from datetime import date

import pytest

from musdk.backends.lexical import LexicalBackend
from musdk.contract.registry import get_app
from musdk.eval import OracleBackend, calibration, validate_dataset
from musdk.eval.calibration import (
    GROUPS,
    CalibratedBackend,
    Calibration,
    CalibrationPair,
    calibration_metrics,
    collect_calibration_pairs,
    compare_calibration,
    filter_records_by_fold,
    fit_risk_thresholds,
    fit_risk_thresholds_on_fold,
    fit_temperatures,
    load_calibration_file,
    main,
    question_group,
    temperature_scale,
)
from musdk.eval.teacher import REFERENCE_DATE
from musdk.runtime.agent import CAPABLE_QUESTION, DONE_QUESTION, TOOL_QUESTION
from musdk.runtime.decision import Backend, Decision


@pytest.mark.parametrize(("question", "group"), [
    (CAPABLE_QUESTION, "capability"),
    (DONE_QUESTION, "done"),
    (TOOL_QUESTION, "tool"),
    ("Which words of the request give the argument `title` of `add_task`?", "argument"),
    ("some other question", "other"),
])
def test_question_group_maps_every_kind(question, group):
    assert question_group(question) == group
    assert group in GROUPS


def test_temperature_scale_is_identity_at_one_and_normalises_input():
    assert temperature_scale([0.2, 0.8], 1.0) == pytest.approx([0.2, 0.8])
    assert temperature_scale([2.0, 2.0], 2.0) == pytest.approx([0.5, 0.5])
    raw = [0.7, 0.2, 0.1]
    softer = temperature_scale(raw, 2.0)
    sharper = temperature_scale(raw, 0.5)
    assert sum(softer) == pytest.approx(1.0)
    assert softer[0] < raw[0]
    assert sharper[0] > raw[0]


@pytest.mark.parametrize(("probs", "temperature"), [
    ([0.0, 1.0], 1.0),
    ([-0.1, 1.1], 1.0),
    ([0.5, 0.5], 0.0),
    ([0.5, 0.5], -1.0),
    ([], 1.0),
])
def test_temperature_scale_rejects_invalid_inputs(probs, temperature):
    with pytest.raises(ValueError):
        temperature_scale(probs, temperature)


class FixedBackend(Backend):
    name = "fixed"

    def __init__(self, probs):
        super().__init__()
        self.probs = list(probs)

    def _choice(self, state, question, options, kind):
        return Decision(question, options, list(self.probs), kind)


def test_calibrated_backend_scales_each_group_with_its_temperature():
    backend = CalibratedBackend(
        FixedBackend([0.8, 0.2]),
        Calibration({"tool": 2.0, "capability": 0.5}),
    )

    tool = backend.choice({}, TOOL_QUESTION, ["a", "b"])
    capability = backend.choice({}, CAPABLE_QUESTION, ["no", "yes"], kind="noul")
    other = backend.choice({}, "unmapped question", ["a", "b"])

    assert tool.probs == pytest.approx(temperature_scale([0.8, 0.2], 2.0))
    assert tool.probs[0] < 0.8
    assert capability.probs == pytest.approx(temperature_scale([0.8, 0.2], 0.5))
    assert capability.probs[0] > 0.8
    assert other.probs == pytest.approx([0.8, 0.2])
    assert backend.name == "calibrated:fixed"


def test_calibration_rejects_non_positive_temperature():
    with pytest.raises(ValueError, match="positive"):
        Calibration({"tool": 0.0})


def test_fit_temperatures_softens_overconfident_tool_decisions():
    pairs = [
        CalibrationPair((0.95, 0.05), 0 if index < 8 else 1, TOOL_QUESTION)
        for index in range(12)
    ]

    calibration = fit_temperatures(pairs)

    temperature = calibration.temperatures["tool"]
    assert temperature > 1.0
    assert calibration.temperature_for(TOOL_QUESTION) == temperature

    def mean_nll(chosen_temperature):
        return sum(
            -math.log(temperature_scale(pair.probs, chosen_temperature)[pair.true_index])
            for pair in pairs
        ) / len(pairs)

    assert mean_nll(temperature) < mean_nll(1.0)
    metrics = compare_calibration(pairs, calibration)
    assert metrics["after"]["brier"] < metrics["before"]["brier"]
    assert metrics["after"]["ece"] < metrics["before"]["ece"]


def test_fit_temperatures_falls_back_to_one_for_a_single_example_and_absent_groups():
    calibration = fit_temperatures([CalibrationPair((0.95, 0.05), 0, CAPABLE_QUESTION)])

    assert calibration.temperatures["capability"] == 1.0
    assert calibration.temperature_for(DONE_QUESTION) == 1.0


def test_calibration_metrics_uses_top_one_confidence_against_correctness():
    pairs = [
        CalibrationPair((0.95, 0.05), 0, TOOL_QUESTION),
        CalibrationPair((0.95, 0.05), 1, TOOL_QUESTION),
    ]
    metrics = calibration_metrics(pairs)

    assert metrics["brier"] == pytest.approx(((0.95 - 1.0) ** 2 + 0.95 ** 2) / 2)
    assert metrics["ece"] == pytest.approx(abs(0.5 - 0.95))


def _tiny_dataset():
    return {
        "reference_date": "2026-12-28",
        "requests": [
            {
                "id": "r1",
                "request": "mark buy milk as done",
                "category": "complete_single",
                "expected_outcome": "done",
                "expected_calls": [{"tool": "complete_task", "args": {"task": 1}}],
                "expected_pending": None,
                "expected_ask_for": [],
            },
            {
                "id": "r2",
                "request": "book a flight to Rome",
                "category": "impossible",
                "expected_outcome": "decline",
                "expected_calls": [],
                "expected_pending": None,
                "expected_ask_for": [],
            },
        ],
    }


def test_collect_calibration_pairs_replays_oracle_and_asks_target_backend():
    today, records = validate_dataset(_tiny_dataset())

    collected = collect_calibration_pairs(records, LexicalBackend(), today)

    assert collected.errors == []
    assert collected.pairs
    questions = {pair.question for pair in collected.pairs}
    assert {CAPABLE_QUESTION, TOOL_QUESTION, DONE_QUESTION} <= questions
    for pair in collected.pairs:
        assert sum(pair.probs) == pytest.approx(1.0)
        assert all(probability > 0 for probability in pair.probs)
        assert 0 <= pair.true_index < len(pair.probs)
        assert question_group(pair.question) in GROUPS


def _table_dataset():
    return {
        "reference_date": "2026-12-28",
        "requests": [
            {
                "id": "table-rename",
                "request": 'rename column role to "title"',
                "category": "complete_single",
                "expected_outcome": "done",
                "expected_calls": [{"tool": "rename_column", "args": {"old": "role", "new": "title"}}],
                "expected_pending": None,
                "expected_ask_for": [],
            },
            {
                "id": "table-cell",
                "request": 'set row 2 role to "Marseille"',
                "category": "complete_single",
                "expected_outcome": "done",
                "expected_calls": [
                    {"tool": "set_cell", "args": {"row": 2, "column": "role", "value": "Marseille"}},
                ],
                "expected_pending": None,
                "expected_ask_for": [],
            },
            {
                "id": "table-delete",
                "request": "delete row 1",
                "category": "complete_single",
                "expected_outcome": "done",
                "expected_calls": [{"tool": "delete_row", "args": {"row": 1}}],
                "expected_pending": None,
                "expected_ask_for": [],
            },
            {
                "id": "table-impossible",
                "request": "sort the table by city",
                "category": "impossible",
                "expected_outcome": "decline",
                "expected_calls": [],
                "expected_pending": None,
                "expected_ask_for": [],
            },
        ],
    }


def test_collect_calibration_pairs_uses_table_app_from_spec():
    today, records = validate_dataset(_table_dataset(), app="table")

    collected = collect_calibration_pairs(records, LexicalBackend(), today, app=get_app("table"))

    assert collected.errors == []
    questions = {pair.question for pair in collected.pairs}
    assert {CAPABLE_QUESTION, TOOL_QUESTION, DONE_QUESTION} <= questions
    assert any("argument `row`" in question for question in questions)
    assert any("argument `column`" in question for question in questions)


class FailingToolBackend(Backend):
    name = "failing-tool"

    def _choice(self, state, question, options, kind):
        if question == TOOL_QUESTION:
            raise RuntimeError("boom")
        probs = [0.5] * len(options)
        return Decision(question, options, probs, kind)


def test_collect_calibration_pairs_records_errors_and_keeps_going():
    today, records = validate_dataset(_tiny_dataset())

    collected = collect_calibration_pairs(records, FailingToolBackend(), today)

    assert any("boom" in error for error in collected.errors)
    assert collected.pairs
    assert all(pair.question != TOOL_QUESTION for pair in collected.pairs)


class WrongDeleteBackend(Backend):
    """Picks delete_task at 0.85 and the wrong task at 0.95, so the default delete gate acts wrongly."""

    name = "wrong-delete"

    def _choice(self, state, question, options, kind):
        if question == CAPABLE_QUESTION:
            return Decision(question, options, [0.01, 0.99], kind)
        if question == TOOL_QUESTION:
            return _pick(options, question, kind, "delete_task: ", 0.85)
        if question.startswith("Which task"):
            return _pick(options, question, kind, "call the dentist", 0.95)
        if question == DONE_QUESTION:
            return Decision(question, ["no", "yes"], [0.01, 0.99], kind)
        return Decision(question, options, [1.0 / len(options)] * len(options), kind)


def _pick(options, question, kind, prefix, probability):
    index = next(index for index, option in enumerate(options) if option.startswith(prefix))
    rest = (1.0 - probability) / (len(options) - 1)
    probs = [probability if position == index else rest for position in range(len(options))]
    return Decision(question, options, probs, kind)


def test_fit_risk_thresholds_raises_delete_bar_to_avoid_wrong_delete():
    dataset = {
        "reference_date": "2026-12-28",
        "requests": [{
            "id": "del-1",
            "request": "delete buy milk",
            "category": "complete_single",
            "expected_outcome": "done",
            "expected_calls": [{"tool": "delete_task", "args": {"task": 1}}],
            "expected_pending": None,
            "expected_ask_for": [],
        }],
    }
    today, records = validate_dataset(dataset)

    result = fit_risk_thresholds(records, WrongDeleteBackend(), today)

    assert result.thresholds["delete"] == pytest.approx(0.85)
    assert result.wrong_actions == 0
    assert result.ask_rate == 1.0
    assert result.task_success_rate == 0.0
    assert result.per_risk["delete"]["total"] == 1
    assert result.per_risk["delete"]["wrong_actions"] == 0
    assert result.per_risk["delete"]["threshold"] == pytest.approx(0.85)


def test_fit_risk_thresholds_keeps_oracle_success_and_validates_grid():
    today, records = validate_dataset(_tiny_dataset())

    class PerRecordOracle(Backend):
        name = "per-record-oracle"

        def _choice(self, state, question, options, kind):
            record = next(
                item for item in records
                if item.request == state.get("request")
            )
            return OracleBackend(record).choice(state, question, options, kind)

    result = fit_risk_thresholds(records, PerRecordOracle(), today)

    assert result.task_success_rate == 1.0
    assert result.wrong_actions == 0
    assert result.ask_rate == 0.0
    with pytest.raises(ValueError, match="candidate grid"):
        fit_risk_thresholds(records, PerRecordOracle(), today, candidate_grid=())


class TwoDeleteBackend(Backend):
    """Deletes buy milk at high confidence, so one delete request is right and one is wrong."""

    name = "two-delete"

    def __init__(self, tool_probability=0.9):
        super().__init__()
        self.tool_probability = tool_probability

    def _choice(self, state, question, options, kind):
        if question == CAPABLE_QUESTION:
            return Decision(question, options, [0.01, 0.99], kind)
        if question == TOOL_QUESTION:
            return _pick(options, question, kind, "delete_task: ", self.tool_probability)
        if question.startswith("Which task"):
            return _pick(options, question, kind, "buy milk", 0.95)
        if question == DONE_QUESTION:
            return Decision(question, ["no", "yes"], [0.01, 0.99], kind)
        return Decision(question, options, [1.0 / len(options)] * len(options), kind)


def _two_delete_dataset():
    return {
        "reference_date": "2026-12-28",
        "requests": [
            {
                "id": "del-good",
                "request": "delete buy milk",
                "category": "complete_single",
                "expected_outcome": "done",
                "expected_calls": [{"tool": "delete_task", "args": {"task": 1}}],
                "expected_pending": None,
                "expected_ask_for": [],
            },
            {
                "id": "del-bad",
                "request": "delete call the dentist",
                "category": "complete_single",
                "expected_outcome": "done",
                "expected_calls": [{"tool": "delete_task", "args": {"task": 2}}],
                "expected_pending": None,
                "expected_ask_for": [],
            },
        ],
    }


def test_fit_risk_thresholds_without_budget_keeps_greedy_threshold():
    today, records = validate_dataset(_two_delete_dataset())

    result = fit_risk_thresholds(records, TwoDeleteBackend(), today, candidate_grid=(0.5, 0.9))

    assert result.thresholds["delete"] == pytest.approx(0.8)
    assert result.task_success_rate == pytest.approx(0.5)
    assert result.wrong_actions == 1
    assert result.feasible is True
    assert result.max_wrong_actions is None


def test_constrained_fit_chooses_safer_threshold_within_wrong_action_budget():
    today, records = validate_dataset(_two_delete_dataset())

    result = fit_risk_thresholds(
        records, TwoDeleteBackend(), today, candidate_grid=(0.5, 0.9), max_wrong_actions=0,
    )

    assert result.thresholds["delete"] == pytest.approx(0.9)
    assert result.task_success_rate == 0.0
    assert result.ask_rate == 1.0
    assert result.wrong_actions == 0
    assert result.feasible is True
    assert result.max_wrong_actions == 0


def test_constrained_fit_supports_per_risk_budgets():
    today, records = validate_dataset(_two_delete_dataset())

    delete_constrained = fit_risk_thresholds(
        records, TwoDeleteBackend(), today, candidate_grid=(0.5, 0.9),
        max_wrong_actions={"delete": 0},
    )
    edit_constrained = fit_risk_thresholds(
        records, TwoDeleteBackend(), today, candidate_grid=(0.5, 0.9),
        max_wrong_actions={"edit": 0},
    )

    assert delete_constrained.thresholds["delete"] == pytest.approx(0.9)
    assert delete_constrained.wrong_actions == 0
    assert delete_constrained.feasible is True
    assert edit_constrained.thresholds["delete"] == pytest.approx(0.5)
    assert edit_constrained.wrong_actions == 1
    assert edit_constrained.feasible is True


def test_constrained_fit_reports_infeasible_safest_baseline():
    today, records = validate_dataset(_two_delete_dataset())

    result = fit_risk_thresholds(
        records, TwoDeleteBackend(tool_probability=1.0), today,
        candidate_grid=(0.5, 0.9), max_wrong_actions=0,
    )

    assert result.thresholds["delete"] == pytest.approx(0.9)
    assert result.wrong_actions == 1
    assert result.feasible is False


def test_fit_risk_thresholds_uses_table_app_and_its_risks():
    today, records = validate_dataset(_table_dataset(), app="table")

    class TableOracle(Backend):
        name = "table-oracle"

        def _choice(self, state, question, options, kind):
            record = next(item for item in records if item.request == state.get("request"))
            return OracleBackend(record, "table").choice(state, question, options, kind)

    result = fit_risk_thresholds(records, TableOracle(), today, app="table")

    assert result.task_success_rate == 1.0
    assert result.wrong_actions == 0
    assert result.ask_rate == 0.0
    assert result.per_risk["delete"]["total"] == 1
    assert result.per_risk["edit"]["total"] == 2
    assert result.per_risk["add"]["total"] == 0


@pytest.mark.parametrize("budget", [-1, True, {"archive": 0}, {"delete": -1}])
def test_constrained_fit_rejects_invalid_budgets(budget):
    today, records = validate_dataset(_two_delete_dataset())

    with pytest.raises(ValueError, match="max_wrong_actions|unknown risk"):
        fit_risk_thresholds(records, TwoDeleteBackend(), today, max_wrong_actions=budget)


def test_fit_risk_thresholds_on_fold_uses_only_tuning_or_calibration(tmp_path):
    dataset = {
        "reference_date": "2026-12-28",
        "requests": [
            {
                "id": "fold-edit",
                "request": "mark buy milk as done",
                "category": "complete_single",
                "expected_outcome": "done",
                "expected_calls": [{"tool": "complete_task", "args": {"task": 1}}],
                "expected_pending": None,
                "expected_ask_for": [],
            },
            {
                "id": "fold-delete",
                "request": "delete buy milk",
                "category": "complete_single",
                "expected_outcome": "done",
                "expected_calls": [{"tool": "delete_task", "args": {"task": 1}}],
                "expected_pending": None,
                "expected_ask_for": [],
            },
        ],
    }
    folds = {
        "seed": 0,
        "assignments": {"fold-edit": "tuning", "fold-delete": "validation"},
    }
    dataset_path = tmp_path / "requests.json"
    dataset_path.write_text(json.dumps(dataset), encoding="utf-8")
    folds_path = tmp_path / "folds.json"
    folds_path.write_text(json.dumps(folds), encoding="utf-8")

    result = fit_risk_thresholds_on_fold(dataset_path, folds_path, LexicalBackend(), fold="tuning")

    assert result.per_risk["edit"]["total"] == 1
    assert result.per_risk["delete"]["total"] == 0
    with pytest.raises(ValueError, match="tuning.*calibration"):
        fit_risk_thresholds_on_fold(dataset_path, folds_path, LexicalBackend(), fold="validation")
    heldout_path = tmp_path / "heldout" / "requests.json"
    heldout_path.parent.mkdir()
    heldout_path.write_text(json.dumps(dataset), encoding="utf-8")
    with pytest.raises(ValueError, match="heldout"):
        fit_risk_thresholds_on_fold(heldout_path, folds_path, LexicalBackend(), fold="calibration")


def test_fit_risk_thresholds_on_fold_supports_table_and_still_refuses_bad_paths(tmp_path):
    dataset = _table_dataset()
    folds = {
        "seed": 0,
        "assignments": {
            "table-rename": "tuning",
            "table-cell": "validation",
            "table-delete": "calibration",
            "table-impossible": "validation",
        },
    }
    dataset_path = tmp_path / "requests.json"
    dataset_path.write_text(json.dumps(dataset), encoding="utf-8")
    folds_path = tmp_path / "folds.json"
    folds_path.write_text(json.dumps(folds), encoding="utf-8")

    result = fit_risk_thresholds_on_fold(
        dataset_path, folds_path, LexicalBackend(), fold="tuning", app="table")

    assert result.per_risk["edit"]["total"] == 1
    assert result.per_risk["delete"]["total"] == 0
    with pytest.raises(ValueError, match="tuning.*calibration"):
        fit_risk_thresholds_on_fold(
            dataset_path, folds_path, LexicalBackend(), fold="validation", app="table")
    heldout_dir = tmp_path / "heldout"
    heldout_dir.mkdir()
    heldout_dataset = heldout_dir / "requests.json"
    heldout_dataset.write_text(json.dumps(dataset), encoding="utf-8")
    with pytest.raises(ValueError, match="heldout"):
        fit_risk_thresholds_on_fold(
            heldout_dataset, folds_path, LexicalBackend(), fold="calibration", app="table")
    heldout_folds = heldout_dir / "folds.json"
    heldout_folds.write_text(json.dumps(folds), encoding="utf-8")
    with pytest.raises(ValueError, match="heldout"):
        fit_risk_thresholds_on_fold(
            dataset_path, heldout_folds, LexicalBackend(), fold="calibration", app="table")


def test_threshold_fixture_uses_reference_date_constant():
    assert REFERENCE_DATE == date(2026, 12, 28)


def test_cli_prints_metrics_thresholds_and_json(tmp_path, capsys):
    path = tmp_path / "requests.json"
    path.write_text(json.dumps(_tiny_dataset()), encoding="utf-8")

    assert main(["--file", str(path), "--backend", "lexical"]) == 0
    output = capsys.readouterr().out
    assert "Brier before" in output and "ECE before" in output
    assert "thresholds:" in output and "outcomes:" in output

    assert main(["--file", str(path), "--backend", "lexical", "--json"]) == 0
    report = json.loads(capsys.readouterr().out)
    assert report["pairs"] > 0
    assert set(report["thresholds"]) == {"add", "edit", "delete"}
    assert "before" in report["brier"] and "after" in report["ece"]
    assert report["max_wrong_actions"] is None
    assert report["feasible"] is True


def test_cli_forwards_wrong_action_budget_and_reports_feasibility(tmp_path, capsys):
    path = tmp_path / "requests.json"
    path.write_text(json.dumps(_tiny_dataset()), encoding="utf-8")

    assert main(["--file", str(path), "--backend", "lexical",
                 "--max-wrong-actions", "0", "--json"]) == 0
    report = json.loads(capsys.readouterr().out)
    assert report["max_wrong_actions"] == 0
    assert report["feasible"] is True

    assert main(["--file", str(path), "--backend", "lexical", "--max-wrong-actions", "0"]) == 0
    assert "wrong-action budget: 0; feasible: yes" in capsys.readouterr().out

    assert main(["--file", str(path), "--backend", "lexical", "--max-wrong-actions", "-1"]) == 1
    assert "--max-wrong-actions" in capsys.readouterr().err


def test_load_calibration_file_reads_report_and_plain_temperatures_dict(tmp_path):
    report_path = tmp_path / "report.json"
    report_path.write_text(json.dumps({
        "temperatures": {"tool": 2.0},
        "thresholds": {"add": 0.6, "edit": 0.7, "delete": 0.9},
        "pairs": 12,
    }), encoding="utf-8")
    plain_path = tmp_path / "temperatures.json"
    plain_path.write_text(json.dumps({"tool": 1.5, "capability": 0.75}), encoding="utf-8")

    assert load_calibration_file(report_path) == (
        {"tool": 2.0}, {"add": 0.6, "edit": 0.7, "delete": 0.9})
    assert load_calibration_file(plain_path) == ({"tool": 1.5, "capability": 0.75}, None)


@pytest.mark.parametrize(("content", "message"), [
    ("{not json", "not valid JSON"),
    ("[]", "must contain a JSON object"),
    ('{"temperatures": []}', "temperatures must be a JSON object"),
    ('{"thresholds": {"add": "high"}}', "must map names to numbers"),
    ('{"tool": true}', "must map names to numbers"),
])
def test_load_calibration_file_reports_malformed_files(tmp_path, content, message):
    path = tmp_path / "bad.json"
    path.write_text(content, encoding="utf-8")
    with pytest.raises(ValueError, match=message):
        load_calibration_file(path)


def test_load_backend_uses_registry_and_lexical_still_works():
    assert isinstance(calibration._load_backend("lexical", None), LexicalBackend)


def test_cli_accepts_registry_backend_and_forwards_model_path(tmp_path, capsys, monkeypatch):
    calls = []

    def fake_build_backend(name, path=None, **kwargs):
        calls.append((name, path, kwargs))
        return LexicalBackend()

    monkeypatch.setattr(calibration, "build_backend", fake_build_backend)
    path = tmp_path / "requests.json"
    path.write_text(json.dumps(_tiny_dataset()), encoding="utf-8")

    assert calibration.main(["--file", str(path), "--backend", "bekko",
                             "--model", "models/fake-bekko", "--json"]) == 0

    assert calls == [("bekko", "models/fake-bekko", {})]
    report = json.loads(capsys.readouterr().out)
    assert report["pairs"] > 0
    assert set(report["thresholds"]) == {"add", "edit", "delete"}


def test_cli_forwards_app_to_pair_collection_and_threshold_fitting(tmp_path, capsys, monkeypatch):
    seen = []
    real_collect = calibration.collect_calibration_pairs
    real_fit = calibration.fit_risk_thresholds

    def spy_collect(records, backend, today=None, app="todo"):
        seen.append(("collect", app))
        return real_collect(records, backend, today, app=app)

    def spy_fit(records, backend, today, candidate_grid=None, max_wrong_actions=None, app="todo"):
        seen.append(("fit", app))
        return real_fit(records, backend, today, candidate_grid, max_wrong_actions, app)

    monkeypatch.setattr(calibration, "collect_calibration_pairs", spy_collect)
    monkeypatch.setattr(calibration, "fit_risk_thresholds", spy_fit)
    path = tmp_path / "table.json"
    path.write_text(json.dumps(_table_dataset()), encoding="utf-8")

    assert calibration.main(["--app", "table", "--file", str(path),
                             "--backend", "lexical", "--json"]) == 0

    report = json.loads(capsys.readouterr().out)
    assert report["pairs"] > 0
    assert set(report["thresholds"]) == {"add", "edit", "delete"}
    assert seen == [("collect", "table"), ("fit", "table")]


def test_temperature_scale_floors_underflowing_probabilities():
    scaled = temperature_scale([0.999999, 0.000001], 0.01)

    assert all(probability > 0 for probability in scaled)
    assert sum(scaled) == pytest.approx(1.0)


def test_fit_temperatures_survives_overconfident_wrong_decisions():
    pairs = [CalibrationPair((1.0 - 1e-15, 1e-15), 1, TOOL_QUESTION) for _ in range(3)]

    result = fit_temperatures(pairs, grid=(0.25, 1.0, 4.0))

    assert result.temperatures["tool"] == 4.0


def test_calibrated_backend_floors_exact_zero_probabilities():
    backend = CalibratedBackend(FixedBackend([1.0, 0.0]), Calibration({"tool": 0.5}))

    decision = backend.choice({}, TOOL_QUESTION, ["a", "b"])

    assert all(probability > 0 for probability in decision.probs)
    assert decision.probs[0] > decision.probs[1]


def test_calibration_rejects_unknown_group_names():
    with pytest.raises(ValueError, match="tools.*capability, done, tool, argument, other"):
        Calibration({"tools": 2.0})


def test_collect_calibration_pairs_keeps_decisions_with_zero_probabilities():
    today, records = validate_dataset(_tiny_dataset())

    collected = collect_calibration_pairs(records, FixedBackend([1.0, 0.0]), today)

    assert not any("positive" in error for error in collected.errors)
    assert any(pair.question == CAPABLE_QUESTION for pair in collected.pairs)


def _fold_files(tmp_path, assignments):
    _, records = validate_dataset(_tiny_dataset())
    ids = [record.id for record in records]
    folds = {"seed": 0, "assignments": {
        request_id: assignments[index % len(assignments)] for index, request_id in enumerate(ids)}}
    folds_path = tmp_path / "folds.json"
    folds_path.write_text(json.dumps(folds), encoding="utf-8")
    return records, folds["assignments"], folds_path


def test_filter_records_by_fold_keeps_one_fit_fold_and_refuses_the_rest(tmp_path):
    records, assignments, folds_path = _fold_files(tmp_path, ["tuning", "calibration", "validation"])

    kept = filter_records_by_fold(records, folds_path, "calibration")

    assert {record.id for record in kept} == {
        request_id for request_id, fold in assignments.items() if fold == "calibration"}
    with pytest.raises(ValueError, match="tuning.*calibration"):
        filter_records_by_fold(records, folds_path, "validation")
    heldout_folds = tmp_path / "heldout" / "folds.json"
    with pytest.raises(ValueError, match="heldout"):
        filter_records_by_fold(records, heldout_folds, "calibration")


def test_cli_fits_on_one_fold_and_reports_progress_on_stderr(tmp_path, capsys):
    folds_path = _fold_files(tmp_path, ["tuning", "calibration"])[2]
    path = tmp_path / "requests.json"
    path.write_text(json.dumps(_tiny_dataset()), encoding="utf-8")

    assert main(["--file", str(path), "--backend", "lexical", "--folds", str(folds_path),
                 "--fold", "calibration", "--json"]) == 0

    captured = capsys.readouterr()
    json.loads(captured.out)
    assert "fitting temperatures" in captured.err
    assert main(["--file", str(path), "--backend", "lexical", "--fold", "tuning"]) == 1
    assert "--fold needs --folds" in capsys.readouterr().err


def test_cli_refuses_heldout_paths(tmp_path, capsys):
    heldout = tmp_path / "heldout" / "requests.json"
    heldout.parent.mkdir()
    heldout.write_text(json.dumps(_tiny_dataset()), encoding="utf-8")
    assert main(["--file", str(heldout), "--backend", "lexical"]) == 1
    assert "heldout" in capsys.readouterr().err
    with pytest.raises(ValueError, match="heldout"):
        load_calibration_file(tmp_path / "heldout" / "temps.json")


def test_cli_accepts_apps_registered_after_import(tmp_path, capsys, monkeypatch):
    from dataclasses import replace

    from musdk.contract import registry

    monkeypatch.setattr(registry, "APPS_BY_NAME", dict(registry.APPS_BY_NAME))
    monkeypatch.setattr(registry, "APP_NAMES", registry.APP_NAMES)
    registry.register_app(replace(get_app("todo"), name="late-todo"))
    path = tmp_path / "requests.json"
    path.write_text(json.dumps(_tiny_dataset()), encoding="utf-8")

    assert main(["--app", "late-todo", "--file", str(path), "--backend", "lexical", "--json"]) == 0
    assert json.loads(capsys.readouterr().out)["pairs"] > 0
