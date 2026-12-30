"""Oracle ceiling, dataset validation, evaluation metrics and the CLI, on inline fixtures."""

import copy
import json
import subprocess
import sys
from datetime import date

import pytest

from musdk import eval as eval_module
from musdk.apps.todo import APP, STARTING_STATE
from musdk.backends.lexical import LexicalBackend
from musdk.eval import (
    CATEGORIES,
    OracleBackend,
    brier_score,
    evaluate_dataset,
    evaluate_file,
    evaluate_record,
    expected_calibration_error,
    main,
    validate_dataset,
)
from musdk.eval.calibration import CalibratedBackend
from musdk.runtime import reasoning as reasoning_module
from musdk.runtime.agent import (
    CAPABLE_QUESTION,
    DONE_QUESTION,
    TOOL_QUESTION,
    Agent,
)
from musdk.runtime.compiler import NOT_SPECIFIED
from musdk.runtime.decision import Backend, Decision

REFERENCE_DATE = date(2026, 12, 28)


def sample_dataset():
    return {
        "reference_date": "2026-12-28",
        "requests": [
            {
                "id": "dev-001",
                "request": "mark buy milk as done",
                "category": "complete_single",
                "expected_outcome": "done",
                "expected_calls": [{"tool": "complete_task", "args": {"task": 1}}],
                "expected_pending": None,
                "expected_ask_for": [],
                "notes": "one task completed",
            },
            {
                "id": "dev-002",
                "request": "complete buy milk and set call the dentist due on friday",
                "category": "multi_step",
                "expected_outcome": "done",
                "expected_calls": [
                    {"tool": "complete_task", "args": {"task": 1}},
                    {"tool": "set_due_date", "args": {"task": 2, "due": "2027-01-01"}},
                ],
                "expected_pending": None,
                "expected_ask_for": [],
                "notes": "friday relative to Monday 2026-12-28",
            },
            {
                "id": "dev-003",
                "request": "rename buy milk",
                "category": "missing_value",
                "expected_outcome": "ask",
                "expected_calls": [],
                "expected_pending": {"tool": "rename_task", "args": {"task": 1}},
                "expected_ask_for": ["title"],
                "notes": "new title is missing",
            },
            {
                "id": "dev-004",
                "request": "book a flight to Rome",
                "category": "impossible",
                "expected_outcome": "decline",
                "expected_calls": [],
                "expected_pending": None,
                "expected_ask_for": [],
                "notes": "no travel tool",
            },
        ],
    }


def test_oracle_reaches_full_task_success_on_fixture():
    report = evaluate_dataset(sample_dataset(), "oracle")

    assert report["task_successes"] == report["total"] == 4
    assert report["task_success_rate"] == 1.0
    assert report["outcome_matches"] == 4
    assert report["wrong_actions"] == 0
    assert (report["done"], report["ask"], report["decline"], report["stuck"]) == (2, 1, 1, 0)
    assert set(report["per_category"]) == set(CATEGORIES)
    assert all(report["per_category"][category]["success_rate"] == 1.0 for category in CATEGORIES)
    assert all(record["task_success"] for record in report["records"])


def test_oracle_keeps_known_pending_args_and_asks_for_the_missing_one():
    record = sample_dataset()["requests"][2]
    result = Agent(APP, OracleBackend(record)).run(record["request"], STARTING_STATE, REFERENCE_DATE)

    assert (result.outcome, result.ask_for) == ("ask", ["title"])
    assert result.pending is not None
    assert result.pending.as_json() == {"tool": "rename_task", "args": {"task": 1}}
    assert result.state == STARTING_STATE


def test_evaluation_counts_wrong_actions_and_failed_task_success():
    expected = sample_dataset()["requests"][0]
    mismatched = copy.deepcopy(expected)
    mismatched["expected_calls"][0]["args"]["task"] = 2

    score = evaluate_record(expected, OracleBackend(mismatched), REFERENCE_DATE)

    assert score["outcome_match"] and score["outcome"] == "done"
    assert not score["task_success"]
    assert score["wrong_actions"] == 1
    assert score["calls"] == [{"tool": "complete_task", "args": {"task": 2}}]


def test_validate_dataset_returns_records_and_effective_date():
    today, records = validate_dataset(sample_dataset())
    assert today == REFERENCE_DATE
    assert [record.id for record in records] == ["dev-001", "dev-002", "dev-003", "dev-004"]
    assert validate_dataset(sample_dataset(), date(2026, 12, 28))[0] == REFERENCE_DATE


def test_validate_rejects_duplicate_ids():
    dataset = sample_dataset()
    dataset["requests"][1]["id"] = "dev-001"
    with pytest.raises(ValueError, match="duplicate request id"):
        validate_dataset(dataset)


def test_validate_accepts_an_unquoted_title_with_stop_and_action_words():
    dataset = sample_dataset()
    dataset["requests"][0] = {
        "id": "dev-001",
        "request": "add call the plumber for tomorrow",
        "category": "complete_single",
        "expected_outcome": "done",
        "expected_calls": [{"tool": "add_task", "args": {"title": "call the plumber", "due": "2026-12-29"}}],
        "expected_pending": None,
        "expected_ask_for": [],
    }
    today, records = validate_dataset(dataset)
    assert today == REFERENCE_DATE
    assert records[0].expected_calls[0].args["title"] == "call the plumber"


@pytest.mark.parametrize(("mutate", "error"), [
    (lambda d: d["requests"][0].update(expected_outcome="ask"), "expects outcome"),
    (lambda d: d["requests"][0]["expected_calls"].append(
        {"tool": "complete_task", "args": {"task": 2}}), "needs 1..1 calls"),
    (lambda d: d["requests"][1]["expected_calls"][1]["args"].update(due="2027-01-02"),
     "not parsed from the request"),
    (lambda d: d["requests"][0].update(
        request="add eggs",
        expected_calls=[{"tool": "add_task", "args": {"title": "milk"}}]), "not offered by the request"),
    (lambda d: d["requests"][0]["expected_calls"][0]["args"].update(task=99), "STARTING_STATE"),
    (lambda d: d["requests"][0]["expected_calls"][0]["args"].update(task=3), "expected call rejected"),
    (lambda d: d["requests"][2].update(expected_ask_for=["task"]), "does not match missing required"),
    (lambda d: d["requests"][2].update(expected_pending=None), "needs expected_pending"),
    (lambda d: d["requests"][3].update(expected_ask_for=["title"]), "expected_ask_for must be empty"),
])
def test_validate_rejects_bad_records(mutate, error):
    dataset = sample_dataset()
    mutate(dataset)
    with pytest.raises(ValueError, match=error):
        validate_dataset(dataset)


def test_validate_lets_step_two_use_an_item_step_one_created():
    dataset = sample_dataset()
    dataset["requests"][1] = {
        "id": "dev-002",
        "request": "add 'plan trip' then mark it done",
        "category": "multi_step",
        "expected_outcome": "done",
        "expected_calls": [
            {"tool": "add_task", "args": {"title": "plan trip"}},
            {"tool": "complete_task", "args": {"task": 5}},
        ],
        "expected_pending": None,
        "expected_ask_for": [],
    }
    validate_dataset(dataset)

    dataset["requests"][1]["expected_calls"][1]["args"]["task"] = 6
    with pytest.raises(ValueError, match="no task with id 6 in the state after the earlier calls"):
        validate_dataset(dataset)


def test_report_has_latency_stats():
    latency = evaluate_dataset(sample_dataset(), "oracle")["latency"]
    assert set(latency) == {"decisions", "mean_ms", "p95_ms"}
    assert latency["decisions"] > 0
    assert 0.0 <= latency["mean_ms"] <= latency["p95_ms"]


def test_evaluate_file_and_cli_refuse_heldout_paths(tmp_path, capsys):
    with pytest.raises(ValueError, match="heldout"):
        evaluate_file(tmp_path / "heldout" / "requests.json")
    assert main(["--file", str(tmp_path / "held-out" / "requests.json"), "--backend", "oracle"]) == 1
    assert "refusing heldout path" in capsys.readouterr().err
    known = tmp_path / "heldout" / "known.json"
    with pytest.raises(ValueError, match="heldout"):
        evaluate_record(sample_dataset()["requests"][0], OracleBackend(sample_dataset()["requests"][0]),
                        REFERENCE_DATE, reasoning=True, known_cases=known)


def test_python_dash_m_runs_the_eval_cli():
    completed = subprocess.run([sys.executable, "-m", "musdk.eval", "--help"], capture_output=True,
                               text=True, check=False)
    assert completed.returncode == 0, completed.stderr
    assert "--backend" in completed.stdout


def test_validate_checks_pending_known_args_against_candidates():
    dataset = sample_dataset()
    dataset["requests"][2]["expected_pending"]["args"]["task"] = 99
    with pytest.raises(ValueError, match="STARTING_STATE"):
        validate_dataset(dataset)


def test_validate_allows_a_missing_due_date():
    dataset = sample_dataset()
    dataset["requests"][2] = {
        "id": "dev-003",
        "request": "give buy milk a due date",
        "category": "missing_value",
        "expected_outcome": "ask",
        "expected_calls": [],
        "expected_pending": {"tool": "set_due_date", "args": {"task": 1}},
        "expected_ask_for": ["due"],
    }
    report = evaluate_dataset(dataset, "oracle")
    assert report["per_category"]["missing_value"]["success_rate"] == 1.0


def test_brier_score_matches_known_predictions():
    assert brier_score([(1.0, True), (0.0, False)]) == 0.0
    assert brier_score([(0.8, True), (0.2, False)]) == pytest.approx(0.04)


def test_expected_calibration_error_matches_synthetic_bins():
    pairs = [(0.95, True), (0.85, True), (0.15, False)]
    assert expected_calibration_error(pairs, bins=10) == pytest.approx((0.05 + 0.15 + 0.15) / 3)
    assert expected_calibration_error([(0.9, True), (0.7, False)], bins=1) == pytest.approx(0.3)
    assert expected_calibration_error([(1.0, True)], bins=10) == 0.0


def test_metrics_reject_empty_pairs_and_bad_probabilities():
    with pytest.raises(ValueError, match="at least one"):
        brier_score([])
    with pytest.raises(ValueError, match="at least one"):
        expected_calibration_error([])
    with pytest.raises(ValueError, match="probability"):
        brier_score([(1.2, True)])
    with pytest.raises(ValueError, match="bins"):
        expected_calibration_error([(0.5, True)], bins=0)


def test_cli_prints_oracle_json_report(tmp_path, capsys):
    path = tmp_path / "requests.json"
    path.write_text(json.dumps(sample_dataset()), encoding="utf-8")

    assert main(["--file", str(path), "--backend", "oracle", "--json"]) == 0

    report = json.loads(capsys.readouterr().out)
    assert report["task_success_rate"] == 1.0
    assert report["total"] == 4


def test_cli_runs_lexical_backend_with_today_override(tmp_path, capsys):
    path = tmp_path / "requests.json"
    path.write_text(json.dumps(sample_dataset()), encoding="utf-8")

    assert main(["--file", str(path), "--backend", "lexical", "--today", "2026-12-28"]) == 0

    output = capsys.readouterr().out
    assert "4 requests:" in output
    assert "ask" in output and "decline" in output and "stuck" in output


def test_evaluate_dataset_builds_registered_backend_once_with_model_path(monkeypatch):
    calls = []

    def fake_build_backend(name, path=None, **kwargs):
        calls.append((name, path, kwargs))
        return LexicalBackend()

    monkeypatch.setattr(eval_module, "build_backend", fake_build_backend)

    report = evaluate_dataset(sample_dataset(), "bekko", model_path="models/bekko-v0-17m")

    assert calls == [("bekko", "models/bekko-v0-17m", {})]
    assert report["total"] == 4
    assert set(report["per_category"]) == set(CATEGORIES)


def test_cli_forwards_model_path_and_keeps_report_shape(tmp_path, capsys, monkeypatch):
    path = tmp_path / "requests.json"
    path.write_text(json.dumps(sample_dataset()), encoding="utf-8")
    calls = []

    def fake_build_backend(name, path=None, **kwargs):
        calls.append((name, path))
        return LexicalBackend()

    monkeypatch.setattr(eval_module, "build_backend", fake_build_backend)

    assert main(["--file", str(path), "--backend", "bekko", "--model", "models/bekko",
                 "--json"]) == 0

    assert calls == [("bekko", "models/bekko")]
    report = json.loads(capsys.readouterr().out)
    assert report["total"] == 4
    assert {"total", "task_success_rate", "per_category", "records"} <= set(report)


def _decision(question, options, kind, probs_by_prefix):
    probs = [0.0] * len(options)
    matched = 0
    for index, option in enumerate(options):
        for prefix, probability in probs_by_prefix.items():
            if option.startswith(prefix):
                probs[index] = probability
                matched += 1
                break
    rest = (1.0 - sum(probs)) / (len(options) - matched)
    return Decision(question, options, [probability or rest for probability in probs], kind)


class ConfidenceBackend(Backend):
    name = "scripted-confidence"

    def __init__(self, tool_confidence=0.7):
        super().__init__()
        self.tool_confidence = tool_confidence

    def _choice(self, state, question, options, kind):
        if question == CAPABLE_QUESTION:
            return _decision(question, options, kind, {"yes": 0.9})
        if question == TOOL_QUESTION:
            return _decision(question, options, kind, {"complete_task": self.tool_confidence})
        if question == DONE_QUESTION:
            return _decision(question, options, kind, {"yes": 0.9})
        if question.startswith("Which task"):
            return _decision(question, options, kind, {"buy milk": 0.95})
        return _decision(question, options, kind, {NOT_SPECIFIED: 0.95})


class SplitBackend(Backend):
    name = "scripted-split"

    def _choice(self, state, question, options, kind):
        if question == CAPABLE_QUESTION:
            return _decision(question, options, kind, {"yes": 0.9})
        if question == TOOL_QUESTION:
            return _decision(question, options, kind, {"complete_task": 0.9})
        if question == DONE_QUESTION:
            return _decision(question, options, kind, {"yes": 0.9})
        if question.startswith("Which task"):
            target = "buy milk" if "buy milk" in str(state["request"]) else "call the dentist"
            return _decision(question, options, kind, {target: 0.95})
        return _decision(question, options, kind, {NOT_SPECIFIED: 0.95})


class DeclineBackend(Backend):
    name = "scripted-decline"

    def _choice(self, state, question, options, kind):
        probs = [0.9] + [0.1 / (len(options) - 1)] * (len(options) - 1)
        return Decision(question, options, probs, kind)


def single_complete_dataset():
    dataset = sample_dataset()
    dataset["requests"] = dataset["requests"][:1]
    return dataset


def split_dataset():
    return {
        "reference_date": "2026-12-28",
        "requests": [{
            "id": "split-1",
            "request": "tick off buy milk; tick off call the dentist",
            "category": "multi_step",
            "expected_outcome": "done",
            "expected_calls": [
                {"tool": "complete_task", "args": {"task": 1}},
                {"tool": "complete_task", "args": {"task": 2}},
            ],
            "expected_pending": None,
            "expected_ask_for": [],
        }],
    }


def test_evaluate_dataset_calibration_changes_threshold_outcome(monkeypatch):
    monkeypatch.setattr(eval_module, "build_backend", lambda name, path=None: ConfidenceBackend())

    raw = evaluate_dataset(single_complete_dataset(), "lexical")
    calibrated = evaluate_dataset(single_complete_dataset(), "lexical", calibration={"tool": 2.0})

    assert raw["records"][0]["outcome"] == "done"
    assert raw["task_successes"] == 1
    assert calibrated["records"][0]["outcome"] == "ask"
    assert calibrated["records"][0]["reason"] == "not sure enough for this risk"
    assert calibrated["task_successes"] == 0


def test_evaluate_dataset_thresholds_update_the_gate_from_defaults(monkeypatch):
    monkeypatch.setattr(eval_module, "build_backend", lambda name, path=None: ConfidenceBackend())

    raised = evaluate_dataset(single_complete_dataset(), "lexical", thresholds={"edit": 0.8})
    unrelated = evaluate_dataset(single_complete_dataset(), "lexical", thresholds={"add": 0.99})

    assert raised["records"][0]["outcome"] == "ask"
    assert raised["task_successes"] == 0
    assert unrelated["records"][0]["outcome"] == "done"
    assert unrelated["task_successes"] == 1


def test_evaluate_dataset_reasoning_splits_compound_request(monkeypatch):
    monkeypatch.setattr(eval_module, "build_backend", lambda name, path=None: SplitBackend())

    plain = evaluate_dataset(split_dataset(), "lexical")
    reasoned = evaluate_dataset(split_dataset(), "lexical", reasoning=True)

    assert plain["task_successes"] == 0
    assert reasoned["task_successes"] == 1
    assert reasoned["records"][0]["reason"] == "split"
    assert reasoned["records"][0]["calls"] == [
        {"tool": "complete_task", "args": {"task": 1}},
        {"tool": "complete_task", "args": {"task": 2}},
    ]


def test_evaluate_dataset_reasoning_replays_known_case(tmp_path, monkeypatch):
    known = tmp_path / "known.json"
    known.write_text(json.dumps({
        "mark buy milk as done": [{"tool": "complete_task", "args": {"task": 1}}],
    }), encoding="utf-8")
    monkeypatch.setattr(eval_module, "build_backend", lambda name, path=None: DeclineBackend())

    baseline = evaluate_dataset(single_complete_dataset(), "lexical")
    replayed = evaluate_dataset(single_complete_dataset(), "lexical", reasoning=True, known_cases=known)

    assert baseline["task_successes"] == 0
    assert replayed["task_successes"] == 1
    assert replayed["records"][0]["reason"] == "known case"


def test_evaluate_dataset_fuzzy_known_cases_defaults_to_exact(tmp_path, monkeypatch):
    known = tmp_path / "known.json"
    known.write_text(json.dumps({
        "mark buy milk as done now": [{"tool": "complete_task", "args": {"task": 1}}],
    }), encoding="utf-8")
    monkeypatch.setattr(eval_module, "build_backend", lambda name, path=None: DeclineBackend())

    exact = evaluate_dataset(single_complete_dataset(), "lexical", reasoning=True, known_cases=known)
    fuzzy = evaluate_dataset(single_complete_dataset(), "lexical", reasoning=True, known_cases=known,
                             fuzzy_known_cases=True)

    assert exact["task_successes"] == 0
    assert fuzzy["task_successes"] == 1
    assert fuzzy["records"][0]["reason"] == "known case"


def test_evaluate_dataset_search_implies_reasoning_and_forwards_search(monkeypatch):
    created = []

    class RecordingReasoningAgent:
        def __init__(self, agent, app=None, known_cases=None, split=True, search=False):
            self.agent = agent
            self.known_cases = known_cases
            self.split = split
            self.search = search
            created.append(self)

        def run(self, request, state, today):
            return self.agent.run(request, state, today)

    monkeypatch.setattr(reasoning_module, "ReasoningAgent", RecordingReasoningAgent)

    report = evaluate_dataset(single_complete_dataset(), "oracle", search=True)

    assert report["task_successes"] == 1
    assert len(created) == 1
    assert created[0].search is True
    assert created[0].split is True
    assert created[0].known_cases is None


def test_evaluate_dataset_composes_search_fuzzy_calibration_and_thresholds(tmp_path, monkeypatch):
    known = tmp_path / "known.json"
    created = []

    class RecordingReasoningAgent:
        def __init__(self, agent, app=None, known_cases=None, split=True, search=False):
            self.agent = agent
            self.known_cases = known_cases
            self.split = split
            self.search = search
            created.append(self)

        def run(self, request, state, today):
            return self.agent.run(request, state, today)

    monkeypatch.setattr(reasoning_module, "ReasoningAgent", RecordingReasoningAgent)
    monkeypatch.setattr(eval_module, "build_backend", lambda name, path=None: ConfidenceBackend())

    evaluate_dataset(single_complete_dataset(), "lexical", reasoning=True, search=True,
                     known_cases=known, fuzzy_known_cases=True,
                     calibration={"tool": 2.0}, thresholds={"edit": 0.8})

    assert len(created) == 1
    assert created[0].search is True
    assert created[0].known_cases is not None
    assert created[0].known_cases.fuzzy is True
    assert isinstance(created[0].agent.backend, CalibratedBackend)
    assert created[0].agent.settings.act_at["edit"] == pytest.approx(0.8)
    assert created[0].agent.settings.act_at["add"] == pytest.approx(0.5)


def test_cli_forwards_reasoning_known_cases_and_calibration(tmp_path, capsys, monkeypatch):
    path = tmp_path / "requests.json"
    path.write_text(json.dumps(sample_dataset()), encoding="utf-8")
    known = tmp_path / "known.json"
    calibration_path = tmp_path / "calibration.json"
    calibration_path.write_text(json.dumps({
        "temperatures": {"tool": 2.0},
        "thresholds": {"delete": 0.9},
        "app": "todo",
    }), encoding="utf-8")
    calls = []

    def fake_evaluate_file(file_path, backend, today=None, model_path=None, **kwargs):
        calls.append((file_path, backend, today, model_path, kwargs))
        return {"total": 0}

    monkeypatch.setattr(eval_module, "evaluate_file", fake_evaluate_file)

    assert main(["--file", str(path), "--backend", "lexical", "--reasoning",
                 "--known-cases", str(known), "--calibration", str(calibration_path), "--json"]) == 0

    assert calls == [(path, "lexical", None, None, {
        "reasoning": True,
        "known_cases": known,
        "search": False,
        "fuzzy_known_cases": False,
        "calibration": {"tool": 2.0},
        "thresholds": {"delete": 0.9},
        "app": "todo",
    })]
    assert json.loads(capsys.readouterr().out) == {"total": 0}


def test_cli_forwards_search_and_fuzzy_known_cases(tmp_path, capsys, monkeypatch):
    path = tmp_path / "requests.json"
    path.write_text(json.dumps(sample_dataset()), encoding="utf-8")
    known = tmp_path / "known.json"
    calls = []

    def fake_evaluate_file(file_path, backend, today=None, model_path=None, **kwargs):
        calls.append((file_path, backend, today, model_path, kwargs))
        return {"total": 0}

    monkeypatch.setattr(eval_module, "evaluate_file", fake_evaluate_file)

    assert main(["--file", str(path), "--backend", "lexical", "--search",
                 "--known-cases", str(known), "--fuzzy-known-cases", "--json"]) == 0

    assert calls == [(path, "lexical", None, None, {
        "reasoning": True,
        "known_cases": known,
        "search": True,
        "fuzzy_known_cases": True,
        "calibration": None,
        "thresholds": None,
        "app": "todo",
    })]
    assert json.loads(capsys.readouterr().out) == {"total": 0}


def test_cli_accepts_plain_calibration_dict_and_reports_bad_file(tmp_path, capsys, monkeypatch):
    path = tmp_path / "requests.json"
    path.write_text(json.dumps(sample_dataset()), encoding="utf-8")
    calibration_path = tmp_path / "temperatures.json"
    calibration_path.write_text(json.dumps({"tool": 1.5}), encoding="utf-8")
    calls = []

    def fake_evaluate_file(file_path, backend, today=None, model_path=None, **kwargs):
        calls.append(kwargs)
        return {"total": 0}

    monkeypatch.setattr(eval_module, "evaluate_file", fake_evaluate_file)

    assert main(["--file", str(path), "--backend", "lexical",
                 "--calibration", str(calibration_path), "--json"]) == 0
    assert calls == [{
        "reasoning": False,
        "known_cases": None,
        "search": False,
        "fuzzy_known_cases": False,
        "calibration": {"tool": 1.5},
        "thresholds": None,
        "app": "todo",
    }]
    capsys.readouterr()

    bad = tmp_path / "bad.json"
    bad.write_text("[]", encoding="utf-8")
    assert main(["--file", str(path), "--backend", "oracle", "--calibration", str(bad), "--json"]) == 1
    assert "must contain a JSON object" in capsys.readouterr().err


def test_evaluate_dataset_forwards_search_depth_and_width(monkeypatch):
    created = []

    class RecordingReasoningAgent:
        def __init__(self, agent, app=None, known_cases=None, split=True, search=False,
                     search_depth=1, search_width=3):
            self.agent = agent
            self.known_cases = known_cases
            self.split = split
            self.search = search
            self.search_depth = search_depth
            self.search_width = search_width
            created.append(self)

        def run(self, request, state, today):
            return self.agent.run(request, state, today)

    monkeypatch.setattr(reasoning_module, "ReasoningAgent", RecordingReasoningAgent)

    evaluate_dataset(single_complete_dataset(), "oracle", search=True,
                     search_depth=2, search_width=4)

    assert len(created) == 1
    assert (created[0].search_depth, created[0].search_width) == (2, 4)


def test_cli_forwards_search_depth_and_width(tmp_path, capsys, monkeypatch):
    path = tmp_path / "requests.json"
    path.write_text(json.dumps(sample_dataset()), encoding="utf-8")
    calls = []

    def fake_evaluate_file(file_path, backend, today=None, model_path=None, **kwargs):
        calls.append(kwargs)
        return {"total": 0}

    monkeypatch.setattr(eval_module, "evaluate_file", fake_evaluate_file)

    assert main(["--file", str(path), "--backend", "lexical", "--search",
                 "--search-depth", "2", "--search-width", "4", "--json"]) == 0

    assert calls == [{
        "reasoning": True,
        "known_cases": None,
        "search": True,
        "fuzzy_known_cases": False,
        "calibration": None,
        "thresholds": None,
        "app": "todo",
        "search_depth": 2,
        "search_width": 4,
    }]
    capsys.readouterr()
