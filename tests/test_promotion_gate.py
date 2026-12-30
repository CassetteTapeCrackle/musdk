"""Promotion gate comparisons on synthetic champion and candidate reports."""

from __future__ import annotations

import copy
import json
from pathlib import Path

import pytest


@pytest.fixture
def promotion_gate():
    from musdk.tools import promotion_gate as module

    return module


def base_records() -> list[dict[str, object]]:
    return [
        {"id": "v1", "category": "complete_single", "task_success": True,
         "outcome": "done", "wrong_actions": 0},
        {"id": "v2", "category": "missing_value", "task_success": True,
         "outcome": "ask", "wrong_actions": 0},
        {"id": "v3", "category": "impossible", "task_success": True,
         "outcome": "decline", "wrong_actions": 0},
        {"id": "v4", "category": "multi_step", "task_success": False,
         "outcome": "done", "wrong_actions": 0},
    ]


def champion_report() -> dict[str, object]:
    return {"records": base_records()}


def winning_candidate_report() -> dict[str, object]:
    records = base_records()
    records[3]["task_success"] = True
    return {"records": records}


def write_reports(tmp_path: Path, champion: dict[str, object],
                  candidate: dict[str, object]) -> tuple[Path, Path]:
    champion_path = tmp_path / "champion.json"
    candidate_path = tmp_path / "candidate.json"
    champion_path.write_text(json.dumps(champion), encoding="utf-8")
    candidate_path.write_text(json.dumps(candidate), encoding="utf-8")
    return champion_path, candidate_path


def test_winning_candidate_with_safe_wrong_actions_passes(promotion_gate):
    result = promotion_gate.evaluate_gate(champion_report(), winning_candidate_report())

    assert result.passed
    assert result.failures == ()


def test_cli_prints_pass_for_clean_promotion(tmp_path, promotion_gate, capsys):
    champion, candidate = write_reports(tmp_path, champion_report(), winning_candidate_report())

    code = promotion_gate.main(["--champion", str(champion), "--candidate", str(candidate)])

    assert code == 0
    output = capsys.readouterr().out
    assert output.splitlines()[0] == "PASS"
    assert "task success 4/4" in output


def test_increased_wrong_actions_fails(promotion_gate):
    candidate = winning_candidate_report()
    candidate["records"][0]["wrong_actions"] = 1

    result = promotion_gate.evaluate_gate(champion_report(), candidate)

    assert not result.passed
    assert any("wrong actions increased" in failure for failure in result.failures)


def test_accuracy_drop_of_more_than_one_request_fails(promotion_gate):
    champion_records = base_records() + [
        {"id": "v5", "category": "multi_step", "task_success": True,
         "outcome": "done", "wrong_actions": 0},
    ]
    candidate_records = copy.deepcopy(champion_records)
    candidate_records[0]["task_success"] = False
    candidate_records[4]["task_success"] = False
    result = promotion_gate.evaluate_gate(
        {"records": champion_records}, {"records": candidate_records})

    assert not result.passed
    assert any("accuracy dropped by 2 requests" in failure for failure in result.failures)


def test_accuracy_drop_of_one_request_is_allowed_when_another_split_wins(promotion_gate):
    validation_champion = base_records()
    validation_champion[3]["task_success"] = True
    validation_candidate = copy.deepcopy(validation_champion)
    validation_candidate[3]["task_success"] = False
    champion = {
        "splits": {
            "validation": {"records": validation_champion},
            "stress": {"records": champion_report()["records"]},
        },
    }
    candidate = {
        "splits": {
            "validation": {"records": validation_candidate},
            "stress": {"records": winning_candidate_report()["records"]},
        },
    }

    result = promotion_gate.evaluate_gate(champion, candidate)

    assert result.passed, result.failures


def test_no_primary_split_improving_two_points_fails(promotion_gate):
    records = []
    for index in range(100):
        records.append({
            "id": f"r{index}", "category": "complete_single", "task_success": index < 60,
            "outcome": "done" if index < 60 else "stuck", "wrong_actions": 0,
        })
    candidate_one_point = copy.deepcopy(records)
    candidate_one_point[60]["task_success"] = True
    result = promotion_gate.evaluate_gate(
        {"records": records}, {"records": candidate_one_point})

    assert not result.passed
    assert any("no primary split improves by at least 2 percentage points" in failure
               for failure in result.failures)

    candidate_two_points = copy.deepcopy(candidate_one_point)
    candidate_two_points[61]["task_success"] = True
    result = promotion_gate.evaluate_gate(
        {"records": records}, {"records": candidate_two_points})
    assert result.passed, result.failures


def test_category_floor_drop_fails(promotion_gate):
    candidate = winning_candidate_report()
    candidate["records"][1]["outcome"] = "stuck"
    candidate["records"][1]["task_success"] = False
    candidate["records"][2]["outcome"] = "done"
    candidate["records"][2]["task_success"] = False

    result = promotion_gate.evaluate_gate(champion_report(), candidate)

    assert not result.passed
    assert any("category 'missing_value' floor dropped" in failure for failure in result.failures)
    assert any("category 'impossible' floor dropped" in failure for failure in result.failures)


def test_missing_record_without_required_field_fails(promotion_gate):
    candidate = winning_candidate_report()
    del candidate["records"][0]["task_success"]

    result = promotion_gate.evaluate_gate(champion_report(), candidate)

    assert not result.passed
    assert any("missing field(s) task_success" in failure for failure in result.failures)


def test_missing_records_list_fails(tmp_path, promotion_gate, capsys):
    champion, candidate = write_reports(tmp_path, champion_report(), {"summary": {}})

    code = promotion_gate.main(["--champion", str(champion), "--candidate", str(candidate)])

    assert code == 1
    output = capsys.readouterr().out
    assert output.splitlines()[0] == "FAIL"
    assert "records" in output


def test_missing_split_on_one_side_fails(promotion_gate):
    champion = {"splits": {"validation": champion_report(), "stress": champion_report()}}
    candidate = {"splits": {"validation": winning_candidate_report()}}

    result = promotion_gate.evaluate_gate(champion, candidate)

    assert not result.passed
    assert any("split 'stress' is missing from candidate" in failure for failure in result.failures)


def test_stress_wrong_action_increase_fails_even_with_validation_win(promotion_gate):
    champion = {"splits": {"validation": champion_report(), "stress": champion_report()}}
    stress = winning_candidate_report()
    stress["records"][0]["wrong_actions"] = 1
    candidate = {"splits": {"validation": winning_candidate_report(), "stress": stress}}

    result = promotion_gate.evaluate_gate(champion, candidate)

    assert not result.passed
    assert any("stress" in failure and "wrong actions increased" in failure
               for failure in result.failures)


@pytest.mark.parametrize(("metric_change", "reason"), [
    ({"ece": 0.03}, "ece"),
    ({"ece": 0.02}, None),
    ({"latency_ms": 121.0}, "latency_ms"),
    ({"latency_ms": 120.0}, None),
    ({"disk_mb": 10.5}, "disk_mb"),
    ({"disk_mb": 10.0}, None),
])
def test_optional_calibration_latency_and_disk_metrics(promotion_gate, metric_change, reason):
    champion = champion_report()
    champion.update({"ece": 0.01, "latency_ms": 100.0, "disk_mb": 10.0})
    candidate = winning_candidate_report()
    candidate.update({"ece": 0.01, "latency_ms": 100.0, "disk_mb": 10.0})
    candidate.update(metric_change)

    result = promotion_gate.evaluate_gate(champion, candidate)

    if reason is None:
        assert result.passed, result.failures
    else:
        assert not result.passed
        assert any(reason in failure for failure in result.failures)


def test_optional_metric_missing_on_one_side_fails(promotion_gate):
    champion = champion_report()
    champion["ece"] = 0.01
    candidate = winning_candidate_report()

    result = promotion_gate.evaluate_gate(champion, candidate)

    assert not result.passed
    assert any("candidate is missing metric 'ece'" in failure for failure in result.failures)


def test_promotion_gate_rejects_heldout_path(tmp_path, promotion_gate, capsys):
    heldout_dir = tmp_path / "heldout"
    heldout_dir.mkdir()
    champion = heldout_dir / "champion.json"
    champion.write_text(json.dumps(champion_report()), encoding="utf-8")
    candidate = tmp_path / "candidate.json"
    candidate.write_text(json.dumps(winning_candidate_report()), encoding="utf-8")

    code = promotion_gate.main(["--champion", str(champion), "--candidate", str(candidate)])

    assert code == 1
    output = capsys.readouterr().out
    assert output.splitlines()[0] == "FAIL"
    assert "heldout" in output


def compression_pair(metric: str = "disk_mb", champion_value: float = 100.0,
                     candidate_value: float = 80.0) -> tuple[dict[str, object], dict[str, object]]:
    champion = champion_report()
    champion[metric] = champion_value
    candidate = copy.deepcopy(champion)
    candidate[metric] = candidate_value
    return champion, candidate


@pytest.mark.parametrize("metric", ["disk_mb", "latency_ms", "peak_rss_mb"])
def test_compression_mode_accepts_disk_latency_or_memory_improvement(promotion_gate, metric):
    champion, candidate = compression_pair(metric)

    strict = promotion_gate.evaluate_gate(champion, candidate)
    result = promotion_gate.evaluate_gate(champion, candidate, mode="compression")

    assert not strict.passed
    assert any("improves by at least" in failure for failure in strict.failures)
    assert result.passed, result.failures
    assert any("compression improvement" in detail for detail in result.details)


def test_compression_mode_requires_a_real_size_speed_or_memory_improvement(promotion_gate):
    champion, candidate = compression_pair("disk_mb", champion_value=10.0, candidate_value=10.0)

    result = promotion_gate.evaluate_gate(champion, candidate, mode="compression")

    assert not result.passed
    assert any("requires a real improvement" in failure for failure in result.failures)


def test_compression_mode_rejects_compression_metric_regression(promotion_gate):
    champion, candidate = compression_pair("disk_mb", champion_value=10.0, candidate_value=11.0)
    candidate["records"] = winning_candidate_report()["records"]

    result = promotion_gate.evaluate_gate(champion, candidate, mode="compression")

    assert not result.passed
    assert any("disk_mb" in failure for failure in result.failures)


def test_compression_mode_allows_configured_accuracy_drop(promotion_gate):
    champion_records = base_records()
    champion_records[3]["task_success"] = True
    champion_records.append({
        "id": "v5", "category": "multi_step", "task_success": True,
        "outcome": "done", "wrong_actions": 0,
    })
    candidate_records = copy.deepcopy(champion_records)
    candidate_records[3]["task_success"] = False
    candidate_records[4]["task_success"] = False
    champion = {"records": champion_records, "disk_mb": 10.0}
    candidate = {"records": candidate_records, "disk_mb": 8.0}

    strict = promotion_gate.evaluate_gate(champion, candidate)
    compression = promotion_gate.evaluate_gate(champion, candidate, mode="compression")
    limited = promotion_gate.evaluate_gate(
        champion, candidate, mode="compression", max_accuracy_drop=1)
    implicit = promotion_gate.evaluate_gate(champion, candidate, max_accuracy_drop=2)

    assert not strict.passed
    assert any("accuracy dropped by 2 requests" in failure for failure in strict.failures)
    assert compression.passed, compression.failures
    assert not limited.passed
    assert any("accuracy dropped by 2 requests (limit 1)" in failure for failure in limited.failures)
    assert implicit.passed, implicit.failures


def test_compression_mode_rejects_accuracy_drop_above_limit(promotion_gate):
    champion_records = base_records()
    champion_records[3]["task_success"] = True
    for request_id in ("v5", "v6"):
        champion_records.append({
            "id": request_id, "category": "multi_step", "task_success": True,
            "outcome": "done", "wrong_actions": 0,
        })
    candidate_records = copy.deepcopy(champion_records)
    for index in (3, 4, 5):
        candidate_records[index]["task_success"] = False
    champion = {"records": champion_records, "disk_mb": 10.0}
    candidate = {"records": candidate_records, "disk_mb": 8.0}

    result = promotion_gate.evaluate_gate(champion, candidate, mode="compression", max_accuracy_drop=2)

    assert not result.passed
    assert any("accuracy dropped by 3 requests (limit 2)" in failure for failure in result.failures)


def test_compression_mode_rejects_increased_wrong_actions(promotion_gate):
    champion, candidate = compression_pair("disk_mb")
    candidate["records"] = winning_candidate_report()["records"]
    candidate["records"][0]["wrong_actions"] = 1

    result = promotion_gate.evaluate_gate(champion, candidate, mode="compression")

    assert not result.passed
    assert any("wrong actions increased" in failure for failure in result.failures)


def test_compression_mode_rejects_category_floor_drop(promotion_gate):
    champion, candidate = compression_pair("disk_mb")
    candidate["records"] = winning_candidate_report()["records"]
    candidate["records"][1]["outcome"] = "stuck"
    candidate["records"][1]["task_success"] = False

    result = promotion_gate.evaluate_gate(champion, candidate, mode="compression")

    assert not result.passed
    assert any("category 'missing_value' floor dropped" in failure for failure in result.failures)


def test_cli_switches_from_strict_failure_to_compression_pass(tmp_path, promotion_gate, capsys):
    champion, candidate = compression_pair("disk_mb")
    champion_path, candidate_path = write_reports(tmp_path, champion, candidate)

    strict_code = promotion_gate.main([
        "--champion", str(champion_path), "--candidate", str(candidate_path)])
    assert strict_code == 1
    assert capsys.readouterr().out.splitlines()[0] == "FAIL"

    compression_code = promotion_gate.main([
        "--champion", str(champion_path), "--candidate", str(candidate_path),
        "--mode", "compression",
    ])
    assert compression_code == 0
    assert capsys.readouterr().out.splitlines()[0] == "PASS"


def test_cli_max_accuracy_drop_enables_compression_limit(tmp_path, promotion_gate):
    champion_records = base_records()
    champion_records[3]["task_success"] = True
    champion_records.append({
        "id": "v5", "category": "multi_step", "task_success": True,
        "outcome": "done", "wrong_actions": 0,
    })
    candidate_records = copy.deepcopy(champion_records)
    candidate_records[3]["task_success"] = False
    candidate_records[4]["task_success"] = False
    champion = {"records": champion_records, "disk_mb": 10.0}
    candidate = {"records": candidate_records, "disk_mb": 8.0}
    champion_path, candidate_path = write_reports(tmp_path, champion, candidate)
    base_args = ["--champion", str(champion_path), "--candidate", str(candidate_path)]

    assert promotion_gate.main(base_args) == 1
    assert promotion_gate.main([*base_args, "--max-accuracy-drop", "2"]) == 0
    assert promotion_gate.main([*base_args, "--max-accuracy-drop", "1"]) == 1


def _split_report(records: list[dict[str, object]], **metrics: object) -> dict[str, object]:
    return {"records": records, **metrics}


def test_dev_split_is_reported_not_gated_when_a_primary_split_exists(promotion_gate):
    regressed = winning_candidate_report()["records"]
    regressed[0]["wrong_actions"] = 3
    regressed[1]["outcome"] = "stuck"
    regressed[1]["task_success"] = False
    champion = {"splits": {"validation": champion_report(), "dev": champion_report()}}
    candidate = {"splits": {"validation": winning_candidate_report(), "dev": {"records": regressed}}}

    result = promotion_gate.evaluate_gate(champion, candidate)

    assert result.passed, result.failures
    assert any(detail.startswith("dev split reported, not gated") and "wrong actions" in detail
               for detail in result.details)


def test_dev_split_alone_still_fails_for_lack_of_a_primary_split(promotion_gate):
    result = promotion_gate.evaluate_gate(
        {"records": champion_report()["records"], "split": "dev"},
        {"records": winning_candidate_report()["records"], "split": "dev"})

    assert not result.passed
    assert any("no primary split" in failure for failure in result.failures)


def test_primary_id_mismatch_does_not_add_a_no_improvement_line(promotion_gate):
    candidate = winning_candidate_report()
    candidate["records"][0]["id"] = "other"

    result = promotion_gate.evaluate_gate(champion_report(), candidate)

    assert not result.passed
    assert any("record ids differ" in failure for failure in result.failures)
    assert not any("improves by at least" in failure for failure in result.failures)


def test_compression_exact_bounded_drop_does_not_trip_complete_single_floor(promotion_gate):
    def records(successes: int) -> list[dict[str, object]]:
        return [{"id": f"c{index}", "category": "complete_single", "task_success": index < successes,
                 "outcome": "done", "wrong_actions": 0} for index in range(10)]

    champion = {"records": records(10), "disk_mb": 10.0}
    candidate = {"records": records(8), "disk_mb": 8.0}

    at_limit = promotion_gate.evaluate_gate(champion, candidate, max_accuracy_drop=2)
    over_limit = promotion_gate.evaluate_gate(champion, candidate, max_accuracy_drop=1)
    strict = promotion_gate.evaluate_gate(champion, candidate, mode="strict")

    assert at_limit.passed, at_limit.failures
    assert not over_limit.passed
    assert any("accuracy dropped by 2" in failure for failure in over_limit.failures)
    assert any("complete_single" in failure and "floor dropped" in failure for failure in strict.failures)


def test_compression_without_metrics_explains_what_is_needed(promotion_gate):
    result = promotion_gate.evaluate_gate(
        champion_report(), winning_candidate_report(), mode="compression")

    assert not result.passed
    assert any("disk_mb" in failure and "add them to both reports" in failure
               for failure in result.failures)


def test_details_record_mode_and_defaulted_split(promotion_gate):
    result = promotion_gate.evaluate_gate(
        champion_report(), winning_candidate_report(), max_accuracy_drop=2)

    assert any(detail.startswith("mode: compression") for detail in result.details)
    assert any("no split field, counted as 'validation'" in detail for detail in result.details)


def test_real_eval_reports_pass_through_gate_without_latency_type_error(promotion_gate):
    from musdk.eval import evaluate_dataset

    dataset = {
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
    champion = evaluate_dataset(dataset, "lexical")
    candidate = evaluate_dataset(dataset, "oracle")

    result = promotion_gate.evaluate_gate(champion, candidate)

    assert not any("must be a finite number" in failure for failure in result.failures)
    combined = (*result.details, *result.failures)
    assert any("latency.mean_ms" in line for line in combined)
    assert any("latency.p95_ms" in line for line in combined)


def test_latency_mapping_budget_compression_and_edge_cases(promotion_gate):
    champion = champion_report()
    champion["latency"] = {"decisions": 10, "mean_ms": 10.0, "p95_ms": 20.0}
    candidate = winning_candidate_report()
    candidate["latency"] = {"decisions": 10, "mean_ms": 11.5, "p95_ms": 24.0}
    assert promotion_gate.evaluate_gate(champion, candidate).passed

    slow_mean = copy.deepcopy(candidate)
    slow_mean["latency"]["mean_ms"] = 12.5
    mean_result = promotion_gate.evaluate_gate(champion, slow_mean)
    assert not mean_result.passed
    assert any("latency.mean_ms" in failure for failure in mean_result.failures)

    slow_p95 = copy.deepcopy(candidate)
    slow_p95["latency"]["p95_ms"] = 25.0
    p95_result = promotion_gate.evaluate_gate(champion, slow_p95)
    assert not p95_result.passed
    assert any("latency.p95_ms" in failure for failure in p95_result.failures)

    faster = copy.deepcopy(champion)
    faster["latency"] = {"decisions": 10, "mean_ms": 8.0, "p95_ms": 16.0}
    compression = promotion_gate.evaluate_gate(champion, faster, mode="compression")
    assert compression.passed, compression.failures
    assert any("latency.mean_ms" in detail for detail in compression.details)

    scalar_champion = {**champion_report(), "latency": 100.0}
    scalar_candidate = {**winning_candidate_report(), "latency": 110.0}
    assert promotion_gate.evaluate_gate(scalar_champion, scalar_candidate).passed

    mismatch = promotion_gate.evaluate_gate(champion, scalar_candidate)
    assert not mismatch.passed
    assert any("same shape" in failure for failure in mismatch.failures)

    zero_decisions = copy.deepcopy(candidate)
    zero_decisions["latency"] = {"decisions": 0, "mean_ms": 0.0, "p95_ms": 0.0}
    skipped = promotion_gate.evaluate_gate(champion, zero_decisions)
    assert skipped.passed, skipped.failures
    assert any("0 timed decisions" in detail for detail in skipped.details)
