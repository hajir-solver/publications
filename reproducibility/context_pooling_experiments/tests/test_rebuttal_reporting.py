from __future__ import annotations

import importlib.util
import json
import math
from pathlib import Path

import pytest


SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "summarize_rebuttal_diagnostics.py"
spec = importlib.util.spec_from_file_location("rebuttal_reporting", SCRIPT)
reporting = importlib.util.module_from_spec(spec)
assert spec.loader is not None
spec.loader.exec_module(reporting)


def raw_result(seed=201, regrets=(1.0, 2.0, 3.0), diagnostics=True):
    job = {
        "study": "exact", "split": "evaluation", "arm": "nonlinear_context_replay",
        "tier": "E", "resolution": 4, "statistical_bonus_scale": 0.1,
        "tolerance_mode": "original", "episodes": len(regrets), "horizon": 20,
        "c_max": 20, "confidence_p": 0.05, "seed": seed, "job_id": f"job{seed}",
    }
    episodes = [
        {"episode": i + 1, "pseudo_regret": r,
         "cumulative_pseudo_regret": sum(regrets[:i + 1]),
         "early_stage_all_actions_clipped": i % 2,
         "early_stage_physical_decisions": 10}
        for i, r in enumerate(regrets)
    ]
    rows = [
        {"stage": h, "all_actions_seen": False, "all_actions_at_ceiling": True,
         "clipping_changed_argmax": None, "chosen": {"seen": False,
         "bonus_covers_error": None, "directional_error": None}}
        for h in range(1, 21)
    ]
    return {
        "schema_version": "rebuttal-v1", "status": "completed", "job": job,
        "metadata": {"source_sha256": "test-source"}, "episodes": episodes,
        "diagnostics": [{"episode": 1, "rows": rows}] if diagnostics else [],
    }


def test_nulls_are_excluded_and_eligibility_is_distinct_from_observation():
    raw = raw_result()
    rows = raw["diagnostics"][0]["rows"]
    for i, value in enumerate((True, False, None)):
        rows[i]["all_actions_seen"] = True
        rows[i]["clipping_changed_argmax"] = value
        rows[i]["chosen"] = {
            "seen": True, "bonus_covers_error": value,
            "directional_error": None if value is None else i + 1,
        }
    summary, checkpoints, _ = reporting.summarize_result(raw)
    assert summary["sampled_rows"] == checkpoints[0]["sampled_rows"] == 20
    assert summary["clipping_eligible_all_seen_rows"] == 3
    assert summary["clipping_changed_argmax_denominator"] == 2
    assert summary["clipping_changed_argmax_fraction"] == 0.5
    assert summary["chosen_seen_rows"] == 3
    assert summary["chosen_bonus_covers_error_denominator"] == 2
    assert summary["chosen_bonus_covers_error_fraction"] == 0.5
    assert summary["chosen_directional_error_n"] == 2
    assert summary["chosen_directional_error_mean"] == 1.5


def test_clipping_uses_all_stored_episodes_and_missing_counter_is_not_zero():
    raw = raw_result()
    summary, _, _ = reporting.summarize_result(raw, window=2)
    assert summary["late_clipping_numerator"] == 1
    assert summary["late_clipping_denominator"] == 20
    assert summary["late_clipping_fraction"] == 0.05
    raw["episodes"][-1]["early_stage_all_actions_clipped"] = None
    summary, _, _ = reporting.summarize_result(raw, window=2)
    assert summary["late_clipping_fraction"] is None
    assert summary["late_clipping_observed_episodes"] == 1


def test_curves_use_whole_seed_se_and_preserve_budget_and_source_groups():
    a = reporting.summarize_result(raw_result(seed=201, regrets=(1, 1, 1)))[2]
    b = reporting.summarize_result(raw_result(seed=202, regrets=(3, 3, 3)))[2]
    combined = reporting.aggregate_curves(a + b)
    last = combined[-1]
    assert last["cumulative_pseudo_regret_mean"] == 6
    assert last["cumulative_pseudo_regret_standard_error"] == pytest.approx(3)
    assert last["n_seeds"] == 2
    one = reporting.aggregate_curves(a)
    assert one[-1]["cumulative_pseudo_regret_standard_error"] is None
    assert one[-1]["evidence_scope"] == "integration_only_short_budget"
    changed = [{**r, "source_sha256": "other-source"} for r in b]
    assert len(reporting.aggregate_curves(a + changed)) == 6
    with pytest.raises(ValueError, match="duplicate seed"):
        reporting.aggregate_curves(a + a)


def test_checkpoint_completeness_and_cumulative_integrity_are_validated():
    raw = raw_result()
    raw["diagnostics"][0]["rows"].pop()
    with pytest.raises(ValueError, match="one row per stage"):
        reporting.summarize_result(raw)
    raw = raw_result()
    raw["episodes"][-1]["cumulative_pseudo_regret"] = 200
    with pytest.raises(ValueError, match="inconsistent cumulative"):
        reporting.summarize_result(raw)
    with pytest.raises(ValueError, match="finite"):
        reporting.summarize_rows([{"chosen": {"seen": True, "directional_error": math.nan}}])


def test_point_limit_and_reporting_files(tmp_path):
    points = reporting.episode_points(10000)
    assert len(points) == 100 and points[0] == 1 and points[-1] == 10000
    raw_dir, output = tmp_path / "raw", tmp_path / "report"
    raw_dir.mkdir()
    raw = raw_result(diagnostics=False)
    raw["job"]["arm"] = "ucbvi_ch"
    (raw_dir / "job.json").write_text(json.dumps(raw))
    result = reporting.run_reporting(raw_dir, output)
    assert result["completed_jobs_read"] == 1
    assert result["checkpoint_records"] == 0
    assert not result["planned_grid_completeness_checked"]
    assert "ucbvi_ch" in (output / "learningcurves.csv").read_text()
    assert "not_recorded" in (output / "diagnostics_by_job.csv").read_text()
    notes = (output / "reporting_notes.md").read_text()
    assert "integration-only" in notes and "different confidence normalizations" in notes
