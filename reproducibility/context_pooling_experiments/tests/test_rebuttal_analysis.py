from __future__ import annotations

import csv
import json
import math

import pytest

from context_replay.rebuttal_analysis import (
    analyze_results,
    group_metrics,
    load_manifest,
    paired_comparisons,
    seed_metrics,
    select_calibration,
    selected_evaluation_rows,
)


def result(
    *, arm="pool", seed=101, split="calibration", scale=0.1,
    regrets=(1.0, 2.0, 3.0), tolerance="original",
):
    job = {
        "job_id": f"{arm}_{tolerance}_{split}_{seed}_{scale}",
        "study": "exact", "split": split, "arm": arm, "tier": "E",
        "resolution": 4, "episodes": len(regrets), "c_max": 20,
        "horizon": 20, "seed": seed, "statistical_bonus_scale": scale,
        "tolerance_mode": tolerance, "confidence_p": 0.05,
    }
    return {
        "status": "completed", "job": job,
        "episodes": [
            {"episode": index + 1, "pseudo_regret": value,
             "cumulative_pseudo_regret": sum(regrets[:index + 1])}
            for index, value in enumerate(regrets)
        ],
        "summary": {"final_cumulative_pseudo_regret": -999},
    }


def rows(raw):
    return [{**row, "analysis_status": "complete_planned_grid"} for row in seed_metrics(raw)]


def save_raw(tmp_path, results):
    paths = []
    for raw in results:
        path = tmp_path / f"{raw['job']['job_id']}.json"
        path.write_text(json.dumps(raw))
        paths.append(path)
    return paths


def test_metrics_use_exact_trajectory_and_correct_denominators():
    metrics = seed_metrics(result(), endpoints=(2,), late_window=2)
    assert [row["endpoint_episode"] for row in metrics] == [2, 3]
    final = metrics[-1]
    assert final["cumulative_pseudo_regret"] == 6
    assert final["mean_pseudo_regret_per_episode"] == 2
    assert final["mean_pseudo_regret_per_interaction"] == 0.1
    assert final["late_mean_pseudo_regret_per_episode"] == 2.5
    assert final["late_mean_pseudo_regret_per_interaction"] == 0.125
    assert seed_metrics(result())[0]["late_window_episodes"] == 3


def test_malformed_completed_trajectory_is_rejected():
    raw = result()
    raw["episodes"][-1]["cumulative_pseudo_regret"] = 100
    with pytest.raises(ValueError, match="inconsistent cumulative"):
        seed_metrics(raw)
    raw = result()
    raw["episodes"].pop()
    with pytest.raises(ValueError, match="incomplete episode"):
        seed_metrics(raw)


def test_expected_control_outcomes_include_matched_endpoint_and_late_window_means():
    raw = result()
    for index, episode in enumerate(raw["episodes"]):
        episode.update({
            "policy_value": 8 + index,
            "optimal_value": 10 + index,
            "expected_failure_probability": (index + 1) / 10,
            "expected_squared_power": 2 * index,
            "expected_live_steps": 20 - index,
        })
    final = seed_metrics(raw, late_window=2)[0]
    assert final["mean_policy_value"] == 9
    assert final["late_mean_policy_value"] == 9.5
    assert math.isclose(final["mean_expected_failure_probability"], 0.2)
    assert math.isclose(final["late_mean_expected_failure_probability"], 0.25)
    assert final["mean_expected_squared_power"] == 2
    assert final["late_mean_expected_live_steps"] == 18.5
    del raw["episodes"][1]["expected_failure_probability"]
    with pytest.raises(ValueError, match="every episode"):
        seed_metrics(raw)


def test_selection_uses_calibration_only_and_ties_choose_larger_scale():
    raws = [result(seed=seed, scale=scale, regrets=(1, 1, 1))
            for seed in (101, 102) for scale in (0.1, 1.0)]
    # The evaluation winner is deliberately opposite the calibration tie rule.
    raws += [result(seed=201, split="evaluation", scale=0.1, regrets=(0, 0, 0)),
             result(seed=201, split="evaluation", scale=1.0, regrets=(10, 10, 10))]
    all_rows = [row for raw in raws for row in rows(raw)]
    selection = select_calibration(all_rows, [raw["job"] for raw in raws])
    assert selection[0]["selected_statistical_bonus_scale"] == 1
    evaluation = selected_evaluation_rows(all_rows, selection)
    assert len(evaluation) == 1
    assert evaluation[0]["cumulative_pseudo_regret"] == 30


def test_incomplete_calibration_cannot_be_selected():
    raws = [result(seed=seed, scale=scale) for seed in (101, 102) for scale in (0.1, 1)]
    with pytest.raises(ValueError, match="incomplete calibration grid"):
        select_calibration([row for raw in raws[:-1] for row in rows(raw)],
                           [raw["job"] for raw in raws])


def test_manifest_detects_missing_grid_cell_and_seed_leakage(tmp_path):
    raws = [result(seed=seed, scale=scale) for seed in (101, 102) for scale in (0.1, 1)]
    manifest = tmp_path / "manifest.json"
    manifest.write_text(json.dumps({"schema_version": 1, "jobs": [r["job"] for r in raws[:-1]]}))
    with pytest.raises(ValueError, match="incomplete calibration seed-by-scale"):
        load_manifest(manifest)
    raws = [result(), result(split="evaluation")]
    manifest.write_text(json.dumps({"jobs": [raw["job"] for raw in raws]}))
    with pytest.raises(ValueError, match="disjoint"):
        load_manifest(manifest)


def test_paired_intervals_bootstrap_seed_differences_not_independent_arms():
    all_rows = []
    for seed, level in ((201, 1), (202, 5), (203, 9)):
        all_rows += rows(result(arm="left", seed=seed, split="evaluation",
                               regrets=(level, level, level)))
        all_rows += rows(result(arm="right", seed=seed, split="evaluation",
                               regrets=(level + 1, level + 1, level + 1)))
    individual, summary = paired_comparisons(all_rows, bootstrap_samples=500)
    cumulative = next(row for row in summary if row["metric"] == "cumulative_pseudo_regret")
    assert cumulative["n_seeds"] == 3
    assert cumulative["mean"] == -3
    assert cumulative["standard_error"] == 0
    assert cumulative["ci95_low"] == cumulative["ci95_high"] == -3
    assert len(individual) == 3 * 5


def test_calibrated_pairs_allow_different_scales_and_tolerance_contrasts():
    all_rows = []
    for seed in (201, 202):
        all_rows += rows(result(seed=seed, split="evaluation", scale=1, tolerance="original"))
        all_rows += rows(result(seed=seed, split="evaluation", scale=0.1, tolerance="center"))
    assert paired_comparisons(all_rows)[1] == []
    _, summary = paired_comparisons(all_rows, calibrated=True, bootstrap_samples=100)
    assert len(summary) == 5
    assert {summary[0]["left_scale"], summary[0]["right_scale"]} == {0.1, 1}


def test_pairing_refuses_unmatched_seeds_unless_explicitly_exploratory():
    all_rows = rows(result(arm="a", split="evaluation", seed=201))
    all_rows += rows(result(arm="b", split="evaluation", seed=201))
    all_rows += rows(result(arm="b", split="evaluation", seed=202))
    with pytest.raises(ValueError, match="identical seed sets"):
        paired_comparisons(all_rows)
    _, summary = paired_comparisons(all_rows, exploratory=True, bootstrap_samples=100)
    assert summary[0]["n_seeds"] == 1
    assert summary[0]["missing_left_seeds"] == "[202]"
    assert summary[0]["standard_error"] is None
    assert summary[0]["ci95_low"] is None


def test_group_uncertainty_uses_seeds_and_is_deterministic():
    all_rows = rows(result(seed=101, regrets=(1, 1, 1)))
    all_rows += rows(result(seed=102, regrets=(3, 3, 3)))
    summaries = group_metrics(all_rows, bootstrap_samples=500, bootstrap_seed=17)
    assert summaries == group_metrics(all_rows, bootstrap_samples=500, bootstrap_seed=17)
    cumulative = next(row for row in summaries if row["metric"] == "cumulative_pseudo_regret")
    assert cumulative["n_seeds"] == 2
    assert cumulative["mean"] == 6
    assert math.isclose(cumulative["standard_error"], 3)


def test_exploratory_incomplete_grid_blocks_selection_and_labels_outputs(tmp_path):
    raws = [result(seed=seed, scale=scale) for seed in (101, 102) for scale in (0.1, 1)]
    paths = save_raw(tmp_path, raws[:-1])
    manifest = [raw["job"] for raw in raws]
    with pytest.raises(ValueError, match="incomplete planned grid"):
        analyze_results(paths, tmp_path / "out", expected_jobs=manifest)
    outputs = analyze_results(paths, tmp_path / "out", expected_jobs=manifest,
                              exploratory=True, bootstrap_samples=100)
    metadata = json.loads(outputs["analysis_metadata"].read_text())
    assert metadata["selection_status"] == "blocked_incomplete_calibration"
    assert metadata["evaluation_used_for_selection"] is False
    with outputs["seed_metrics"].open() as stream:
        assert {row["analysis_status"] for row in csv.DictReader(stream)} == {"exploratory"}
    with outputs["selected_scales"].open() as stream:
        assert list(csv.DictReader(stream)) == []


def test_full_analysis_outputs_calibrated_evaluation(tmp_path):
    raws = [result(seed=seed, scale=scale, regrets=(scale, scale, scale))
            for seed in (101, 102) for scale in (0.1, 1)]
    raws += [result(seed=seed, split="evaluation", scale=scale)
             for seed in (201, 202) for scale in (0.1, 1)]
    outputs = analyze_results(save_raw(tmp_path, raws), tmp_path / "out",
                              expected_jobs=[raw["job"] for raw in raws], bootstrap_samples=100)
    with outputs["selected_evaluation_seed_metrics"].open() as stream:
        selected = list(csv.DictReader(stream))
    assert {float(row["statistical_bonus_scale"]) for row in selected} == {0.1}
    assert {int(row["seed"]) for row in selected} == {201, 202}
    assert json.loads(outputs["analysis_metadata"].read_text())["completed_jobs"] == 8
