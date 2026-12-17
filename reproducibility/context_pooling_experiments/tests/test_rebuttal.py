from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from context_replay.experiment import run_experiment
from context_replay.rebuttal import (
    RebuttalJob,
    load_suite,
    rebuttal_layout,
    run_internal_job,
)


def job(**kwargs):
    return RebuttalJob(
        "exact",
        "pilot",
        "nonlinear_context_replay",
        "E",
        4,
        901,
        5,
        0.1,
        diagnostics_every=0,
        **kwargs,
    )


def test_no_replay_layout_does_not_share_across_actions_or_states():
    layout = rebuttal_layout(replace(job(), arm="state_action_no_replay"))
    assert layout.pools_per_stage == 37803
    assert np.unique(layout.labels).size == 37803
    assert layout.epsilon == 0


def test_tolerance_changes_only_allowance_and_keeps_original_default():
    a = replace(job(), tier="L", resolution=8)
    original = rebuttal_layout(a)
    center = rebuttal_layout(replace(a, tolerance_mode="cell_center"))
    assert original.epsilon == 1.15 / 8
    assert center.epsilon == 0.575 / 8
    assert np.array_equal(original.labels, center.labels)
    assert original.pools_per_stage == center.pools_per_stage


def test_job_identity_includes_all_scientific_settings():
    original = job()
    assert original.job_id != replace(original, statistical_bonus_scale=1).job_id
    assert original.job_id != replace(original, episodes=6).job_id
    with pytest.raises(ValueError):
        replace(original, c_max=4)
    with pytest.raises(ValueError):
        replace(original, statistical_bonus_scale=float("nan"))
    with pytest.raises(ValueError):
        replace(original, tolerance_mode="cell_center")


def test_original_algorithm_regression():
    configuration = job()
    submitted = run_experiment(configuration.experiment_config(), {})["arms"][0]
    new = run_internal_job(configuration)
    for a, b in zip(submitted["episodes"], new["episodes"], strict=True):
        assert a["trajectory_digest"] == b["trajectory_digest"]
        assert a["pseudo_regret"] == b["pseudo_regret"]
    for key in ("final_visit_counts_digest", "final_category_counts_digest"):
        assert submitted["summary"][key] == new["summary"][key]


def test_diagnostics_do_not_change_learning():
    configuration = job()
    no = run_internal_job(configuration)
    yes = run_internal_job(replace(configuration, diagnostics_every=1))
    assert [r["trajectory_digest"] for r in no["episodes"]] == [
        r["trajectory_digest"] for r in yes["episodes"]
    ]
    assert [r["learner_rows"] for r in no["episodes"]] == [
        r["learner_rows"] for r in yes["episodes"]
    ]
    assert (
        no["summary"]["final_category_counts_digest"]
        == yes["summary"]["final_category_counts_digest"]
    )


def test_suite_disjoint_seeds(tmp_path):
    text = """schema_version: 1
common: {episodes: 5}
groups:
  - study: exact
    tier: E
    arms: [nonlinear_context_replay]
    scales: [0.1]
    seeds: {calibration: [1], evaluation: [1]}
"""
    path = tmp_path / "bad.yaml"
    path.write_text(text)
    with pytest.raises(ValueError, match="disjoint"):
        load_suite(path)


def test_suite_manifests_are_unique_and_benchmark_preserving():
    root = Path(__file__).resolve().parents[1]
    for path in (root / "configs").glob("rebuttal_*.yaml"):
        _, jobs = load_suite(path)
        assert jobs and len({j.job_id for j in jobs}) == len(jobs)
        assert all(j.c_max == 20 and j.horizon == 20 for j in jobs)
