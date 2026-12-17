from __future__ import annotations

from pathlib import Path

from context_replay.calibrated_evaluations import (
    EXACT_ARMS,
    SELECTED_SCALE,
    TIER_L_ARMS,
    load_calibrated_jobs,
)
from context_replay.laws import Tier


def test_calibrated_evaluations_are_exactly_the_approved_grids() -> None:
    root = Path(__file__).resolve().parents[1]
    workers, jobs = load_calibrated_jobs(
        root / "configs" / "paper_evaluations.yaml"
    )
    assert workers == 4
    assert len(jobs) == 35
    exact = [job for job in jobs if job.tier is Tier.EXACT]
    smooth = [job for job in jobs if job.tier is Tier.SMOOTH]
    assert len(exact) == 20
    assert {job.seed for job in exact} == set(range(201, 221))
    assert all(job.resolution == 4 and job.arms == EXACT_ARMS for job in exact)
    assert len(smooth) == 15
    assert {job.seed for job in smooth} == set(range(201, 206))
    assert {job.resolution for job in smooth} == {2, 8, 14}
    assert all(job.arms == TIER_L_ARMS for job in smooth)
    assert all(
        job.experiment_config().statistical_bonus_scale == SELECTED_SCALE
        for job in jobs
    )
