from __future__ import annotations

from pathlib import Path

from context_replay.bonus_diagnostic import (
    DIAGNOSTIC_ARMS,
    DIAGNOSTIC_SCALES,
    DIAGNOSTIC_SEEDS,
    load_bonus_diagnostic,
)


def test_bonus_diagnostic_is_exactly_the_approved_grid() -> None:
    root = Path(__file__).resolve().parents[1]
    diagnostic, jobs = load_bonus_diagnostic(
        root / "configs" / "paper_bonus_calibration.yaml"
    )
    assert diagnostic.workers == 4
    assert len(jobs) == len(DIAGNOSTIC_SCALES) * len(DIAGNOSTIC_SEEDS) == 15
    assert {job.scale for job in jobs} == set(DIAGNOSTIC_SCALES)
    assert {job.seed for job in jobs} == set(DIAGNOSTIC_SEEDS)
    assert all(job.experiment_config().arms == DIAGNOSTIC_ARMS for job in jobs)
    assert all(job.experiment_config().episodes == 10_000 for job in jobs)
