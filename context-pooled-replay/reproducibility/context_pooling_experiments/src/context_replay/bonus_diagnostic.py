"""Narrow statistical-bonus conservatism diagnostic."""

from __future__ import annotations

import json
import os
import tempfile
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yaml

from context_replay.config import HORIZON, N_RADIAL, N_WIDTHS
from context_replay.experiment import (
    ExperimentArm,
    ExperimentConfig,
    OutputMode,
    run_experiment,
    write_json_atomic,
)
from context_replay.laws import Tier

DIAGNOSTIC_ARMS = (
    ExperimentArm.NONLINEAR_CONTEXT_REPLAY,
    ExperimentArm.STATEWISE_REPLAY,
)
DIAGNOSTIC_SCALES = (1.0, 0.25, 0.1)
DIAGNOSTIC_SEEDS = (101, 102, 103, 104, 105)


@dataclass(frozen=True, slots=True)
class BonusDiagnostic:
    """Validated diagnostic configuration."""

    name: str
    output_directory: Path
    table_path: Path
    workers: int


@dataclass(frozen=True, slots=True)
class BonusDiagnosticJob:
    """One scale/seed job containing the two requested arms."""

    diagnostic: BonusDiagnostic
    scale: float
    seed: int

    @property
    def job_id(self) -> str:
        scale_label = str(self.scale).replace(".", "p")
        return f"{self.diagnostic.name}_scale{scale_label}_seed{self.seed}"

    @property
    def output_path(self) -> Path:
        return self.diagnostic.output_directory / f"{self.job_id}.json"

    def experiment_config(self) -> ExperimentConfig:
        return ExperimentConfig(
            name=self.job_id,
            tier=Tier.EXACT,
            episodes=10_000,
            seed=self.seed,
            confidence_p=0.05,
            c_max=20,
            resolution=4,
            arms=DIAGNOSTIC_ARMS,
            output_mode=OutputMode.COMPACT,
            statistical_bonus_scale=self.scale,
        )

    def raw_config(self) -> dict[str, Any]:
        return {
            "diagnostic": self.diagnostic.name,
            "experiment": {
                "name": self.job_id,
                "tier": Tier.EXACT.value,
                "episodes": 10_000,
                "horizon": HORIZON,
                "seed": self.seed,
                "confidence_p": 0.05,
                "workers": 1,
                "output_mode": OutputMode.COMPACT.value,
                "statistical_bonus_scale": self.scale,
            },
            "environment": {
                "width_points": N_WIDTHS,
                "radial_bins": N_RADIAL,
                "mission_stake_C": 20,
                "context_resolution_m": 4,
            },
            "arms": [arm.value for arm in DIAGNOSTIC_ARMS],
        }


def load_bonus_diagnostic(path: Path) -> tuple[BonusDiagnostic, tuple[BonusDiagnosticJob, ...]]:
    """Load and strictly validate the one approved diagnostic grid."""
    with path.open(encoding="utf-8") as stream:
        raw = yaml.safe_load(stream)
    try:
        config = raw["diagnostic"]
        diagnostic = BonusDiagnostic(
            str(config["name"]),
            Path(config["output_directory"]),
            Path(config["table"]),
            int(config["workers"]),
        )
        scales = tuple(float(value) for value in config["statistical_bonus_scales"])
        seeds = tuple(int(value) for value in config["seeds"])
        arms = tuple(ExperimentArm(value) for value in config["arms"])
    except (KeyError, TypeError, ValueError) as error:
        raise ValueError("invalid bonus diagnostic configuration") from error
    pinned = (
        diagnostic.name == "bonus_diagnostic_v1"
        and diagnostic.workers <= 4
        and config["tier"] == Tier.EXACT.value
        and config["mission_stake_C"] == 20
        and config["context_resolution_m"] == 4
        and config["episodes"] == 10_000
        and config["output_mode"] == OutputMode.COMPACT.value
        and scales == DIAGNOSTIC_SCALES
        and seeds == DIAGNOSTIC_SEEDS
        and arms == DIAGNOSTIC_ARMS
    )
    if not pinned:
        raise ValueError("configuration does not match the approved bonus diagnostic")
    jobs = tuple(
        BonusDiagnosticJob(diagnostic, scale, seed)
        for scale in scales
        for seed in seeds
    )
    return diagnostic, jobs


def run_bonus_diagnostic(
    jobs: tuple[BonusDiagnosticJob, ...],
    workers: int,
) -> None:
    """Run missing diagnostic jobs with at most four processes."""
    if not 1 <= workers <= 4:
        raise ValueError("workers must be in [1, 4]")
    pending = [job for job in jobs if not _is_complete(job)]
    with ProcessPoolExecutor(max_workers=workers) as executor:
        futures = {executor.submit(_run_job, job): job for job in pending}
        for future in as_completed(futures):
            job = futures[future]
            future.result()
            print(f"COMPLETE {job.job_id}", flush=True)


def aggregate_bonus_diagnostic(
    jobs: tuple[BonusDiagnosticJob, ...],
    destination: Path,
) -> pd.DataFrame:
    """Aggregate the requested final-window metrics across five seeds."""
    rows: list[dict[str, object]] = []
    for job in jobs:
        if not _is_complete(job):
            raise ValueError(f"incomplete diagnostic job: {job.job_id}")
        with job.output_path.open(encoding="utf-8") as stream:
            result = json.load(stream)
        for arm in result["arms"]:
            rows.append(
                {
                    "arm": arm["arm"],
                    "statistical_bonus_scale": job.scale,
                    "seed": job.seed,
                    "mean_final_1000_pseudo_regret": arm["summary"][
                        "mean_final_1000_pseudo_regret"
                    ],
                    "late_early_stage_all_actions_clipped_fraction": arm["summary"][
                        "late_early_stage_all_actions_clipped_fraction"
                    ],
                }
            )
    raw = pd.DataFrame(rows)
    table_rows: list[dict[str, object]] = []
    for (arm, scale), group in raw.groupby(
        ["arm", "statistical_bonus_scale"],
        sort=False,
    ):
        regrets = group["mean_final_1000_pseudo_regret"].to_numpy(dtype=float)
        table_rows.append(
            {
                "arm": arm,
                "statistical_bonus_scale": scale,
                "mean_final_1000_pseudo_regret": float(np.mean(regrets)),
                "standard_error": float(np.std(regrets, ddof=1) / np.sqrt(len(regrets))),
                "mean_late_early_stage_all_actions_clipped_fraction": float(
                    group[
                        "late_early_stage_all_actions_clipped_fraction"
                    ].mean()
                ),
            }
        )
    table = pd.DataFrame(table_rows)
    _write_csv_atomic(table, destination)
    return table


def _run_job(job: BonusDiagnosticJob) -> None:
    result = run_experiment(job.experiment_config(), job.raw_config())
    result["diagnostic_job_id"] = job.job_id
    write_json_atomic(result, job.output_path)


def _is_complete(job: BonusDiagnosticJob) -> bool:
    if not job.output_path.exists():
        return False
    try:
        with job.output_path.open(encoding="utf-8") as stream:
            result = json.load(stream)
        return bool(
            result["status"] == "completed"
            and result["output_mode"] == OutputMode.COMPACT.value
            and result["diagnostic_job_id"] == job.job_id
            and result["resolved"]["statistical_bonus_scale"] == job.scale
            and result["resolved"]["seed"] == job.seed
            and result["resolved"]["arms"]
            == [arm.value for arm in DIAGNOSTIC_ARMS]
        )
    except (OSError, ValueError, KeyError, TypeError, json.JSONDecodeError):
        return False


def _write_csv_atomic(frame: pd.DataFrame, destination: Path) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary_name = tempfile.mkstemp(
        prefix=f".{destination.name}.",
        suffix=".tmp",
        dir=destination.parent,
    )
    temporary = Path(temporary_name)
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8", newline="") as stream:
            frame.to_csv(stream, index=False)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, destination)
    except BaseException:
        temporary.unlink(missing_ok=True)
        raise
