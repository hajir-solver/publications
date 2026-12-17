"""Pinned paper-facing evaluations at the selected diagnostic scale."""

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
    MANDATORY_ARMS,
    ExperimentArm,
    ExperimentConfig,
    OutputMode,
    run_experiment,
    write_json_atomic,
)
from context_replay.laws import Tier

SELECTED_SCALE = 0.1
EXACT_ARMS = MANDATORY_ARMS
TIER_L_ARMS = MANDATORY_ARMS[:3]


@dataclass(frozen=True, slots=True)
class CalibratedJob:
    """One immutable evaluation/scale/seed configuration."""

    evaluation: str
    tier: Tier
    resolution: int
    seed: int
    arms: tuple[ExperimentArm, ...]
    output_directory: Path

    @property
    def job_id(self) -> str:
        return f"{self.evaluation}_m{self.resolution}_seed{self.seed}"

    @property
    def output_path(self) -> Path:
        return self.output_directory / f"{self.job_id}.json"

    def experiment_config(self) -> ExperimentConfig:
        return ExperimentConfig(
            name=self.job_id,
            tier=self.tier,
            episodes=10_000,
            seed=self.seed,
            confidence_p=0.05,
            c_max=20,
            resolution=self.resolution,
            arms=self.arms,
            output_mode=OutputMode.COMPACT,
            statistical_bonus_scale=SELECTED_SCALE,
        )

    def raw_config(self) -> dict[str, Any]:
        return {
            "evaluation": self.evaluation,
            "experiment": {
                "name": self.job_id,
                "tier": self.tier.value,
                "episodes": 10_000,
                "horizon": HORIZON,
                "seed": self.seed,
                "confidence_p": 0.05,
                "workers": 1,
                "output_mode": OutputMode.COMPACT.value,
                "statistical_bonus_scale": SELECTED_SCALE,
            },
            "environment": {
                "width_points": N_WIDTHS,
                "radial_bins": N_RADIAL,
                "mission_stake_C": 20,
                "context_resolution_m": self.resolution,
            },
            "arms": [arm.value for arm in self.arms],
        }


def load_calibrated_jobs(path: Path) -> tuple[int, tuple[CalibratedJob, ...]]:
    """Load and strictly validate the two approved evaluation grids."""
    with path.open(encoding="utf-8") as stream:
        raw = yaml.safe_load(stream)
    if (
        raw.get("statistical_bonus_scale") != SELECTED_SCALE
        or raw.get("workers") != 4
        or raw.get("episodes") != 10_000
        or raw.get("output_mode") != OutputMode.COMPACT.value
    ):
        raise ValueError("calibrated evaluation common configuration is not pinned")
    jobs: list[CalibratedJob] = []
    for evaluation in raw["evaluations"]:
        name = str(evaluation["name"])
        tier = Tier(evaluation["tier"])
        resolutions = tuple(int(value) for value in evaluation["context_resolution_m"])
        seeds = tuple(int(value) for value in evaluation["seeds"])
        arms = tuple(ExperimentArm(value) for value in evaluation["arms"])
        output_directory = Path(evaluation["output_directory"])
        if name == "calibrated_exact_v1":
            valid = (
                tier is Tier.EXACT
                and resolutions == (4,)
                and seeds == tuple(range(201, 221))
                and arms == EXACT_ARMS
                and output_directory == Path("results/raw/calibrated_exact_v1")
            )
        elif name == "calibrated_tier_l_gate_v1":
            valid = (
                tier is Tier.SMOOTH
                and resolutions == (2, 8, 14)
                and seeds == tuple(range(201, 206))
                and arms == TIER_L_ARMS
                and output_directory
                == Path("results/raw/calibrated_tier_l_gate_v1")
            )
        else:
            valid = False
        if not valid:
            raise ValueError(f"evaluation {name} does not match its approved grid")
        jobs.extend(
            CalibratedJob(name, tier, resolution, seed, arms, output_directory)
            for resolution in resolutions
            for seed in seeds
        )
    if len(jobs) != 35:
        raise ValueError("calibrated evaluations must contain exactly 35 jobs")
    return 4, tuple(jobs)


def run_calibrated_jobs(jobs: tuple[CalibratedJob, ...], workers: int) -> None:
    """Run missing jobs and refuse to overwrite any existing invalid output."""
    if not 1 <= workers <= 4:
        raise ValueError("workers must be in [1, 4]")
    pending: list[CalibratedJob] = []
    for job in jobs:
        if not job.output_path.exists():
            pending.append(job)
        elif not _is_complete(job):
            raise ValueError(f"refusing to overwrite existing output: {job.output_path}")
    with ProcessPoolExecutor(max_workers=workers) as executor:
        futures = {executor.submit(_run_job, job): job for job in pending}
        for future in as_completed(futures):
            job = futures[future]
            future.result()
            print(f"COMPLETE {job.job_id}", flush=True)


def aggregate_calibrated_jobs(
    jobs: tuple[CalibratedJob, ...],
    processed_directory: Path,
) -> dict[str, Path]:
    """Create the three processed tables needed for the paper."""
    records = _records(jobs)
    exact = records[records["evaluation"] == "calibrated_exact_v1"]
    tier_l = records[records["evaluation"] == "calibrated_tier_l_gate_v1"]
    exact_final_1000 = _metric_table(exact, "mean_final_1000_pseudo_regret")
    exact_final_cumulative = _metric_table(exact, "final_cumulative_pseudo_regret")
    tier_l_final_1000 = _metric_table(
        tier_l,
        "mean_final_1000_pseudo_regret",
        include_resolution=True,
    )

    processed_directory.mkdir(parents=True, exist_ok=True)
    outputs = {
        "exact_final_1000": processed_directory
        / "calibrated_exact_v1_final_1000.csv",
        "exact_final_cumulative": processed_directory
        / "calibrated_exact_v1_final_cumulative.csv",
        "tier_l": processed_directory
        / "calibrated_tier_l_gate_v1_final_1000.csv",
    }
    _write_csv_atomic(exact_final_1000, outputs["exact_final_1000"])
    _write_csv_atomic(exact_final_cumulative, outputs["exact_final_cumulative"])
    _write_csv_atomic(tier_l_final_1000, outputs["tier_l"])
    return outputs

def _records(jobs: tuple[CalibratedJob, ...]) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    for job in jobs:
        if not _is_complete(job):
            raise ValueError(f"incomplete evaluation job: {job.job_id}")
        with job.output_path.open(encoding="utf-8") as stream:
            result = json.load(stream)
        for arm in result["arms"]:
            rows.append(
                {
                    "evaluation": job.evaluation,
                    "arm": arm["arm"],
                    "resolution": job.resolution,
                    "seed": job.seed,
                    "mean_final_1000_pseudo_regret": arm["summary"][
                        "mean_final_1000_pseudo_regret"
                    ],
                    "final_cumulative_pseudo_regret": arm["summary"][
                        "final_cumulative_pseudo_regret"
                    ],
                }
            )
    return pd.DataFrame(rows)


def _metric_table(
    records: pd.DataFrame,
    metric: str,
    *,
    include_resolution: bool = False,
) -> pd.DataFrame:
    keys = ["arm"]
    if include_resolution:
        keys.insert(0, "resolution")
    rows: list[dict[str, object]] = []
    grouper: str | list[str] = keys[0] if len(keys) == 1 else keys
    for group_key, group in records.groupby(grouper, sort=False):
        values = group[metric].to_numpy(dtype=float)
        key_values = (group_key,) if len(keys) == 1 else group_key
        row = dict(zip(keys, key_values, strict=True))
        row.update(
            {
                "mean": float(np.mean(values)),
                "standard_error": float(
                    np.std(values, ddof=1) / np.sqrt(len(values))
                ),
                "median": float(np.median(values)),
                "q25": float(np.quantile(values, 0.25)),
                "q75": float(np.quantile(values, 0.75)),
                "seeds": len(values),
            }
        )
        rows.append(row)
    return pd.DataFrame(rows)


def _run_job(job: CalibratedJob) -> None:
    result = run_experiment(job.experiment_config(), job.raw_config())
    result["calibrated_job_id"] = job.job_id
    write_json_atomic(result, job.output_path)


def _is_complete(job: CalibratedJob) -> bool:
    if not job.output_path.exists():
        return False
    try:
        with job.output_path.open(encoding="utf-8") as stream:
            result = json.load(stream)
        return bool(
            result["status"] == "completed"
            and result["output_mode"] == OutputMode.COMPACT.value
            and result["calibrated_job_id"] == job.job_id
            and result["resolved"]["statistical_bonus_scale"] == SELECTED_SCALE
            and result["resolved"]["seed"] == job.seed
            and result["resolved"]["resolution"] == job.resolution
            and result["resolved"]["arms"] == [arm.value for arm in job.arms]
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

