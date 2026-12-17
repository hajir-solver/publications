"""Separate, resumable rebuttal experiments; submitted code/configurations stay intact.

Each atomic file contains one arm, coefficient, and seed. Ground-truth
diagnostics have separate caches and never supply information to a learner.
"""

from __future__ import annotations

import hashlib
import json
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict, dataclass, replace
from functools import lru_cache
from pathlib import Path

import numpy as np
import yaml

from context_replay.config import HORIZON
from context_replay.dense import build_dense_known_model, build_dense_true_model
from context_replay.encodings import Action, encode_state, state_count
from context_replay.evaluation import LazyEpisodePolicy, TruePolicyEvaluator
from context_replay.experiment import (
    ExperimentArm,
    ExperimentConfig,
    OutputMode,
    _array_digest,
    _rollout_episode,
    _software_versions,
    late_early_stage_all_actions_clipped_fraction,
    write_json_atomic,
)
from context_replay.fresh import make_fresh_planner_config
from context_replay.laws import Tier
from context_replay.lazy import LazyRecursivePlanner
from context_replay.oracle import solve_true_model
from context_replay.pools import EmpiricalPools, PoolingMode, build_pool_layout
from context_replay.schedules import disturbance_uniforms, initial_states

INTERNAL_ARMS = tuple(a.value for a in ExperimentArm) + ("state_action_no_replay",)
SUPPORTED_ARMS = INTERNAL_ARMS + ("ucbvi_ch",)
SOURCE_SCHEMA = "rebuttal-v1"


@dataclass(frozen=True)
class RebuttalJob:
    study: str
    split: str
    arm: str
    tier: str
    resolution: int
    seed: int
    episodes: int
    statistical_bonus_scale: float
    tolerance_mode: str = "original"
    c_max: int = 20
    confidence_p: float = 0.05
    horizon: int = HORIZON
    diagnostics_every: int = 100

    def __post_init__(self):
        if self.arm not in SUPPORTED_ARMS or self.tier not in ("E", "L"):
            raise ValueError("unknown arm or tier")
        if self.split not in ("calibration", "evaluation", "pilot"):
            raise ValueError("split must be calibration, evaluation, or pilot")
        if self.horizon != 20 or self.c_max != 20:
            raise ValueError("rebuttal experiments preserve H=20 and C=20")
        if self.episodes < 1 or self.seed < 1 or self.resolution < 1:
            raise ValueError("episodes, seed, and resolution must be positive")
        if self.tier == "E" and self.resolution != 4:
            raise ValueError("Tier E uses its original resolution 4")
        if self.tolerance_mode not in ("original", "cell_center"):
            raise ValueError("unknown tolerance mode")
        if self.tolerance_mode == "cell_center" and (
            self.tier != "L" or self.arm not in ("nonlinear_context_replay", "context_no_replay")
        ):
            raise ValueError("cell-center tolerance applies only to approximate context pooling")
        if not np.isfinite(self.statistical_bonus_scale) or self.statistical_bonus_scale < 0:
            raise ValueError("bonus scale must be finite and nonnegative")
        if not 0 < self.confidence_p < 1 or self.diagnostics_every < 0:
            raise ValueError("invalid confidence probability or diagnostic interval")

    @property
    def job_id(self):
        payload = json.dumps(asdict(self), sort_keys=True, separators=(",", ":"))
        digest = hashlib.sha256(payload.encode()).hexdigest()[:12]
        return f"{self.study}_{self.split}_{self.arm}_seed{self.seed}_{digest}"

    def to_dict(self):
        return {**asdict(self), "job_id": self.job_id}

    def experiment_config(self):
        # New arms use the same simulator/rollout, whose config arm field is not read.
        original_arm = (
            ExperimentArm(self.arm)
            if self.arm in tuple(a.value for a in ExperimentArm)
            else ExperimentArm.NONLINEAR_CONTEXT_REPLAY
        )
        return ExperimentConfig(
            self.job_id,
            Tier(self.tier),
            self.episodes,
            self.seed,
            self.confidence_p,
            self.c_max,
            self.resolution,
            (original_arm,),
            OutputMode.COMPACT,
            self.statistical_bonus_scale,
        )


def source_fingerprint() -> str:
    """Hash executable source, including additions, rather than old revision metadata."""
    root = Path(__file__).resolve().parents[2]
    digest = hashlib.sha256()
    for path in sorted((root / "src").rglob("*.py")):
        digest.update(str(path.relative_to(root)).encode())
        digest.update(path.read_bytes())
    return digest.hexdigest()


def load_suite(path: Path):
    raw = yaml.safe_load(path.read_text())
    if not isinstance(raw, dict) or raw.get("schema_version") != 1:
        raise ValueError("expected suite schema_version: 1")
    common = raw["common"]
    jobs = []
    for group in raw["groups"]:
        for split, seeds in group["seeds"].items():
            for arm in group["arms"]:
                for resolution in group.get("resolutions", [4]):
                    for scale in group["scales"]:
                        for tolerance in group.get("tolerance_modes", ["original"]):
                            for seed in seeds:
                                jobs.append(
                                    RebuttalJob(
                                        study=group["study"],
                                        split=split,
                                        arm=arm,
                                        tier=group["tier"],
                                        resolution=int(resolution),
                                        seed=int(seed),
                                        episodes=int(common["episodes"]),
                                        statistical_bonus_scale=float(scale),
                                        tolerance_mode=tolerance,
                                        c_max=int(common.get("c_max", 20)),
                                        confidence_p=float(common.get("confidence_p", 0.05)),
                                        horizon=int(common.get("horizon", 20)),
                                        diagnostics_every=int(common.get("diagnostics_every", 100)),
                                    )
                                )
    if len({j.job_id for j in jobs}) != len(jobs):
        raise ValueError("duplicate jobs in suite")
    cal = {j.seed for j in jobs if j.split == "calibration"}
    evaluation = {j.seed for j in jobs if j.split == "evaluation"}
    if cal & evaluation:
        raise ValueError("calibration and evaluation seeds must be disjoint")
    return raw, tuple(jobs)


def rebuttal_layout(job):
    if job.arm == "state_action_no_replay":
        base = build_pool_layout(
            PoolingMode.STATEWISE_REPLAY, job.c_max, Tier(job.tier), job.resolution
        )
        labels = np.arange(state_count(job.c_max) * len(Action), dtype=np.int32).reshape(
            -1, len(Action)
        )
        labels.setflags(write=False)
        # A PoolLayout is a data container. This new descriptive mode is separate
        # from the submitted four-valued PoolingMode enum and all original APIs.
        return replace(
            base,
            mode="state_action_no_replay",
            labels=labels,
            pools_per_stage=state_count(job.c_max) * len(Action),
        )
    base = build_pool_layout(
        ExperimentArm(job.arm).pooling_mode, job.c_max, Tier(job.tier), job.resolution
    )
    return (
        replace(base, epsilon=0.575 / job.resolution)
        if job.tolerance_mode == "cell_center"
        else base
    )


@lru_cache(maxsize=2)
def benchmark_models(tier):
    known = build_dense_known_model(20)
    true = build_dense_true_model(20, Tier(tier), known)
    oracle = solve_true_model(20, Tier(tier), known, true.laws)
    return known, true, oracle


def _finite_json(value):
    if hasattr(value, "__dataclass_fields__"):
        return _finite_json(asdict(value))
    if isinstance(value, dict):
        return {str(k): _finite_json(v) for k, v in value.items()}
    if isinstance(value, (tuple, list)):
        return [_finite_json(v) for v in value]
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    return value


def run_internal_job(job):
    from context_replay.rebuttal_diagnostics import (
        ControlPolicyEvaluator,
        TrajectoryDiagnostics,
    )

    started = time.perf_counter()
    config = job.experiment_config()
    model, true, oracle = benchmark_models(job.tier)
    layout = rebuttal_layout(job)
    pools = EmpiricalPools(layout)
    planner_config = make_fresh_planner_config(
        layout, job.episodes, job.confidence_p, job.statistical_bonus_scale
    )
    schedule = initial_states(job.episodes, job.c_max)
    uniforms = disturbance_uniforms(job.seed, job.episodes)
    # Evaluation-only sums; these never enter empirical learner statistics.
    true_law_sums = (
        np.zeros_like(pools.category_counts, dtype=float) if job.diagnostics_every else None
    )
    episodes, diagnostics = [], []
    cumulative = 0.0
    for index, initial in enumerate(schedule):
        snapshot = pools.snapshot()
        learner = LazyRecursivePlanner(planner_config, snapshot, model)
        evaluation_policy = LazyEpisodePolicy(learner)
        evaluator = TruePolicyEvaluator(evaluation_policy, Tier(job.tier), model, true.laws)
        evaluation = evaluator.evaluate_episode(oracle, initial)
        controls = ControlPolicyEvaluator(evaluation_policy, true).evaluate(initial)
        if learner.work.refreshed_rows:
            raise RuntimeError("evaluation contaminated learner cache")
        clock = time.perf_counter()
        rollout = _rollout_episode(config, learner, snapshot, initial, uniforms[index], true.laws)
        rollout_seconds = time.perf_counter() - clock
        cumulative += evaluation.pseudo_regret
        row = {
            "episode": index + 1,
            "initial_state_id": evaluation.initial_state_id,
            "policy_value": evaluation.policy_value,
            "optimal_value": evaluation.optimal_value,
            "pseudo_regret": evaluation.pseudo_regret,
            "cumulative_pseudo_regret": cumulative,
            "early_stage_all_actions_clipped": rollout["early_stage_all_actions_clipped"],
            "early_stage_physical_decisions": rollout["early_stage_physical_decisions"],
            "failure_entered": rollout["failure_entered"],
            "realized_return": rollout["realized_return"],
            "total_power": rollout["total_power"],
            "action_counts": rollout["action_counts"],
            "zero_count_action_fraction": rollout["zero_count_action_fraction"],
            "trajectory_digest": rollout["trajectory_digest"],
            "learner_rows": learner.work.refreshed_rows,
            "rollout_seconds": rollout_seconds,
            "expected_failure_probability": controls.failure_probability,
            "expected_squared_power": controls.expected_squared_power,
            "expected_live_steps": controls.expected_live_steps,
        }
        if job.diagnostics_every and (
            index == 0 or (index + 1) % job.diagnostics_every == 0 or index + 1 == job.episodes
        ):
            diagnostic = TrajectoryDiagnostics(learner, true, oracle_values=oracle.values)
            rows = []
            for observation in rollout["observations"]:
                info = diagnostic.row(
                    observation.stage, observation.state, chosen_action=observation.action
                )
                pool = layout.pool_id(observation.state, observation.action)
                n = int(snapshot.visit_counts[observation.stage, pool])
                if n:
                    average = true_law_sums[observation.stage, pool] / n
                    estimated = snapshot.empirical_laws[observation.stage, pool]
                    target = true.laws[encode_state(observation.state, job.c_max)]
                    info["selected_pool_errors"] = {
                        "count": n,
                        "sampling_l1": float(np.abs(estimated - average).sum()),
                        "pooling_l1": float(np.abs(average - target).sum()),
                        "total_l1": float(np.abs(estimated - target).sum()),
                    }
                rows.append(info)
            diagnostics.append(
                {"episode": index + 1, "rows": rows, "control_outcomes": _finite_json(controls)}
            )
        pools.update_after_episode(rollout["observations"])
        if true_law_sums is not None:
            for observation in rollout["observations"]:
                pool = layout.pool_id(observation.state, observation.action)
                true_law_sums[observation.stage, pool] += true.laws[
                    encode_state(observation.state, job.c_max)
                ]
        episodes.append(row)
    visits = int(pools.visit_counts.sum())
    if visits != job.episodes * HORIZON:
        raise RuntimeError("physical sample accounting mismatch")
    clipping_fraction = late_early_stage_all_actions_clipped_fraction(episodes)
    return {
        "episodes": episodes,
        "diagnostics": _finite_json(diagnostics),
        "summary": {
            "final_cumulative_pseudo_regret": cumulative,
            "mean_final_1000_pseudo_regret": float(
                np.mean([e["pseudo_regret"] for e in episodes[-1000:]])
            ),
            "late_early_stage_all_actions_clipped_fraction": clipping_fraction,
            "physical_visits": visits,
            "pools_per_stage": layout.pools_per_stage,
            "total_stage_pools": layout.total_stage_pools,
            "epsilon": layout.epsilon,
            "lambda": planner_config.confidence,
            "runtime_seconds": time.perf_counter() - started,
            "final_visit_counts_digest": _array_digest(pools.visit_counts),
            "final_category_counts_digest": _array_digest(pools.category_counts),
        },
    }


def run_job(job):
    fingerprint = source_fingerprint()
    if job.arm == "ucbvi_ch":
        from context_replay.rebuttal_ucbvi import run_ucbvi_job

        result = run_ucbvi_job(job.experiment_config(), {"rebuttal_job": job.to_dict()})
        arm = result["arms"][0]
        body = {
            "episodes": arm["episodes"],
            "summary": arm["summary"],
            "baseline_metadata": {
                "confidence": arm["confidence"],
                **{k: v for k, v in result.items() if k not in ("arms", "config")},
            },
        }
    else:
        body = run_internal_job(job)
    return {
        "schema_version": SOURCE_SCHEMA,
        "status": "completed",
        "output_mode": "compact",
        "job": job.to_dict(),
        "metadata": {"source_sha256": fingerprint, "software": _software_versions()},
        **body,
    }


def validate_complete(path, job, fingerprint):
    try:
        data = json.loads(path.read_text())
        values = np.asarray([e["pseudo_regret"] for e in data["episodes"]])
        return (
            data["status"] == "completed"
            and data["schema_version"] == SOURCE_SCHEMA
            and data["job"] == job.to_dict()
            and data["metadata"]["source_sha256"] == fingerprint
            and len(values) == job.episodes
            and np.all(np.isfinite(values))
            and [e["episode"] for e in data["episodes"]] == list(range(1, job.episodes + 1))
        )
    except (OSError, ValueError, KeyError, TypeError):
        return False


def _execute(job, output):
    result = run_job(job)
    write_json_atomic(result, Path(output) / f"{job.job_id}.json")
    return job.job_id, result["summary"]


def run_jobs(jobs, output, workers=1):
    if not 1 <= workers <= 4:
        raise ValueError("workers must be between 1 and 4")
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    fingerprint = source_fingerprint()
    pending = []
    for job in jobs:
        path = output / f"{job.job_id}.json"
        if path.exists():
            if not validate_complete(path, job, fingerprint):
                raise ValueError(
                    "existing result is incomplete or from different source; "
                    f"use a new output directory: {path}"
                )
        else:
            pending.append(job)
    print(
        f"Jobs: {len(jobs)}; complete: {len(jobs) - len(pending)}; pending: {len(pending)}",
        flush=True,
    )
    if workers == 1:
        for job in pending:
            name, summary = _execute(job, str(output))
            print(
                f"COMPLETE {name} regret={summary['final_cumulative_pseudo_regret']:.6g}",
                flush=True,
            )
    else:
        with ProcessPoolExecutor(max_workers=workers) as executor:
            futures = {executor.submit(_execute, j, str(output)): j for j in pending}
            for future in as_completed(futures):
                name, summary = future.result()
                print(
                    f"COMPLETE {name} regret={summary['final_cumulative_pseudo_regret']:.6g}",
                    flush=True,
                )
