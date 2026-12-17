"""Reproducible single-seed experiment orchestration."""

from __future__ import annotations

import hashlib
import importlib.metadata
import json
import os
import platform
import resource
import subprocess
import sys
import tempfile
import time
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from enum import StrEnum
from pathlib import Path
from typing import Any

import matplotlib
import numpy as np
import pandas
import yaml

from context_replay.config import (
    ACTION_VALUES,
    EXACT_CONTEXT_RESOLUTION,
    HORIZON,
    N_RADIAL,
    N_WIDTHS,
    STAKE_RESOLUTIONS,
)
from context_replay.dense import build_dense_known_model, build_dense_true_model
from context_replay.dynamics import is_suppressed, reward, transition
from context_replay.encodings import (
    FAILURE,
    Action,
    Disturbance,
    FailureState,
    LiveState,
    State,
    encode_state,
)
from context_replay.evaluation import LazyEpisodePolicy, TruePolicyEvaluator
from context_replay.features import width_cm
from context_replay.fresh import make_fresh_planner_config
from context_replay.laws import Tier, sample_disturbance
from context_replay.lazy import LazyRecursivePlanner
from context_replay.oracle import solve_true_model
from context_replay.pools import (
    EmpiricalPools,
    EpisodeObservation,
    PoolingMode,
    build_pool_layout,
)
from context_replay.schedules import disturbance_uniforms, initial_states


class ExperimentArm(StrEnum):
    """The four predeclared learning arms."""

    NONLINEAR_CONTEXT_REPLAY = "nonlinear_context_replay"
    PHYSICAL_TABLE_REPLAY = "physical_table_replay"
    STATEWISE_REPLAY = "statewise_replay"
    CONTEXT_NO_REPLAY = "context_no_replay"

    @property
    def pooling_mode(self) -> PoolingMode:
        """Return the empirical pooling structure for this arm."""
        return {
            ExperimentArm.NONLINEAR_CONTEXT_REPLAY: PoolingMode.CONTEXT_REPLAY,
            ExperimentArm.PHYSICAL_TABLE_REPLAY: PoolingMode.PHYSICAL_REPLAY,
            ExperimentArm.STATEWISE_REPLAY: PoolingMode.STATEWISE_REPLAY,
            ExperimentArm.CONTEXT_NO_REPLAY: PoolingMode.CONTEXT_NO_REPLAY,
        }[self]


MANDATORY_ARMS = tuple(ExperimentArm)


class OutputMode(StrEnum):
    """Raw-result representation."""

    COMPACT = "compact"
    DETAILED = "detailed"


@dataclass(frozen=True, slots=True)
class ExperimentConfig:
    """Validated configuration for one seed and one benchmark instance."""

    name: str
    tier: Tier
    episodes: int
    seed: int
    confidence_p: float
    c_max: int
    resolution: int
    arms: tuple[ExperimentArm, ...]
    output_mode: OutputMode = OutputMode.COMPACT
    statistical_bonus_scale: float = 1.0


def load_experiment_config(path: Path) -> tuple[ExperimentConfig, dict[str, Any]]:
    """Load and validate one YAML experiment configuration."""
    with path.open(encoding="utf-8") as handle:
        raw = yaml.safe_load(handle)
    if not isinstance(raw, dict):
        raise ValueError("configuration root must be a mapping")
    experiment = raw.get("experiment")
    environment = raw.get("environment")
    arm_values = raw.get("arms")
    if not isinstance(experiment, dict) or not isinstance(environment, dict):
        raise ValueError("configuration requires experiment and environment mappings")
    if not isinstance(arm_values, list):
        raise ValueError("configuration arms must be a list")

    if experiment.get("horizon") != HORIZON:
        raise ValueError(f"horizon must equal the pinned value {HORIZON}")
    if experiment.get("workers") != 1:
        raise ValueError("Milestone 6 supports exactly one worker")
    if environment.get("width_points") != N_WIDTHS:
        raise ValueError(f"width_points must equal {N_WIDTHS}")
    if environment.get("radial_bins") != N_RADIAL:
        raise ValueError(f"radial_bins must equal {N_RADIAL}")

    try:
        tier = Tier(experiment["tier"])
        arms = tuple(ExperimentArm(value) for value in arm_values)
        config = ExperimentConfig(
            name=str(experiment["name"]),
            tier=tier,
            episodes=int(experiment["episodes"]),
            seed=int(experiment["seed"]),
            confidence_p=float(experiment["confidence_p"]),
            c_max=int(environment["mission_stake_C"]),
            resolution=int(environment["context_resolution_m"]),
            arms=arms,
            output_mode=OutputMode(experiment.get("output_mode", OutputMode.COMPACT)),
            statistical_bonus_scale=float(
                experiment.get("statistical_bonus_scale", 1.0)
            ),
        )
    except (KeyError, TypeError, ValueError) as error:
        raise ValueError("invalid experiment configuration") from error
    _validate_config(config)
    return config, raw


def run_experiment(config: ExperimentConfig, raw_config: dict[str, Any]) -> dict[str, Any]:
    """Run all four arms for one seed with shared schedules."""
    _validate_config(config)
    started = datetime.now(UTC)
    start_clock = time.perf_counter()
    states = initial_states(config.episodes, config.c_max)
    uniforms = disturbance_uniforms(config.seed, config.episodes)
    model = build_dense_known_model(config.c_max)
    true_model = build_dense_true_model(config.c_max, config.tier, model)
    oracle = solve_true_model(config.c_max, config.tier, model, true_model.laws)

    arm_results = [
        _run_arm(config, arm, states, uniforms, model, true_model.laws, oracle)
        for arm in config.arms
    ]
    total_runtime = time.perf_counter() - start_clock
    completed = datetime.now(UTC)
    validation = {
        "status": "passed",
        "checks": {
            "configured_arms_present": [result["arm"] for result in arm_results]
            == [arm.value for arm in config.arms],
            "physical_visit_totals": all(
                result["summary"]["physical_visits"] == config.episodes * HORIZON
                for result in arm_results
            ),
            "finite_pseudo_regret": all(
                np.isfinite(episode["pseudo_regret"])
                for result in arm_results
                for episode in result["episodes"]
            ),
        },
    }
    if not all(validation["checks"].values()):
        raise RuntimeError("run-level validation failed")

    return {
        "schema_version": 2,
        "status": "completed",
        "output_mode": config.output_mode.value,
        "trajectory_digest_algorithm": "sha256",
        "config": raw_config,
        "resolved": {
            **asdict(config),
            "tier": config.tier.value,
            "arms": [arm.value for arm in config.arms],
            "output_mode": config.output_mode.value,
            "horizon": HORIZON,
            "action_order": list(ACTION_VALUES),
        },
        "metadata": {
            "started_utc": started.isoformat(),
            "completed_utc": completed.isoformat(),
            "git": _git_metadata(),
            "software": _software_versions(),
            "runtime_seconds": total_runtime,
            "peak_rss_bytes": _peak_rss_bytes(),
            "validation": validation,
        },
        "arms": arm_results,
    }


def write_json_atomic(result: dict[str, Any], destination: Path) -> None:
    """Write a JSON result through a sibling temporary file and atomic rename."""
    destination.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary_name = tempfile.mkstemp(
        prefix=f".{destination.name}.",
        suffix=".tmp",
        dir=destination.parent,
    )
    temporary = Path(temporary_name)
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8") as handle:
            compact = result.get("output_mode") == OutputMode.COMPACT
            json.dump(
                result,
                handle,
                indent=None if compact else 2,
                separators=(",", ":") if compact else None,
                sort_keys=True,
                allow_nan=False,
            )
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, destination)
    except BaseException:
        temporary.unlink(missing_ok=True)
        raise


def _run_arm(
    config: ExperimentConfig,
    arm: ExperimentArm,
    initial_schedule: tuple[LiveState, ...],
    uniforms: np.ndarray,
    model: Any,
    true_laws: np.ndarray,
    oracle: Any,
) -> dict[str, Any]:
    layout = build_pool_layout(
        arm.pooling_mode,
        config.c_max,
        config.tier,
        config.resolution,
    )
    pools = EmpiricalPools(layout)
    planner_config = make_fresh_planner_config(
        layout,
        config.episodes,
        config.confidence_p,
        config.statistical_bonus_scale,
    )
    episodes: list[dict[str, Any]] = []
    cumulative_regret = 0.0
    arm_start = time.perf_counter()

    for episode_index, initial_state in enumerate(initial_schedule):
        episode_start = time.perf_counter()
        snapshot = pools.snapshot()
        learner = LazyRecursivePlanner(planner_config, snapshot, model)

        evaluation_start = time.perf_counter()
        evaluator = TruePolicyEvaluator(
            LazyEpisodePolicy(learner),
            config.tier,
            model,
            true_laws,
        )
        evaluation = evaluator.evaluate_episode(oracle, initial_state)
        evaluation_seconds = time.perf_counter() - evaluation_start
        learner_work_before_rollout = learner.work

        rollout_start = time.perf_counter()
        trajectory = _rollout_episode(
            config,
            learner,
            snapshot,
            initial_state,
            uniforms[episode_index],
            true_laws,
        )
        rollout_seconds = time.perf_counter() - rollout_start
        learner_work = learner.work
        if learner_work_before_rollout.refreshed_rows != 0:
            raise RuntimeError("evaluation mutated the learner cache")
        pools.update_after_episode(trajectory["observations"])
        cumulative_regret += evaluation.pseudo_regret
        learner_record = {
            "refreshed_rows": learner_work.refreshed_rows,
            "cache_hits": learner_work.cache_hits,
            "recursive_requests": learner_work.recursive_requests,
            "rows_by_stage": learner_work.rows_by_stage,
            "replay_branch_evaluations": _replay_branch_evaluations(learner, snapshot),
        }
        if config.output_mode is OutputMode.DETAILED:
            learner_record["row_keys"] = learner_work.row_keys
        episode_record = {
                "episode": episode_index + 1,
                "initial_state_id": evaluation.initial_state_id,
                "initial_state": _state_record(initial_state, config.c_max),
                "optimal_value": evaluation.optimal_value,
                "policy_value": evaluation.policy_value,
                "pseudo_regret": evaluation.pseudo_regret,
                "cumulative_pseudo_regret": cumulative_regret,
                "failure_entered": trajectory["failure_entered"],
                "suppressed_stages": trajectory["suppressed_stages"],
                "first_suppression_stage": trajectory["first_suppression_stage"],
                "total_power": trajectory["total_power"],
                "mean_live_width_cm": trajectory["mean_live_width_cm"],
                "realized_return": trajectory["realized_return"],
                "zero_count_actions": trajectory["zero_count_actions"],
                "zero_count_action_fraction": trajectory["zero_count_action_fraction"],
                "action_counts": trajectory["action_counts"],
                "disturbance_counts": trajectory["disturbance_counts"],
                "trajectory_digest": trajectory["trajectory_digest"],
                "early_stage_all_actions_clipped": trajectory[
                    "early_stage_all_actions_clipped"
                ],
                "early_stage_physical_decisions": trajectory[
                    "early_stage_physical_decisions"
                ],
                "learner_work": learner_record,
                "evaluation_work": asdict(evaluation.work),
                "runtime_seconds": {
                    "evaluation": evaluation_seconds,
                    "rollout": rollout_seconds,
                    "total": time.perf_counter() - episode_start,
                },
            }
        if config.output_mode is OutputMode.DETAILED:
            episode_record.update(
                {
                    "states": trajectory["states"],
                    "actions": trajectory["actions"],
                    "disturbances": trajectory["disturbances"],
                    "uniforms": trajectory["uniforms"],
                    "rewards": trajectory["rewards"],
                    "selected_zero_count_rows": trajectory["zero_count_rows"],
                }
            )
        episodes.append(episode_record)

    physical_visits = int(np.sum(pools.visit_counts))
    if physical_visits != config.episodes * HORIZON:
        raise RuntimeError("physical visit count does not equal K*H")
    visit_digest = _array_digest(pools.visit_counts)
    category_digest = _array_digest(pools.category_counts)
    diagnostic_episodes = episodes[-min(1000, len(episodes)) :]
    return {
        "arm": arm.value,
        "pooling_mode": arm.pooling_mode.value,
        "pools_per_stage": layout.pools_per_stage,
        "confidence": planner_config.confidence,
        "episodes": episodes,
        "summary": {
            "physical_visits": physical_visits,
            "final_cumulative_pseudo_regret": cumulative_regret,
            "runtime_seconds": time.perf_counter() - arm_start,
            "final_nonzero_pools": int(np.count_nonzero(pools.visit_counts)),
            "action_counts": _sum_episode_counts(episodes, "action_counts", len(Action)),
            "disturbance_counts": _sum_episode_counts(
                episodes,
                "disturbance_counts",
                len(Disturbance),
            ),
            "final_visit_counts_digest": visit_digest,
            "final_category_counts_digest": category_digest,
            "stage_visit_totals": [
                int(value) for value in pools.visit_counts.sum(axis=1)
            ],
            "mean_final_1000_pseudo_regret": float(
                np.mean(
                    [episode["pseudo_regret"] for episode in diagnostic_episodes]
                )
            ),
            "late_early_stage_all_actions_clipped_fraction": (
                late_early_stage_all_actions_clipped_fraction(episodes)
            ),
        },
    }


def _rollout_episode(
    config: ExperimentConfig,
    learner: LazyRecursivePlanner,
    snapshot: Any,
    initial_state: State,
    uniforms: np.ndarray,
    true_laws: np.ndarray,
) -> dict[str, Any]:
    state = initial_state
    observations: list[EpisodeObservation] = []
    state_records: list[dict[str, Any]] = []
    actions: list[int] = []
    disturbances: list[int] = []
    rewards: list[float] = []
    zero_count_rows: list[bool] = []
    failure_entered = False
    suppressed_stages: list[int] = []
    live_widths: list[float] = []
    early_stage_all_actions_clipped = 0
    early_stage_physical_decisions = 0

    for stage in range(1, HORIZON + 1):
        state_records.append(_state_record(state, config.c_max))
        if isinstance(state, LiveState):
            live_widths.append(width_cm(state.width))
            if is_suppressed(state):
                suppressed_stages.append(stage)
        row = learner.refresh(stage, state)
        if stage <= HORIZON // 2:
            cap = float(HORIZON - stage + 1)
            early_stage_physical_decisions += 1
            early_stage_all_actions_clipped += int(
                np.all(np.isclose(row.q_values, cap, rtol=0.0, atol=1e-12))
            )
        action = row.action
        state_id = encode_state(state, config.c_max)
        pool = int(learner.config.layout.labels[state_id, int(action)])
        zero_count_rows.append(int(snapshot.visit_counts[stage, pool]) == 0)
        law = true_laws[state_id]
        disturbance = sample_disturbance(law, float(uniforms[stage - 1]))
        stage_reward = reward(state, action, config.c_max)
        successor = transition(state, action, disturbance, config.c_max)
        if not isinstance(state, FailureState) and successor is FAILURE:
            failure_entered = True
        observations.append(EpisodeObservation(stage, state, action, disturbance))
        actions.append(int(action))
        disturbances.append(int(disturbance))
        rewards.append(stage_reward)
        state = successor

    trajectory_digest = _trajectory_digest(
        [record["state_id"] for record in state_records],
        actions,
        disturbances,
        uniforms,
    )
    return {
        "observations": observations,
        "states": state_records,
        "actions": actions,
        "disturbances": disturbances,
        "uniforms": [float(value) for value in uniforms],
        "rewards": rewards,
        "zero_count_rows": zero_count_rows,
        "zero_count_actions": int(sum(zero_count_rows)),
        "zero_count_action_fraction": float(np.mean(zero_count_rows)),
        "action_counts": np.bincount(actions, minlength=len(Action)).astype(int).tolist(),
        "disturbance_counts": np.bincount(
            disturbances,
            minlength=len(Disturbance),
        ).astype(int).tolist(),
        "trajectory_digest": trajectory_digest,
        "failure_entered": failure_entered,
        "suppressed_stages": len(suppressed_stages),
        "first_suppression_stage": suppressed_stages[0] if suppressed_stages else None,
        "total_power": float(sum(Action(action).power for action in actions)),
        "mean_live_width_cm": float(np.mean(live_widths)) if live_widths else None,
        "realized_return": float(sum(rewards)),
        "early_stage_all_actions_clipped": early_stage_all_actions_clipped,
        "early_stage_physical_decisions": early_stage_physical_decisions,
    }


def late_early_stage_all_actions_clipped_fraction(
    episodes: list[dict[str, Any]],
) -> float:
    """Return the requested final-window clipping fraction over physical decisions."""
    if not episodes:
        raise ValueError("episodes must be nonempty")
    window = episodes[-min(1000, len(episodes)) :]
    clipped = sum(
        int(episode["early_stage_all_actions_clipped"]) for episode in window
    )
    decisions = sum(
        int(episode["early_stage_physical_decisions"]) for episode in window
    )
    if decisions == 0:
        raise ValueError("diagnostic window contains no early-stage physical decisions")
    return clipped / decisions


def _replay_branch_evaluations(learner: LazyRecursivePlanner, snapshot: Any) -> int:
    branches = 0
    for stage, state_id in learner.cached_rows:
        for action in Action:
            pool = int(learner.config.layout.labels[state_id, int(action)])
            if snapshot.visit_counts[stage, pool] > 0:
                branches += len(Disturbance)
    return branches


def _state_record(state: State, c_max: int) -> dict[str, Any]:
    if isinstance(state, FailureState):
        return {"state_id": encode_state(state, c_max), "failure": True}
    return {
        "state_id": encode_state(state, c_max),
        "failure": False,
        "width": state.width,
        "radial": state.radial,
        "stake": state.stake,
    }


def _trajectory_digest(
    state_ids: list[int],
    actions: list[int],
    disturbances: list[int],
    uniforms: np.ndarray,
) -> str:
    digest = hashlib.sha256()
    for values, dtype in (
        (state_ids, np.int32),
        (actions, np.int8),
        (disturbances, np.int8),
        (uniforms, np.float64),
    ):
        digest.update(np.asarray(values, dtype=dtype).tobytes())
    return digest.hexdigest()


def _array_digest(array: np.ndarray) -> str:
    digest = hashlib.sha256()
    digest.update(np.ascontiguousarray(array).tobytes())
    return digest.hexdigest()


def _sum_episode_counts(
    episodes: list[dict[str, Any]],
    key: str,
    count: int,
) -> list[int]:
    totals = np.zeros(count, dtype=np.int64)
    for episode in episodes:
        totals += np.asarray(episode[key], dtype=np.int64)
    return totals.tolist()


def _validate_config(config: ExperimentConfig) -> None:
    if not config.name:
        raise ValueError("experiment name must be nonempty")
    if config.episodes < 1:
        raise ValueError("episodes must be positive")
    if config.seed < 1:
        raise ValueError("learning seed must be positive")
    if not 0.0 < config.confidence_p < 1.0:
        raise ValueError("confidence_p must lie in (0, 1)")
    if config.c_max not in STAKE_RESOLUTIONS:
        raise ValueError(f"mission_stake_C must be one of {STAKE_RESOLUTIONS}")
    if config.resolution < 1:
        raise ValueError("context resolution must be positive")
    if config.statistical_bonus_scale < 0.0:
        raise ValueError("statistical_bonus_scale must be nonnegative")
    if config.tier is Tier.EXACT and config.resolution != EXACT_CONTEXT_RESOLUTION:
        raise ValueError("Tier E requires context resolution 4")
    if not config.arms or len(set(config.arms)) != len(config.arms):
        raise ValueError("arms must be a nonempty unique subset")
    if any(arm not in MANDATORY_ARMS for arm in config.arms):
        raise ValueError("arms must come from the four predeclared arms")


def _git_metadata() -> dict[str, Any]:
    try:
        commit = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            check=True,
            capture_output=True,
            text=True,
        ).stdout.strip()
        dirty = bool(
            subprocess.run(
                ["git", "status", "--porcelain", "--untracked-files=no"],
                check=True,
                capture_output=True,
                text=True,
            ).stdout.strip()
        )
        return {"commit": commit, "dirty": dirty}
    except (OSError, subprocess.CalledProcessError):
        revision_file = Path(__file__).resolve().parents[2] / "SOURCE_REVISION"
        if revision_file.exists():
            return {"commit": revision_file.read_text(encoding="utf-8").strip(), "dirty": False}
        return {"commit": None, "dirty": None}


def _software_versions() -> dict[str, str]:
    try:
        package_version = importlib.metadata.version("context-pooled-replay-ntm")
    except importlib.metadata.PackageNotFoundError:
        package_version = "not-installed"
    return {
        "python": platform.python_version(),
        "platform": platform.platform(),
        "package": package_version,
        "numpy": np.__version__,
        "pandas": pandas.__version__,
        "matplotlib": matplotlib.__version__,
        "pyyaml": yaml.__version__,
        "executable": sys.executable,
    }


def _peak_rss_bytes() -> int:
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return int(peak if sys.platform == "darwin" else peak * 1024)
