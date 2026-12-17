"""Conceptual dense fresh optimistic planner."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from context_replay.config import HORIZON
from context_replay.dense import DenseKnownModel, build_dense_known_model
from context_replay.encodings import Action, Disturbance, state_count
from context_replay.pools import FrozenEmpiricalModel, PoolLayout


@dataclass(frozen=True, slots=True)
class FreshPlannerConfig:
    """Pinned inputs to one arm's conceptual fresh planner."""

    layout: PoolLayout
    episode_budget: int
    failure_probability: float
    statistical_bonus_scale: float = 1.0

    @property
    def confidence(self) -> float:
        return confidence_parameter(
            self.layout.total_stage_pools,
            self.episode_budget,
            self.failure_probability,
        )


@dataclass(frozen=True, slots=True)
class FreshPlan:
    """Dense optimistic rows, values, and deterministic greedy policy."""

    values: np.ndarray
    q_values: np.ndarray
    policy: np.ndarray


def make_fresh_planner_config(
    layout: PoolLayout,
    episode_budget: int,
    failure_probability: float = 0.05,
    statistical_bonus_scale: float = 1.0,
) -> FreshPlannerConfig:
    """Create a validated planner configuration and its confidence parameter."""
    confidence_parameter(layout.total_stage_pools, episode_budget, failure_probability)
    if statistical_bonus_scale < 0.0:
        raise ValueError("statistical_bonus_scale must be nonnegative")
    return FreshPlannerConfig(
        layout,
        episode_budget,
        failure_probability,
        statistical_bonus_scale,
    )


def confidence_parameter(
    total_stage_pools: int,
    episode_budget: int,
    failure_probability: float = 0.05,
) -> float:
    """Return ``Lambda = D log(2) + log(2 M K / p)`` with ``D=3``."""
    if total_stage_pools < 1:
        raise ValueError("total_stage_pools must be positive")
    if episode_budget < 1:
        raise ValueError("episode_budget must be positive")
    if not 0.0 < failure_probability < 1.0:
        raise ValueError("failure_probability must lie in (0, 1)")
    return len(Disturbance) * np.log(2.0) + np.log(
        2.0 * total_stage_pools * episode_budget / failure_probability
    )


def confidence_bonus(
    stage: int,
    count: int,
    confidence: float,
    epsilon: float,
    statistical_bonus_scale: float = 1.0,
) -> float:
    """Return the paper's positive-count Hoeffding/context bonus."""
    if not 1 <= stage <= HORIZON:
        raise ValueError(f"stage must be in [1, {HORIZON}]")
    if count < 1:
        raise ValueError("count must be positive")
    if confidence < 0.0 or epsilon < 0.0 or statistical_bonus_scale < 0.0:
        raise ValueError("confidence, epsilon, and bonus scale must be nonnegative")
    remaining = HORIZON - stage
    return (
        statistical_bonus_scale
        * remaining
        / 2.0
        * np.sqrt(2.0 * confidence / count)
        + remaining * epsilon
    )


def fresh_bellman_backup(
    rewards: np.ndarray,
    successors: np.ndarray,
    next_values: np.ndarray,
    pool_labels: np.ndarray,
    visit_counts: np.ndarray,
    empirical_laws: np.ndarray,
    stage: int,
    confidence: float,
    epsilon: float,
    statistical_bonus_scale: float = 1.0,
) -> np.ndarray:
    """Compute one dense fresh stage, including unseen optimism and clipping."""
    rewards_array = np.asarray(rewards, dtype=np.float64)
    successors_array = np.asarray(successors)
    next_array = np.asarray(next_values, dtype=np.float64)
    labels_array = np.asarray(pool_labels)
    counts_array = np.asarray(visit_counts)
    laws_array = np.asarray(empirical_laws, dtype=np.float64)
    state_total, action_total = rewards_array.shape
    expected_successor_shape = (state_total, action_total, len(Disturbance))
    if successors_array.shape != expected_successor_shape:
        raise ValueError(f"successors must have shape {expected_successor_shape}")
    if labels_array.shape != rewards_array.shape:
        raise ValueError("pool_labels must match rewards")
    if next_array.shape != (state_total,):
        raise ValueError(f"next_values must have shape ({state_total},)")
    if counts_array.ndim != 1 or laws_array.shape != (len(counts_array), len(Disturbance)):
        raise ValueError("pool counts and empirical laws have incompatible shapes")
    if not 1 <= stage <= HORIZON:
        raise ValueError(f"stage must be in [1, {HORIZON}]")
    if confidence < 0.0 or epsilon < 0.0 or statistical_bonus_scale < 0.0:
        raise ValueError("confidence, epsilon, and bonus scale must be nonnegative")
    if not np.issubdtype(successors_array.dtype, np.integer):
        raise ValueError("successors must have an integer dtype")
    if np.any(successors_array < 0) or np.any(successors_array >= state_total):
        raise ValueError("successor index out of range")
    if not np.issubdtype(labels_array.dtype, np.integer):
        raise ValueError("pool_labels must have an integer dtype")
    if np.any(labels_array < 0) or np.any(labels_array >= len(counts_array)):
        raise ValueError("pool label out of range")
    if np.any(counts_array < 0):
        raise ValueError("visit counts must be nonnegative")
    seen_pools = counts_array > 0
    if np.any(laws_array[seen_pools] < 0.0) or not np.allclose(
        laws_array[seen_pools].sum(axis=1),
        1.0,
        rtol=0.0,
        atol=1e-12,
    ):
        raise ValueError("seen empirical laws must be probability vectors")

    cap = float(HORIZON - stage + 1)
    q_values = np.full(rewards_array.shape, cap, dtype=np.float64)
    for action in range(action_total):
        pools = labels_array[:, action]
        counts = counts_array[pools]
        seen = counts > 0
        if not np.any(seen):
            continue
        seen_pools = pools[seen]
        continuation = next_array[successors_array[seen, action]]
        expectations = np.sum(laws_array[seen_pools] * continuation, axis=1)
        remaining = HORIZON - stage
        bonuses = (
            statistical_bonus_scale
            * remaining
            / 2.0
            * np.sqrt(2.0 * confidence / counts[seen])
            + remaining * epsilon
        )
        q_values[seen, action] = np.minimum(
            cap,
            rewards_array[seen, action] + expectations + bonuses,
        )
    return q_values


def plan_fresh(config: FreshPlannerConfig, snapshot: FrozenEmpiricalModel) -> FreshPlan:
    """Run the conceptual full-state fresh optimistic backward sweep."""
    return plan_fresh_with_model(
        config,
        snapshot,
        build_dense_known_model(config.layout.c_max),
    )


def plan_fresh_with_model(
    config: FreshPlannerConfig,
    snapshot: FrozenEmpiricalModel,
    model: DenseKnownModel,
) -> FreshPlan:
    """Run a fresh sweep with prebuilt known mechanics."""
    _validate_snapshot(config, snapshot)
    if model.c_max != config.layout.c_max:
        raise ValueError("dense model and planner configuration do not match")
    layout = config.layout
    count = state_count(layout.c_max)
    values = np.zeros((HORIZON + 2, count), dtype=np.float64)
    q_values = np.zeros((HORIZON + 1, count, len(Action)), dtype=np.float64)
    policy = np.zeros((HORIZON + 1, count), dtype=np.int8)

    for stage in range(HORIZON, 0, -1):
        q_values[stage] = fresh_bellman_backup(
            model.rewards,
            model.successors,
            values[stage + 1],
            layout.labels,
            snapshot.visit_counts[stage],
            snapshot.empirical_laws[stage],
            stage,
            config.confidence,
            layout.epsilon,
            config.statistical_bonus_scale,
        )
        policy[stage] = np.argmax(q_values[stage], axis=1)
        values[stage] = np.max(q_values[stage], axis=1)

    for array in (values, q_values, policy):
        array.setflags(write=False)
    return FreshPlan(values, q_values, policy)


def _validate_snapshot(
    config: FreshPlannerConfig,
    snapshot: FrozenEmpiricalModel,
) -> None:
    layout = config.layout
    if snapshot.layout_signature != layout.signature:
        raise ValueError("snapshot and planner pool layouts do not match")
    expected_pool_shape = (HORIZON + 1, layout.pools_per_stage)
    if snapshot.visit_counts.shape != expected_pool_shape:
        raise ValueError("snapshot visit-count shape does not match layout")
    expected_category_shape = (*expected_pool_shape, len(Disturbance))
    if snapshot.category_counts.shape != expected_category_shape:
        raise ValueError("snapshot category-count shape does not match layout")
    if snapshot.empirical_laws.shape != expected_category_shape:
        raise ValueError("snapshot empirical-law shape does not match layout")
    if any(
        array.flags.writeable
        for array in (
            snapshot.visit_counts,
            snapshot.category_counts,
            snapshot.empirical_laws,
        )
    ):
        raise ValueError("planner requires an immutable episode snapshot")
