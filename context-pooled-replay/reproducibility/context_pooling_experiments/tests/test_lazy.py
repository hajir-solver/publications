from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import pytest

from context_replay.config import HORIZON
from context_replay.dense import build_dense_known_model
from context_replay.dynamics import transition
from context_replay.encodings import (
    Action,
    Disturbance,
    LiveState,
    State,
    decode_state,
    encode_state,
    state_count,
)
from context_replay.fresh import (
    FreshPlan,
    make_fresh_planner_config,
    plan_fresh_with_model,
)
from context_replay.laws import Tier, disturbance_law, sample_disturbance
from context_replay.lazy import LazyRecursivePlanner
from context_replay.pools import (
    EmpiricalPools,
    EpisodeObservation,
    PoolingMode,
    build_pool_layout,
)


def _random_history(
    pools: EmpiricalPools,
    rng: np.random.Generator,
    observations: int,
) -> None:
    count = state_count(pools.layout.c_max)
    batch = [
        EpisodeObservation(
            int(rng.integers(1, HORIZON + 1)),
            decode_state(int(rng.integers(count)), pools.layout.c_max),
            Action(int(rng.integers(len(Action)))),
            Disturbance(int(rng.integers(len(Disturbance)))),
        )
        for _ in range(observations)
    ]
    pools.update_after_episode(batch)


def _assert_all_cached_rows_equal_fresh(
    lazy: LazyRecursivePlanner,
    fresh: FreshPlan,
) -> None:
    assert lazy.cached_rows
    for (stage, state_id), row in lazy.cached_rows.items():
        assert np.allclose(
            row.q_values,
            fresh.q_values[stage, state_id],
            rtol=0.0,
            atol=1e-12,
        )
        assert row.value == pytest.approx(
            fresh.values[stage, state_id],
            rel=0.0,
            abs=1e-12,
        )
        assert int(row.action) == int(fresh.policy[stage, state_id])


@pytest.mark.parametrize(
    ("mode", "tier", "resolution", "c_max", "seed"),
    [
        (PoolingMode.CONTEXT_REPLAY, Tier.EXACT, 4, 4, 10),
        (PoolingMode.CONTEXT_REPLAY, Tier.SMOOTH, 8, 4, 11),
        (PoolingMode.CONTEXT_REPLAY, Tier.SMOOTH, 4, 20, 12),
        (PoolingMode.PHYSICAL_REPLAY, Tier.EXACT, 4, 4, 13),
        (PoolingMode.STATEWISE_REPLAY, Tier.EXACT, 4, 4, 14),
        (PoolingMode.CONTEXT_NO_REPLAY, Tier.EXACT, 4, 4, 15),
    ],
)
def test_randomized_queried_rows_match_dense_fresh(
    mode: PoolingMode,
    tier: Tier,
    resolution: int,
    c_max: int,
    seed: int,
) -> None:
    rng = np.random.default_rng(seed)
    layout = build_pool_layout(mode, c_max, tier, resolution)
    pools = EmpiricalPools(layout)
    _random_history(pools, rng, 500)
    snapshot = pools.snapshot()
    original_visits = pools.visit_counts.copy()
    original_categories = pools.category_counts.copy()
    original_snapshot_visits = snapshot.visit_counts.copy()
    original_snapshot_laws = snapshot.empirical_laws.copy()
    config = make_fresh_planner_config(layout, 1000)
    model = build_dense_known_model(c_max)
    fresh = plan_fresh_with_model(config, snapshot, model)
    lazy = LazyRecursivePlanner(config, snapshot, model)

    for _ in range(20):
        lazy.refresh(
            int(rng.integers(1, HORIZON + 1)),
            int(rng.integers(state_count(c_max))),
        )
    _assert_all_cached_rows_equal_fresh(lazy, fresh)
    assert all(refreshes == 1 for refreshes in lazy.refresh_counts.values())
    assert lazy.work.refreshed_rows == len(lazy.cached_rows)
    assert lazy.work.refreshed_rows == sum(lazy.work.rows_by_stage)
    assert np.array_equal(pools.visit_counts, original_visits)
    assert np.array_equal(pools.category_counts, original_categories)
    assert np.array_equal(snapshot.visit_counts, original_snapshot_visits)
    assert np.array_equal(snapshot.empirical_laws, original_snapshot_laws)


def test_unseen_query_refreshes_once_without_recursive_successors() -> None:
    layout = build_pool_layout(PoolingMode.CONTEXT_REPLAY, 4, Tier.EXACT)
    pools = EmpiricalPools(layout)
    snapshot = pools.snapshot()
    config = make_fresh_planner_config(layout, 100)
    lazy = LazyRecursivePlanner(config, snapshot)
    state = LiveState(11, 3, 2)
    first = lazy.refresh(1, state)
    assert np.all(first.q_values == HORIZON)
    assert first.action is Action.MEDIUM
    assert lazy.work.refreshed_rows == 1
    second = lazy.refresh(1, state)
    assert second is first
    assert lazy.work.refreshed_rows == 1
    assert lazy.work.cache_hits == 1
    assert list(lazy.refresh_counts.values()) == [1]
    assert np.sum(pools.visit_counts) == 0


def test_populated_query_memoizes_recursive_closure_and_respects_bound() -> None:
    layout = build_pool_layout(PoolingMode.CONTEXT_REPLAY, 4, Tier.EXACT)
    pools = EmpiricalPools(layout)
    observations = [
        EpisodeObservation(
            stage,
            LiveState(width, radial, 2),
            Action.MEDIUM,
            Disturbance((stage + width) % len(Disturbance)),
        )
        for stage in range(1, HORIZON + 1)
        for width in range(25)
        for radial in range(24)
    ]
    pools.update_after_episode(observations)
    snapshot = pools.snapshot()
    config = make_fresh_planner_config(layout, 10_000)
    model = build_dense_known_model(4)
    fresh = plan_fresh_with_model(config, snapshot, model)
    lazy = LazyRecursivePlanner(config, snapshot, model)
    initial = LiveState(11, 3, 2)
    lazy.refresh(1, initial)
    _assert_all_cached_rows_equal_fresh(lazy, fresh)
    assert lazy.work.refreshed_rows <= HORIZON * (25 + 1)
    refreshed = lazy.work.refreshed_rows
    descendant = next(iter(lazy.cached_rows))
    lazy.refresh(*descendant)
    assert lazy.work.refreshed_rows == refreshed
    assert all(value == 1 for value in lazy.refresh_counts.values())


def _rollout(
    fresh: FreshPlan,
    lazy: LazyRecursivePlanner,
    initial: State,
    uniforms: Sequence[float],
    tier: Tier,
    c_max: int,
) -> tuple[tuple[State, ...], tuple[EpisodeObservation, ...], tuple[EpisodeObservation, ...]]:
    fresh_state = initial
    lazy_state = initial
    states: list[State] = [initial]
    actions: list[Action] = []
    disturbances: list[Disturbance] = []
    fresh_observations: list[EpisodeObservation] = []
    lazy_observations: list[EpisodeObservation] = []
    for stage, uniform in enumerate(uniforms, start=1):
        fresh_id = encode_state(fresh_state, c_max)
        fresh_action = Action(int(fresh.policy[stage, fresh_id]))
        lazy_row = lazy.refresh(stage, lazy_state)
        assert lazy_row.action is fresh_action
        assert lazy_state == fresh_state
        fresh_disturbance = sample_disturbance(
            disturbance_law(fresh_state, c_max, tier),
            float(uniform),
        )
        lazy_disturbance = sample_disturbance(
            disturbance_law(lazy_state, c_max, tier),
            float(uniform),
        )
        assert lazy_disturbance is fresh_disturbance
        fresh_successor = transition(fresh_state, fresh_action, fresh_disturbance, c_max)
        lazy_successor = transition(lazy_state, lazy_row.action, lazy_disturbance, c_max)
        assert lazy_successor == fresh_successor
        actions.append(fresh_action)
        disturbances.append(fresh_disturbance)
        fresh_observations.append(
            EpisodeObservation(stage, fresh_state, fresh_action, fresh_disturbance)
        )
        lazy_observations.append(
            EpisodeObservation(stage, lazy_state, lazy_row.action, lazy_disturbance)
        )
        states.append(fresh_successor)
        fresh_state = fresh_successor
        lazy_state = lazy_successor
    assert len(actions) == HORIZON
    assert len(disturbances) == HORIZON
    return tuple(states), tuple(fresh_observations), tuple(lazy_observations)


@pytest.mark.parametrize(
    ("mode", "tier", "resolution"),
    [
        (PoolingMode.CONTEXT_REPLAY, Tier.EXACT, 4),
        (PoolingMode.CONTEXT_REPLAY, Tier.SMOOTH, 8),
        (PoolingMode.PHYSICAL_REPLAY, Tier.EXACT, 4),
        (PoolingMode.STATEWISE_REPLAY, Tier.EXACT, 4),
        (PoolingMode.CONTEXT_NO_REPLAY, Tier.EXACT, 4),
    ],
)
def test_common_random_numbers_give_identical_trajectories_and_counts(
    mode: PoolingMode,
    tier: Tier,
    resolution: int,
) -> None:
    rng = np.random.default_rng(84)
    layout = build_pool_layout(mode, 4, tier, resolution)
    history = EmpiricalPools(layout)
    _random_history(history, rng, 400)
    snapshot = history.snapshot()
    before_history = history.visit_counts.copy()
    config = make_fresh_planner_config(layout, 1000)
    model = build_dense_known_model(4)
    fresh = plan_fresh_with_model(config, snapshot, model)
    lazy = LazyRecursivePlanner(config, snapshot, model)
    uniforms = rng.random(HORIZON)
    result = _rollout(fresh, lazy, LiveState(11, 3, 2), uniforms, tier, 4)
    states, fresh_observations, lazy_observations = result
    assert len(states) == HORIZON + 1
    assert fresh_observations == lazy_observations
    _assert_all_cached_rows_equal_fresh(lazy, fresh)
    assert np.array_equal(history.visit_counts, before_history)

    fresh_counts = EmpiricalPools(layout)
    lazy_counts = EmpiricalPools(layout)
    assert np.sum(fresh_counts.visit_counts) == 0
    assert np.sum(lazy_counts.visit_counts) == 0
    fresh_counts.update_after_episode(fresh_observations)
    lazy_counts.update_after_episode(lazy_observations)
    assert np.array_equal(fresh_counts.visit_counts, lazy_counts.visit_counts)
    assert np.array_equal(fresh_counts.category_counts, lazy_counts.category_counts)
    assert np.sum(fresh_counts.visit_counts) == HORIZON
