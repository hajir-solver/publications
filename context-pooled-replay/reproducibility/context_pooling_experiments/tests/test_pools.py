from __future__ import annotations

import numpy as np
import pytest

from context_replay.config import HORIZON
from context_replay.encodings import FAILURE, Action, Disturbance, LiveState, state_count
from context_replay.laws import Tier
from context_replay.pools import (
    EmpiricalPools,
    EpisodeObservation,
    PoolingMode,
    build_pool_layout,
)


@pytest.mark.parametrize(
    ("mode", "c_max", "expected_per_stage", "expected_total"),
    [
        (PoolingMode.CONTEXT_REPLAY, 4, 17, 340),
        (PoolingMode.CONTEXT_NO_REPLAY, 4, 51, 1020),
        (PoolingMode.PHYSICAL_REPLAY, 4, 601, 12020),
        (PoolingMode.STATEWISE_REPLAY, 4, 3001, 60020),
        (PoolingMode.STATEWISE_REPLAY, 100, 60601, 1212020),
    ],
)
def test_pool_cardinalities(
    mode: PoolingMode,
    c_max: int,
    expected_per_stage: int,
    expected_total: int,
) -> None:
    layout = build_pool_layout(mode, c_max, Tier.EXACT)
    assert layout.pools_per_stage == expected_per_stage
    assert layout.total_stage_pools == expected_total
    assert layout.labels.shape == (state_count(c_max), len(Action))
    assert set(layout.labels.ravel()) == set(range(expected_per_stage))


def test_pool_mappings_have_the_pinned_invariances() -> None:
    low_stake = LiveState(7, 9, 0)
    high_stake = LiveState(7, 9, 4)
    different_physical = LiveState(8, 9, 0)
    context = build_pool_layout(PoolingMode.CONTEXT_REPLAY, 4, Tier.EXACT)
    assert context.pool_id(low_stake, Action.MEDIUM) == context.pool_id(
        high_stake, Action.FULL
    )

    physical = build_pool_layout(PoolingMode.PHYSICAL_REPLAY, 4, Tier.SMOOTH)
    assert physical.pool_id(low_stake, Action.MEDIUM) == physical.pool_id(
        high_stake, Action.FULL
    )
    assert physical.pool_id(low_stake, Action.MEDIUM) != physical.pool_id(
        different_physical, Action.MEDIUM
    )
    assert physical.epsilon == 0.0

    statewise = build_pool_layout(PoolingMode.STATEWISE_REPLAY, 4, Tier.SMOOTH)
    assert statewise.pool_id(low_stake, Action.MEDIUM) != statewise.pool_id(
        high_stake, Action.MEDIUM
    )
    assert statewise.pool_id(low_stake, Action.MEDIUM) == statewise.pool_id(
        low_stake, Action.FULL
    )
    assert statewise.epsilon == 0.0

    no_replay = build_pool_layout(PoolingMode.CONTEXT_NO_REPLAY, 4, Tier.EXACT)
    assert no_replay.pool_id(low_stake, Action.MEDIUM) != no_replay.pool_id(
        low_stake, Action.LOW
    )
    assert no_replay.pool_id(low_stake, Action.MEDIUM) == no_replay.pool_id(
        high_stake, Action.MEDIUM
    )
    assert all(
        layout.pool_id(FAILURE, action) < layout.pools_per_stage
        for layout in (context, physical, statewise, no_replay)
        for action in Action
    )


def test_smooth_context_epsilon_and_exact_resolution_validation() -> None:
    smooth = build_pool_layout(PoolingMode.CONTEXT_REPLAY, 20, Tier.SMOOTH, 8)
    assert smooth.epsilon == 1.15 / 8
    with pytest.raises(ValueError):
        build_pool_layout(PoolingMode.CONTEXT_REPLAY, 20, Tier.EXACT, 8)


@pytest.mark.parametrize(
    "mode",
    [
        PoolingMode.CONTEXT_REPLAY,
        PoolingMode.PHYSICAL_REPLAY,
        PoolingMode.STATEWISE_REPLAY,
    ],
)
def test_replay_visit_updates_one_shared_pool_once(mode: PoolingMode) -> None:
    layout = build_pool_layout(mode, 4, Tier.EXACT)
    pools = EmpiricalPools(layout)
    state = LiveState(7, 9, 3)
    observation = EpisodeObservation(2, state, Action.FULL, Disturbance.MODERATELY_MISALIGNED)
    before = pools.snapshot()
    assert np.sum(before.visit_counts) == 0
    pools.update_after_episode([observation])
    pool = layout.pool_id(state, Action.FULL)
    assert pools.visit_counts[2, pool] == 1
    assert pools.category_counts[2, pool, int(Disturbance.MODERATELY_MISALIGNED)] == 1
    assert np.sum(pools.visit_counts) == 1
    assert np.sum(before.visit_counts) == 0
    assert layout.pool_id(state, Action.MEDIUM) == pool


def test_no_replay_updates_only_selected_action_pool() -> None:
    layout = build_pool_layout(PoolingMode.CONTEXT_NO_REPLAY, 4, Tier.EXACT)
    pools = EmpiricalPools(layout)
    state = LiveState(7, 9, 3)
    pools.update_after_episode(
        [EpisodeObservation(2, state, Action.FULL, Disturbance.SEVERELY_MISALIGNED)]
    )
    selected = layout.pool_id(state, Action.FULL)
    assert pools.visit_counts[2, selected] == 1
    assert pools.visit_counts[2, layout.pool_id(state, Action.MEDIUM)] == 0
    assert pools.visit_counts[2, layout.pool_id(state, Action.LOW)] == 0


def test_snapshots_are_frozen_independent_and_contain_empirical_laws() -> None:
    layout = build_pool_layout(PoolingMode.CONTEXT_REPLAY, 4, Tier.EXACT)
    pools = EmpiricalPools(layout)
    state = LiveState(7, 9, 3)
    observations = [
        EpisodeObservation(1, state, Action.MEDIUM, Disturbance.ALIGNED),
        EpisodeObservation(1, state, Action.LOW, Disturbance.ALIGNED),
        EpisodeObservation(1, state, Action.FULL, Disturbance.SEVERELY_MISALIGNED),
    ]
    empty = pools.snapshot()
    pools.update_after_episode(observations)
    populated = pools.snapshot()
    pool = layout.pool_id(state, Action.MEDIUM)
    assert np.array_equal(populated.empirical_laws[1, pool], [2 / 3, 0.0, 1 / 3])
    assert np.sum(empty.visit_counts) == 0
    assert np.sum(populated.visit_counts) == 3
    for array in (
        populated.visit_counts,
        populated.category_counts,
        populated.empirical_laws,
    ):
        assert not array.flags.writeable
    with pytest.raises(ValueError):
        populated.visit_counts[1, pool] = 10


def test_invalid_episode_batch_is_atomic() -> None:
    layout = build_pool_layout(PoolingMode.CONTEXT_REPLAY, 4, Tier.EXACT)
    pools = EmpiricalPools(layout)
    valid = EpisodeObservation(1, LiveState(7, 9, 3), Action.MEDIUM, Disturbance.ALIGNED)
    invalid = EpisodeObservation(
        HORIZON + 1,
        LiveState(7, 9, 3),
        Action.MEDIUM,
        Disturbance.ALIGNED,
    )
    with pytest.raises(ValueError):
        pools.update_after_episode([valid, invalid])
    assert np.sum(pools.visit_counts) == 0
    assert np.sum(pools.category_counts) == 0
