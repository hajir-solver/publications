from __future__ import annotations

import numpy as np
import pytest

from context_replay.config import HORIZON
from context_replay.encodings import Action, Disturbance, LiveState, encode_state, state_count
from context_replay.fresh import (
    confidence_bonus,
    confidence_parameter,
    fresh_bellman_backup,
    make_fresh_planner_config,
    plan_fresh,
)
from context_replay.laws import Tier
from context_replay.pools import (
    EmpiricalPools,
    EpisodeObservation,
    PoolingMode,
    build_pool_layout,
)


def test_confidence_parameters_match_pinned_arm_values() -> None:
    expected = [
        (340, 20.81),
        (1020, 21.91),
        (12020, 24.37),
        (60020, 25.98),
        (1212020, 28.99),
    ]
    for total_pools, rounded in expected:
        assert confidence_parameter(total_pools, 10_000) == pytest.approx(rounded, abs=0.005)


def test_confidence_bonus_uses_one_based_paper_stage_indexing() -> None:
    confidence = 20.0
    assert confidence_bonus(HORIZON, 1, confidence, 1.15 / 4) == 0.0
    expected = (HORIZON - 5) / 2 * np.sqrt(2 * confidence / 4) + (HORIZON - 5) * (
        1.15 / 4
    )
    assert confidence_bonus(5, 4, confidence, 1.15 / 4) == pytest.approx(expected)
    assert confidence_bonus(5, 16, confidence, 0.0) < confidence_bonus(
        5, 4, confidence, 0.0
    )


def test_statistical_bonus_scale_changes_only_statistical_term() -> None:
    stage = 5
    count = 4
    confidence = 20.0
    epsilon = 1.15 / 4
    remaining = HORIZON - stage
    statistical = remaining / 2 * np.sqrt(2 * confidence / count)
    mismatch = remaining * epsilon

    assert confidence_bonus(stage, count, confidence, epsilon) == (
        confidence_bonus(stage, count, confidence, epsilon, 1.0)
    )
    assert confidence_bonus(stage, count, confidence, epsilon, 0.25) == (
        pytest.approx(0.25 * statistical + mismatch)
    )
    assert confidence_bonus(stage, count, confidence, epsilon, 0.0) == (
        pytest.approx(mismatch)
    )


def test_tiny_unseen_rows_are_maximally_optimistic_and_tie_to_medium() -> None:
    rewards = np.array([[0.1, 0.2, 0.3], [0.5, 0.4, 0.3]])
    successors = np.zeros((2, len(Action), len(Disturbance)), dtype=np.int32)
    labels = np.zeros((2, len(Action)), dtype=np.int32)
    q_values = fresh_bellman_backup(
        rewards,
        successors,
        np.zeros(2),
        labels,
        np.zeros(1, dtype=np.int64),
        np.zeros((1, len(Disturbance))),
        stage=7,
        confidence=10.0,
        epsilon=0.0,
    )
    assert np.all(q_values == HORIZON - 7 + 1)
    assert np.all(np.argmax(q_values, axis=1) == int(Action.MEDIUM))
    zero_scale = fresh_bellman_backup(
        rewards,
        successors,
        np.zeros(2),
        labels,
        np.zeros(1, dtype=np.int64),
        np.zeros((1, len(Disturbance))),
        stage=7,
        confidence=10.0,
        epsilon=0.0,
        statistical_bonus_scale=0.0,
    )
    assert np.array_equal(zero_scale, q_values)


def test_tiny_seen_backup_uses_empirical_law_bonus_and_clipping() -> None:
    rewards = np.array([[0.1, 0.2, 0.3], [1.5, 0.0, 0.0]])
    successors = np.array(
        [
            [[0, 1, 1], [1, 0, 1], [1, 1, 0]],
            [[1, 1, 1], [1, 1, 1], [1, 1, 1]],
        ],
        dtype=np.int32,
    )
    labels = np.zeros((2, len(Action)), dtype=np.int32)
    laws = np.array([[0.5, 0.25, 0.25]])
    q_values = fresh_bellman_backup(
        rewards,
        successors,
        np.array([0.5, 1.0]),
        labels,
        np.array([4]),
        laws,
        stage=HORIZON - 1,
        confidence=0.0,
        epsilon=0.0,
    )
    assert q_values[0, 0] == pytest.approx(0.1 + 0.5 * 0.5 + 0.5 * 1.0)
    assert q_values[0, 1] == pytest.approx(0.2 + 0.25 * 0.5 + 0.75 * 1.0)
    assert q_values[1, 0] == 2.0


def test_no_replay_can_mix_seen_and_unseen_actions() -> None:
    rewards = np.zeros((1, len(Action)))
    successors = np.zeros((1, len(Action), len(Disturbance)), dtype=np.int32)
    labels = np.array([[0, 1, 2]])
    counts = np.array([1, 0, 1])
    laws = np.array([[1.0, 0.0, 0.0], [0.0, 0.0, 0.0], [1.0, 0.0, 0.0]])
    q_values = fresh_bellman_backup(
        rewards,
        successors,
        np.zeros(1),
        labels,
        counts,
        laws,
        stage=HORIZON,
        confidence=0.0,
        epsilon=0.0,
    )
    assert np.array_equal(q_values[0], [0.0, 1.0, 0.0])
    assert np.argmax(q_values[0]) == int(Action.LOW)


@pytest.mark.parametrize(
    "mode",
    [
        PoolingMode.CONTEXT_REPLAY,
        PoolingMode.PHYSICAL_REPLAY,
        PoolingMode.STATEWISE_REPLAY,
        PoolingMode.CONTEXT_NO_REPLAY,
    ],
)
def test_zero_snapshot_full_fresh_plan_and_queries_do_not_update_counts(
    mode: PoolingMode,
) -> None:
    layout = build_pool_layout(mode, 4, Tier.EXACT)
    pools = EmpiricalPools(layout)
    snapshot = pools.snapshot()
    config = make_fresh_planner_config(layout, 100)
    before_visits = pools.visit_counts.copy()
    before_categories = pools.category_counts.copy()
    plan = plan_fresh(config, snapshot)
    count = state_count(4)
    assert plan.values.shape == (HORIZON + 2, count)
    assert plan.q_values.shape == (HORIZON + 1, count, len(Action))
    assert plan.policy.shape == (HORIZON + 1, count)
    for stage in range(1, HORIZON + 1):
        assert np.all(plan.q_values[stage] == HORIZON - stage + 1)
        assert np.all(plan.values[stage] == HORIZON - stage + 1)
        assert np.all(plan.policy[stage] == int(Action.MEDIUM))
    assert np.all(plan.values[HORIZON + 1] == 0.0)
    assert np.array_equal(pools.visit_counts, before_visits)
    assert np.array_equal(pools.category_counts, before_categories)
    assert np.sum(snapshot.visit_counts) == 0
    assert not plan.values.flags.writeable
    assert not plan.q_values.flags.writeable
    assert not plan.policy.flags.writeable


def test_episode_snapshot_stays_frozen_until_next_snapshot() -> None:
    layout = build_pool_layout(PoolingMode.CONTEXT_REPLAY, 4, Tier.EXACT)
    pools = EmpiricalPools(layout)
    config = make_fresh_planner_config(layout, 100)
    first_snapshot = pools.snapshot()
    first_plan = plan_fresh(config, first_snapshot)
    state = LiveState(7, 9, 3)
    observations = [
        EpisodeObservation(20, state, Action.MEDIUM, Disturbance.ALIGNED),
        EpisodeObservation(20, state, Action.LOW, Disturbance.ALIGNED),
    ]
    assert np.array_equal(plan_fresh(config, first_snapshot).q_values, first_plan.q_values)
    pools.update_after_episode(observations)
    assert np.sum(first_snapshot.visit_counts) == 0
    second_snapshot = pools.snapshot()
    second_plan = plan_fresh(config, second_snapshot)
    state_id = encode_state(state, 4)
    assert np.all(first_plan.q_values[20, state_id] == 1.0)
    assert second_plan.q_values[20, state_id, int(Action.MEDIUM)] < 1.0
    assert np.sum(second_snapshot.visit_counts) == 2


def test_scale_one_fresh_planner_is_exactly_backward_compatible() -> None:
    layout = build_pool_layout(PoolingMode.CONTEXT_REPLAY, 4, Tier.EXACT)
    pools = EmpiricalPools(layout)
    state = LiveState(7, 9, 3)
    pools.update_after_episode(
        [EpisodeObservation(20, state, Action.MEDIUM, Disturbance.ALIGNED)]
    )
    snapshot = pools.snapshot()
    default = plan_fresh(make_fresh_planner_config(layout, 100), snapshot)
    explicit = plan_fresh(
        make_fresh_planner_config(layout, 100, 0.05, 1.0),
        snapshot,
    )
    assert np.array_equal(default.q_values, explicit.q_values)
    assert np.array_equal(default.values, explicit.values)
    assert np.array_equal(default.policy, explicit.policy)


def test_snapshot_layout_mismatch_is_rejected() -> None:
    context = build_pool_layout(PoolingMode.CONTEXT_REPLAY, 4, Tier.EXACT)
    physical = build_pool_layout(PoolingMode.PHYSICAL_REPLAY, 4, Tier.EXACT)
    snapshot = EmpiricalPools(context).snapshot()
    with pytest.raises(ValueError):
        plan_fresh(make_fresh_planner_config(physical, 100), snapshot)
