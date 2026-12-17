from __future__ import annotations

import numpy as np
import pytest

from context_replay.config import HORIZON
from context_replay.dense import build_dense_known_model
from context_replay.encodings import Action, Disturbance, LiveState, decode_state, state_count
from context_replay.evaluation import (
    DenseEpisodePolicy,
    LazyEpisodePolicy,
    TruePolicyEvaluator,
    evaluate_episode_pseudo_regret,
)
from context_replay.fresh import make_fresh_planner_config, plan_fresh_with_model
from context_replay.laws import Tier
from context_replay.lazy import LazyRecursivePlanner
from context_replay.oracle import evaluate_fixed_policy, solve_true_model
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
    pools.update_after_episode(
        EpisodeObservation(
            int(rng.integers(1, HORIZON + 1)),
            decode_state(int(rng.integers(count)), pools.layout.c_max),
            Action(int(rng.integers(len(Action)))),
            Disturbance(int(rng.integers(len(Disturbance)))),
        )
        for _ in range(observations)
    )


@pytest.mark.parametrize(
    ("c_max", "tier", "seed"),
    [(4, Tier.EXACT, 101), (20, Tier.SMOOTH, 102)],
)
def test_closure_evaluation_matches_dense_true_law_evaluation(
    c_max: int,
    tier: Tier,
    seed: int,
) -> None:
    rng = np.random.default_rng(seed)
    count = state_count(c_max)
    actions = np.zeros((HORIZON + 1, count), dtype=np.int8)
    actions[1:] = rng.integers(len(Action), size=(HORIZON, count))
    policy = DenseEpisodePolicy(c_max, actions)
    evaluator = TruePolicyEvaluator(policy, tier)
    dense_values = evaluate_fixed_policy(actions, c_max, tier)

    queried = [0, count // 3, count // 2, count - 1]
    for state_id in queried:
        assert evaluator.initial_value(state_id) == pytest.approx(
            dense_values[1, state_id],
            rel=0.0,
            abs=1e-12,
        )
    assert evaluator.work.value_rows == sum(evaluator.work.value_rows_by_stage)
    assert evaluator.work.value_rows <= HORIZON * count


def test_episode_pseudo_regret_is_exact_oracle_value_difference() -> None:
    oracle = solve_true_model(4, Tier.EXACT)
    optimal_policy = DenseEpisodePolicy(4, oracle.policy)
    initial = LiveState(11, 3, 2)
    result = evaluate_episode_pseudo_regret(oracle, optimal_policy, initial)

    assert result.optimal_value == oracle.values[1, result.initial_state_id]
    assert result.policy_value == pytest.approx(result.optimal_value, abs=1e-12)
    assert result.pseudo_regret == pytest.approx(0.0, abs=1e-12)
    assert result.pseudo_regret == pytest.approx(
        result.optimal_value - result.policy_value,
        rel=0.0,
        abs=0.0,
    )


def test_evaluation_value_cache_is_separate_and_reused() -> None:
    oracle = solve_true_model(4, Tier.SMOOTH)
    policy = DenseEpisodePolicy(4, oracle.policy)
    evaluator = TruePolicyEvaluator(policy, Tier.SMOOTH)
    state = LiveState(7, 13, 1)

    first = evaluator.initial_value(state)
    work_after_first = evaluator.work
    second = evaluator.initial_value(state)
    assert second == first
    assert evaluator.work.value_rows == work_after_first.value_rows
    assert evaluator.work.value_cache_hits == work_after_first.value_cache_hits + 1
    with pytest.raises(TypeError):
        evaluator.cached_values[(1, 0)] = 0.0  # type: ignore[index]


def test_lazy_policy_evaluation_does_not_mutate_any_learning_state() -> None:
    rng = np.random.default_rng(105)
    layout = build_pool_layout(PoolingMode.CONTEXT_REPLAY, 4, Tier.EXACT)
    pools = EmpiricalPools(layout)
    _random_history(pools, rng, 600)
    snapshot = pools.snapshot()
    config = make_fresh_planner_config(layout, 1000)
    model = build_dense_known_model(4)
    learner = LazyRecursivePlanner(config, snapshot, model)
    learner.refresh(3, LiveState(4, 9, 1))

    pool_visits = pools.visit_counts.copy()
    pool_categories = pools.category_counts.copy()
    snapshot_visits = snapshot.visit_counts.copy()
    snapshot_categories = snapshot.category_counts.copy()
    snapshot_laws = snapshot.empirical_laws.copy()
    learner_work = learner.work
    learner_refresh_counts = dict(learner.refresh_counts)
    learner_rows = {
        key: (row.action, row.value, row.q_values.copy())
        for key, row in learner.cached_rows.items()
    }

    evaluation_policy = LazyEpisodePolicy(learner)
    evaluator = TruePolicyEvaluator(evaluation_policy, Tier.EXACT, model)
    result = evaluator.evaluate_episode(
        solve_true_model(4, Tier.EXACT),
        LiveState(11, 3, 2),
    )
    fresh = plan_fresh_with_model(config, snapshot, model)
    dense_values = evaluate_fixed_policy(fresh.policy, 4, Tier.EXACT)

    assert result.policy_value == pytest.approx(
        dense_values[1, result.initial_state_id],
        rel=0.0,
        abs=1e-12,
    )
    assert result.work.policy_rows > 0
    assert evaluation_policy.work.refreshed_rows == result.work.policy_rows
    assert learner.work == learner_work
    assert dict(learner.refresh_counts) == learner_refresh_counts
    assert set(learner.cached_rows) == set(learner_rows)
    for key, row in learner.cached_rows.items():
        action, value, q_values = learner_rows[key]
        assert row.action is action
        assert row.value == value
        assert np.array_equal(row.q_values, q_values)
    assert np.array_equal(pools.visit_counts, pool_visits)
    assert np.array_equal(pools.category_counts, pool_categories)
    assert np.array_equal(snapshot.visit_counts, snapshot_visits)
    assert np.array_equal(snapshot.category_counts, snapshot_categories)
    assert np.array_equal(snapshot.empirical_laws, snapshot_laws)


def test_dense_policy_snapshot_is_read_only_and_row_zero_is_never_executed() -> None:
    count = state_count(4)
    actions = np.zeros((HORIZON + 1, count), dtype=np.int8)
    actions[1:] = int(Action.FULL)
    policy = DenseEpisodePolicy(4, actions)
    actions[1:] = int(Action.LOW)

    assert policy.action(1, 0) is Action.FULL
    assert not policy.actions.flags.writeable
    with pytest.raises(ValueError, match="stage"):
        policy.action(0, 0)
    with pytest.raises(ValueError, match="stage"):
        TruePolicyEvaluator(policy, Tier.EXACT).value(HORIZON + 1, 0)
