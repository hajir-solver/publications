"""Checks against literal UCBVI-CH backups and the benchmark adapter."""

from __future__ import annotations

import json

import numpy as np
import pytest

from context_replay.config import HORIZON
from context_replay.experiment import ExperimentArm, ExperimentConfig, OutputMode
from context_replay.laws import Tier
from context_replay.rebuttal_ucbvi import UCBVIPlanner, run_ucbvi_job


def _literal_backup(rewards, history, previous, horizon, numerator):
    """Small dense, loop-based transcription independent of sparse implementation."""
    states, actions = rewards.shape
    counts = np.zeros((states, actions, states))
    for state, action, successor in history:
        counts[state, action, successor] += 1
    result = previous.copy()
    values = np.zeros((horizon + 2, states))
    for stage in range(horizon, 0, -1):
        for state in range(states):
            for action in range(actions):
                visits = counts[state, action].sum()
                if visits == 0:
                    result[stage, state, action] = horizon
                else:
                    expected = sum(
                        counts[state, action, successor] * values[stage + 1, successor]
                        for successor in range(states)
                    ) / visits
                    result[stage, state, action] = min(
                        previous[stage, state, action], horizon,
                        rewards[state, action] + expected + numerator / np.sqrt(visits),
                    )
            values[stage, state] = max(result[stage, state])
    return result, values


def test_published_bonus_global_cap_and_known_rewards() -> None:
    rewards = np.array([[0.1, 0.8], [0.2, 0.4]])
    planner = UCBVIPlanner(rewards, horizon=3, episodes=10, confidence_p=0.2)
    expected_log = np.log(5 * 2 * 2 * 30 / 0.2)
    assert planner.log_factor == pytest.approx(expected_log)
    assert planner.bonus_numerator == pytest.approx(7 * 3 * expected_log)
    plan = planner.plan()
    np.testing.assert_array_equal(plan.q_values[1:], 3.0)
    np.testing.assert_array_equal(plan.actions[1:], 0)
    np.testing.assert_array_equal(plan.values[-1], 0)
    # Knowledge of immediate rewards does not override canonical unseen optimism.
    assert plan.q_values[3, 0, 1] == 3.0


def test_sparse_updates_match_literal_algorithm_over_repeated_episodes() -> None:
    rng = np.random.default_rng(1001)
    rewards = rng.random((12, 2))
    planner = UCBVIPlanner(rewards, horizon=4, episodes=100, bonus_scale=0.001)
    initial = planner.plan()
    previous = initial.q_values.copy()
    history = []
    for _ in range(4):
        batch = [(int(rng.integers(12)), int(rng.integers(2)), int(rng.integers(12)))
                 for _ in range(120)]
        history.extend(batch)
        planner.update(batch)
        expected_q, expected_v = _literal_backup(
            rewards, history, previous, 4, planner.bonus_numerator,
        )
        plan = planner.plan()
        np.testing.assert_allclose(plan.q_values, expected_q, rtol=0, atol=1e-12)
        np.testing.assert_allclose(plan.values, expected_v, rtol=0, atol=1e-12)
        np.testing.assert_array_equal(plan.actions[1:], np.argmax(expected_q[1:], axis=2))
        assert np.all(plan.q_values <= previous)
        previous = plan.q_values.copy()
    # Exercise sparse-storage growth without assuming three successors.
    assert planner.observed_transition_count > 64
    assert planner.observed_transition_count == len(set(history))
    assert planner.visit_counts.sum() == len(history)
    np.testing.assert_array_equal(initial.q_values[1:], 4.0)


def test_monotonicity_prevents_increase_after_model_changes() -> None:
    planner = UCBVIPlanner(np.array([[0.0], [0.0], [1.0]]),
                          horizon=2, episodes=100, bonus_scale=0.0)
    planner.update([(0, 0, 1), (1, 0, 1), (2, 0, 2)])
    first = planner.plan()
    assert first.q_values[1, 0, 0] == 0
    planner.update([(0, 0, 2)] * 20)
    second = planner.plan()
    assert second.q_values[1, 0, 0] == 0  # Empirical continuation alone increased.
    np.testing.assert_array_equal(first.q_values, second.q_values)


def test_updates_pool_stages_and_do_not_create_counterfactual_observations() -> None:
    planner = UCBVIPlanner(np.zeros((3, 2)), horizon=3, episodes=2, bonus_scale=0)
    # These three occurrences can be at three different stages of one episode.
    planner.update([(0, 0, 1), (0, 0, 2), (0, 0, 1)])
    assert planner.count(0, 0) == 3
    assert planner.count(0, 1) == 0
    assert planner.visit_counts.sum() == 3
    plan = planner.plan()
    assert plan.q_values[3, 0, 0] == 0
    assert plan.q_values[3, 0, 1] == 3
    with pytest.raises(ValueError):
        plan.q_values[1, 0, 0] = 1
    with pytest.raises(ValueError):
        planner.visit_counts[0, 0] = 99


def test_train_freezes_episode_policy_and_updates_only_after_rollout() -> None:
    planner = UCBVIPlanner(np.array([[0.1, 0.2]]), horizon=2, episodes=2, bonus_scale=0)
    seen = []

    def rollout(plan, episode):
        seen.append((episode, planner.count(0, 0), plan.actions.copy()))
        yield (0, 0, 0)
        assert planner.count(0, 0) == episode * 2
        yield (0, 0, 0)

    snapshots = list(planner.train(rollout))
    assert [item[:2] for item in seen] == [(0, 0), (1, 2)]
    assert planner.count(0, 0) == 4
    np.testing.assert_array_equal(snapshots[0].q_values[1:], 2)
    assert snapshots[1].actions[2, 0] == 1


def test_invalid_updates_do_not_partially_mutate_counts() -> None:
    planner = UCBVIPlanner(np.zeros((2, 2)), episodes=1)
    with pytest.raises(ValueError, match="successor"):
        planner.update([(0, 0, 1), (1, 1, 2)])
    assert planner.visit_counts.sum() == 0
    assert planner.observed_transition_count == 0
    with pytest.raises(ValueError, match="finite"):
        UCBVIPlanner(np.zeros((2, 2)), episodes=1, bonus_scale=float("nan"))
    with pytest.raises(ValueError, match="rewards"):
        UCBVIPlanner(np.array([[1.1]]), episodes=1)


def test_bounded_benchmark_job_is_reproducible_and_json_serializable() -> None:
    config = ExperimentConfig(
        name="ucbvi_unit_test", tier=Tier.EXACT, episodes=2, seed=201,
        confidence_p=0.05, c_max=0, resolution=4,
        arms=(ExperimentArm.NONLINEAR_CONTEXT_REPLAY,),
        output_mode=OutputMode.COMPACT, statistical_bonus_scale=0.001,
    )
    first = run_ucbvi_job(config)
    second = run_ucbvi_job(config)
    json.dumps(first, allow_nan=False)
    arm = first["arms"][0]
    assert first["resolved"]["arms"] == ["ucbvi_ch"]
    assert arm["summary"]["physical_visits"] == 2 * HORIZON
    assert arm["confidence"]["counts"].startswith("stationary")
    assert arm["confidence"]["bonus_formula"] == "c * 7 * H * log(5*S*A*T/p) / sqrt(N(s,a))"
    assert first["metadata"]["validation"]["checks"]["finite_pseudo_regret"]
    for left, right in zip(arm["episodes"], second["arms"][0]["episodes"], strict=True):
        assert left["trajectory_digest"] == right["trajectory_digest"]
        assert left["pseudo_regret"] == right["pseudo_regret"]
        assert left["pseudo_regret"] == pytest.approx(left["optimal_value"] - left["policy_value"])
        assert left["pseudo_regret"] >= -1e-12
        assert 0 <= left["expected_failure_probability"] <= 1 + 1e-12
        assert 0 <= left["expected_squared_power"] <= left["expected_live_steps"] + 1e-12
        assert 0 <= left["expected_live_steps"] <= HORIZON + 1e-12
        assert left["expected_failure_probability"] == right["expected_failure_probability"]
    # All unseen actions tie initially; the pinned medium-power action is 0.5.
    first_episode = arm["episodes"][0]
    assert first_episode["expected_squared_power"] == pytest.approx(
        0.25 * first_episode["expected_live_steps"]
    )
    assert arm["summary"]["final_cumulative_pseudo_regret"] == pytest.approx(
        sum(episode["pseudo_regret"] for episode in arm["episodes"])
    )
