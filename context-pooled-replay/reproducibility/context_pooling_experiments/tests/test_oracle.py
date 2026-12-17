from __future__ import annotations

import itertools

import numpy as np
import pytest

from context_replay.config import HORIZON, N_RADIAL, N_WIDTHS
from context_replay.dense import build_dense_known_model, build_dense_true_model
from context_replay.dynamics import reward, transition
from context_replay.encodings import (
    FAILURE,
    Action,
    Disturbance,
    LiveState,
    decode_state,
    encode_state,
    state_count,
)
from context_replay.laws import Tier, disturbance_law
from context_replay.oracle import evaluate_fixed_policy, greedy_action, solve_true_model
from docs.benchmark import validate_design_gates as reference


def test_greedy_action_uses_pinned_first_maximum_tie_breaking() -> None:
    assert greedy_action(np.array([1.0, 1.0, 1.0])) is Action.MEDIUM
    assert greedy_action(np.array([2.0, 2.0, 1.0])) is Action.MEDIUM
    assert greedy_action(np.array([1.0, 2.0, 2.0])) is Action.LOW
    assert greedy_action(np.array([1.0, 2.0, 3.0])) is Action.FULL
    with pytest.raises(ValueError):
        greedy_action(np.array([1.0, 2.0]))
    with pytest.raises(ValueError):
        greedy_action(np.array([1.0, np.nan, 2.0]))


@pytest.mark.parametrize("tier", list(Tier))
def test_oracle_shapes_terminal_boundary_failure_and_read_only(tier: Tier) -> None:
    c_max = 4
    solution = solve_true_model(c_max, tier)
    count = state_count(c_max)
    failure_id = encode_state(FAILURE, c_max)
    assert solution.values.shape == (HORIZON + 2, count)
    assert solution.policy.shape == (HORIZON + 1, count)
    assert np.all(solution.values[0] == 0.0)
    assert np.all(solution.values[HORIZON + 1] == 0.0)
    assert np.all(solution.policy[0] == 0)
    assert np.all(solution.values[:, failure_id] == 0.0)
    assert np.all(solution.policy[:, failure_id] == int(Action.MEDIUM))
    assert np.all(np.isfinite(solution.values))
    assert not solution.values.flags.writeable
    assert not solution.policy.flags.writeable
    for stage in range(1, HORIZON + 1):
        assert np.min(solution.values[stage]) >= 0.0
        assert np.max(solution.values[stage]) <= HORIZON - stage + 1 + 1e-12


@pytest.mark.parametrize("tier", list(Tier))
def test_final_stage_matches_hand_computed_rewards(tier: Tier) -> None:
    c_max = 4
    solution = solve_true_model(c_max, tier)
    states = [
        LiveState(0, 0, 0),
        LiveState(7, 11, 4),
        LiveState(22, 3, 2),
        LiveState(24, 23, 4),
    ]
    for state in states:
        state_id = encode_state(state, c_max)
        rewards = np.array([reward(state, action, c_max) for action in Action])
        assert solution.values[HORIZON, state_id] == pytest.approx(np.max(rewards), abs=1e-15)
        assert solution.policy[HORIZON, state_id] == int(Action.LOW)


@pytest.mark.parametrize("tier", list(Tier))
def test_representative_bellman_rows_match_scalar_calculation(tier: Tier) -> None:
    c_max = 4
    solution = solve_true_model(c_max, tier)
    states = [LiveState(4, 0, 0), LiveState(22, 3, 2), LiveState(24, 17, 4)]
    for stage, state in itertools.product((1, 9, 19), states):
        law = disturbance_law(state, c_max, tier)
        q_values = []
        for action in Action:
            continuation = 0.0
            for disturbance in Disturbance:
                successor = transition(state, action, disturbance, c_max)
                continuation += law[int(disturbance)] * solution.values[
                    stage + 1, encode_state(successor, c_max)
                ]
            q_values.append(reward(state, action, c_max) + continuation)
        state_id = encode_state(state, c_max)
        assert solution.values[stage, state_id] == pytest.approx(max(q_values), abs=1e-12)
        assert solution.policy[stage, state_id] == int(greedy_action(np.array(q_values)))


@pytest.mark.parametrize(
    ("tier", "c_max"),
    [(Tier.EXACT, 4), (Tier.EXACT, 20), (Tier.EXACT, 100), (Tier.SMOOTH, 20)],
)
def test_oracle_matches_design_gate_dense_reference(tier: Tier, c_max: int) -> None:
    solution = solve_true_model(c_max, tier)
    laws, _ = reference.alignment_laws(tier.value)
    expected = reference.solve_optimal(c_max, laws)
    actual_values = solution.values[:, :-1].reshape(HORIZON + 2, N_WIDTHS, N_RADIAL, c_max + 1)
    actual_policy = solution.policy[:, :-1].reshape(
        HORIZON + 1, N_WIDTHS, N_RADIAL, c_max + 1
    )
    assert np.allclose(actual_values, expected.value, rtol=0.0, atol=1e-12)
    assert np.array_equal(actual_policy, expected.policy)


@pytest.mark.parametrize("tier", list(Tier))
def test_fixed_policy_final_stage_and_input_immutability(tier: Tier) -> None:
    c_max = 4
    count = state_count(c_max)
    policy = np.full((HORIZON + 1, count), int(Action.FULL), dtype=np.int8)
    original = policy.copy()
    values = evaluate_fixed_policy(policy, c_max, tier)
    assert np.array_equal(policy, original)
    assert not values.flags.writeable
    for state in (LiveState(0, 0, 0), LiveState(22, 3, 4)):
        state_id = encode_state(state, c_max)
        assert values[HORIZON, state_id] == pytest.approx(
            reward(state, Action.FULL, c_max), abs=1e-15
        )
    assert np.all(values[:, encode_state(FAILURE, c_max)] == 0.0)


@pytest.mark.parametrize("tier", list(Tier))
def test_evaluating_optimal_policy_reproduces_optimal_values(tier: Tier) -> None:
    solution = solve_true_model(4, tier)
    evaluated = evaluate_fixed_policy(solution.policy, 4, tier)
    assert np.allclose(evaluated, solution.values, rtol=0.0, atol=1e-12)


@pytest.mark.parametrize("tier", list(Tier))
def test_fixed_policy_matches_design_gate_reference(tier: Tier) -> None:
    c_max = 4
    laws, _ = reference.alignment_laws(tier.value)
    reference_solution = reference.solve_optimal(c_max, laws)
    count = state_count(c_max)
    policy = np.zeros((HORIZON + 1, count), dtype=np.int8)
    policy[:, :-1] = reference_solution.policy.reshape(HORIZON + 1, -1)
    actual = evaluate_fixed_policy(policy, c_max, tier)
    expected = reference.evaluate_policy(c_max, reference_solution.policy, laws)
    actual_live = actual[:, :-1].reshape(HORIZON + 2, N_WIDTHS, N_RADIAL, c_max + 1)
    assert np.allclose(actual_live, expected, rtol=0.0, atol=1e-12)


def test_fixed_policy_validation() -> None:
    count = state_count(4)
    policy = np.zeros((HORIZON + 1, count), dtype=np.int8)
    with pytest.raises(ValueError):
        evaluate_fixed_policy(policy[:-1], 4, Tier.EXACT)
    with pytest.raises(ValueError):
        evaluate_fixed_policy(policy.astype(np.float64), 4, Tier.EXACT)
    invalid = policy.copy()
    invalid[1, 0] = len(Action)
    with pytest.raises(ValueError):
        evaluate_fixed_policy(invalid, 4, Tier.EXACT)
    with pytest.raises(ValueError):
        solve_true_model(4, "E")  # type: ignore[arg-type]


@pytest.mark.parametrize("tier", list(Tier))
def test_shared_true_model_reproduces_laws_values_and_policy(tier: Tier) -> None:
    c_max = 4
    known = build_dense_known_model(c_max)
    shared = build_dense_true_model(c_max, tier, known)
    assert shared.known is known
    assert not shared.laws.flags.writeable
    for state_id in range(state_count(c_max)):
        assert np.array_equal(
            shared.laws[state_id],
            disturbance_law(decode_state(state_id, c_max), c_max, tier),
        )
    legacy = solve_true_model(c_max, tier)
    reused = solve_true_model(c_max, tier, known, shared.laws)
    assert np.allclose(reused.values, legacy.values, rtol=0.0, atol=1e-12)
    assert np.array_equal(reused.policy, legacy.policy)
