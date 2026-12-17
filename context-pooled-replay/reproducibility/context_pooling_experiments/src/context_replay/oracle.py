"""Dense true-model dynamic programming and fixed-policy evaluation."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from context_replay.config import EXACT_CONTEXT_RESOLUTION, HORIZON, N_RADIAL, N_WIDTHS
from context_replay.contexts import build_context_map
from context_replay.dense import DenseKnownModel, build_dense_known_model, build_dense_true_model
from context_replay.dynamics import reward, transition
from context_replay.encodings import (
    FAILURE,
    Action,
    Disturbance,
    FailureState,
    LiveState,
    encode_state,
    state_count,
)
from context_replay.laws import Tier, disturbance_law


@dataclass(frozen=True, slots=True)
class OracleSolution:
    """Exact optimal values and a deterministic optimal policy."""

    c_max: int
    tier: Tier
    values: np.ndarray
    policy: np.ndarray


@dataclass(frozen=True, slots=True)
class _DenseTrueModel:
    rewards: np.ndarray
    laws: np.ndarray
    successors: np.ndarray


def greedy_action(q_values: np.ndarray) -> Action:
    """Select the first maximum in the pinned action order."""
    row = np.asarray(q_values, dtype=np.float64)
    if row.shape != (len(Action),):
        raise ValueError(f"q_values must have shape ({len(Action)},)")
    if not np.all(np.isfinite(row)):
        raise ValueError("q_values must be finite")
    return Action(int(np.argmax(row)))


def solve_true_model(
    c_max: int,
    tier: Tier,
    model: DenseKnownModel | None = None,
    laws: np.ndarray | None = None,
) -> OracleSolution:
    """Solve the finite benchmark exactly under its true disturbance law."""
    resolved_tier = _validate_tier(tier)
    if model is None and laws is None:
        legacy = _build_dense_true_model(c_max, resolved_tier)
        rewards = legacy.rewards
        true_laws = legacy.laws
        successors = legacy.successors
    else:
        known = model or build_dense_known_model(c_max)
        if known.c_max != c_max:
            raise ValueError("known model and c_max must agree")
        rewards = known.rewards
        successors = known.successors
        true_laws = (
            build_dense_true_model(c_max, resolved_tier, known).laws
            if laws is None
            else _validate_laws(laws, c_max)
        )
    count = state_count(c_max)
    values = np.zeros((HORIZON + 2, count), dtype=np.float64)
    policy = np.zeros((HORIZON + 1, count), dtype=np.int8)

    for stage in range(HORIZON, 0, -1):
        continuation = values[stage + 1, successors]
        q_values = rewards + np.sum(true_laws[:, None, :] * continuation, axis=2)
        policy[stage] = np.argmax(q_values, axis=1)
        values[stage] = np.max(q_values, axis=1)

    values.setflags(write=False)
    policy.setflags(write=False)
    return OracleSolution(c_max, resolved_tier, values, policy)


def evaluate_fixed_policy(policy: np.ndarray, c_max: int, tier: Tier) -> np.ndarray:
    """Evaluate a provided deterministic nonstationary policy under the true law."""
    resolved_tier = _validate_tier(tier)
    count = state_count(c_max)
    actions = np.asarray(policy)
    expected_shape = (HORIZON + 1, count)
    if actions.shape != expected_shape:
        raise ValueError(f"policy must have shape {expected_shape}")
    if not np.issubdtype(actions.dtype, np.integer) or np.issubdtype(actions.dtype, np.bool_):
        raise ValueError("policy entries must have an integer dtype")
    executed_actions = actions[1:]
    if np.any(executed_actions < 0) or np.any(executed_actions >= len(Action)):
        raise ValueError(f"policy action indices must be in [0, {len(Action) - 1}]")

    model = _build_dense_true_model(c_max, resolved_tier)
    values = np.zeros((HORIZON + 2, count), dtype=np.float64)
    state_indices = np.arange(count)
    for stage in range(HORIZON, 0, -1):
        selected = actions[stage].astype(np.intp, copy=False)
        selected_rewards = model.rewards[state_indices, selected]
        selected_successors = model.successors[state_indices, selected]
        continuation = values[stage + 1, selected_successors]
        values[stage] = selected_rewards + np.sum(model.laws * continuation, axis=1)

    values.setflags(write=False)
    return values


def _build_dense_true_model(c_max: int, tier: Tier) -> _DenseTrueModel:
    count = state_count(c_max)
    rewards = np.zeros((count, len(Action)), dtype=np.float64)
    laws = np.zeros((count, len(Disturbance)), dtype=np.float64)
    successors = np.empty((count, len(Action), len(Disturbance)), dtype=np.int32)
    failure_id = encode_state(FAILURE, c_max)
    context_map = build_context_map(EXACT_CONTEXT_RESOLUTION) if tier is Tier.EXACT else None

    for width in range(N_WIDTHS):
        for radial in range(N_RADIAL):
            base_state = LiveState(width, radial, 0)
            physical_law = disturbance_law(base_state, c_max, tier, context_map)
            next_widths = np.empty((len(Action), len(Disturbance)), dtype=np.int16)
            for action in Action:
                for disturbance in Disturbance:
                    successor = transition(base_state, action, disturbance, c_max)
                    next_widths[int(action), int(disturbance)] = (
                        -1 if isinstance(successor, FailureState) else successor.width
                    )

            for stake in range(c_max + 1):
                state = LiveState(width, radial, stake)
                state_id = encode_state(state, c_max)
                laws[state_id] = physical_law
                for action in Action:
                    rewards[state_id, int(action)] = reward(state, action, c_max)
                    for disturbance in Disturbance:
                        next_width = next_widths[int(action), int(disturbance)]
                        successors[state_id, int(action), int(disturbance)] = (
                            failure_id
                            if next_width < 0
                            else encode_state(LiveState(int(next_width), radial, stake), c_max)
                        )

    laws[failure_id] = disturbance_law(FAILURE, c_max, tier, context_map)
    successors[failure_id] = failure_id
    rewards.setflags(write=False)
    laws.setflags(write=False)
    successors.setflags(write=False)
    return _DenseTrueModel(rewards, laws, successors)


def _validate_tier(tier: Tier) -> Tier:
    if not isinstance(tier, Tier):
        raise ValueError("tier must be Tier.EXACT or Tier.SMOOTH")
    return tier


def _validate_laws(laws: np.ndarray, c_max: int) -> np.ndarray:
    resolved = np.asarray(laws, dtype=np.float64)
    if resolved.shape != (state_count(c_max), len(Disturbance)):
        raise ValueError("true-law table has an incompatible shape")
    if np.any(resolved < 0.0) or not np.allclose(
        resolved.sum(axis=1),
        1.0,
        rtol=0.0,
        atol=1e-12,
    ):
        raise ValueError("true-law table must contain probability vectors")
    return resolved
