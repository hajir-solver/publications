"""Immutable dense tables for the benchmark's known mechanics."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from context_replay.config import EXACT_CONTEXT_RESOLUTION
from context_replay.contexts import build_context_map
from context_replay.dynamics import reward, transition
from context_replay.encodings import (
    Action,
    Disturbance,
    FailureState,
    LiveState,
    decode_state,
    encode_state,
    state_count,
)
from context_replay.laws import Tier, disturbance_law, exact_context_laws


@dataclass(frozen=True, slots=True)
class DenseKnownModel:
    """Known rewards and replay successors in dense state-ID order."""

    c_max: int
    rewards: np.ndarray
    successors: np.ndarray


@dataclass(frozen=True, slots=True)
class DenseTrueModel:
    """One run's shared immutable known mechanics and true laws."""

    known: DenseKnownModel
    tier: Tier
    laws: np.ndarray


def build_dense_known_model(c_max: int) -> DenseKnownModel:
    """Build read-only reward and successor tables."""
    count = state_count(c_max)
    rewards = np.empty((count, len(Action)), dtype=np.float64)
    successors = np.empty((count, len(Action), len(Disturbance)), dtype=np.int32)
    for state_id in range(count):
        state = decode_state(state_id, c_max)
        for action in Action:
            rewards[state_id, int(action)] = reward(state, action, c_max)
            for disturbance in Disturbance:
                successors[state_id, int(action), int(disturbance)] = encode_state(
                    transition(state, action, disturbance, c_max),
                    c_max,
                )
    rewards.setflags(write=False)
    successors.setflags(write=False)
    return DenseKnownModel(c_max, rewards, successors)


def build_dense_true_model(
    c_max: int,
    tier: Tier,
    known: DenseKnownModel | None = None,
) -> DenseTrueModel:
    """Build shared read-only mechanics and true disturbance laws."""
    if not isinstance(tier, Tier):
        raise ValueError("tier must be Tier.EXACT or Tier.SMOOTH")
    resolved_known = known or build_dense_known_model(c_max)
    if resolved_known.c_max != c_max:
        raise ValueError("known model and c_max must agree")

    laws = np.empty((state_count(c_max), len(Disturbance)), dtype=np.float64)
    context_map = build_context_map(EXACT_CONTEXT_RESOLUTION) if tier is Tier.EXACT else None
    context_laws = exact_context_laws(context_map) if context_map is not None else None
    physical_laws: dict[tuple[int, int], np.ndarray] = {}
    for state_id in range(state_count(c_max)):
        state = decode_state(state_id, c_max)
        if isinstance(state, FailureState):
            laws[state_id] = (1.0, 0.0, 0.0)
            continue
        assert isinstance(state, LiveState)
        key = (state.width, state.radial)
        law = physical_laws.get(key)
        if law is None:
            if context_laws is not None:
                assert context_map is not None
                law = context_laws[context_map.label(state, c_max)]
            else:
                law = disturbance_law(state, c_max, tier)
            physical_laws[key] = law
        laws[state_id] = law
    laws.setflags(write=False)
    return DenseTrueModel(resolved_known, tier, laws)
