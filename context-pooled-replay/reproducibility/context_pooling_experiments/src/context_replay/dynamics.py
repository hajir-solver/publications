"""Known replay transition and reward."""

from __future__ import annotations

import math

from context_replay.config import (
    CONTROL_AUTHORITY,
    GROWTH_BASE,
    GROWTH_WIDTH,
    N_WIDTHS,
    POWER_PENALTY,
    STAKE_WEIGHT,
    SUPPRESSION_WIDTH_CM,
)
from context_replay.encodings import (
    FAILURE,
    Action,
    Disturbance,
    FailureState,
    LiveState,
    State,
    validate_live_state,
)
from context_replay.features import (
    normalized_radial,
    normalized_stake,
    normalized_width,
    width_cm,
)


def growth(width: int, radial: int) -> float:
    """Return the pinned normalized island-growth coefficient."""
    x = normalized_width(width)
    r = normalized_radial(radial)
    return GROWTH_BASE * (1.0 + 0.18 * math.sin(2.0 * math.pi * r)) + GROWTH_WIDTH * x * (
        1.0 + 0.12 * math.cos(2.0 * math.pi * r)
    )


def control_authority(width: int, radial: int) -> float:
    """Return the pinned normalized control-authority coefficient."""
    x = normalized_width(width)
    r = normalized_radial(radial)
    return CONTROL_AUTHORITY * (0.3 + 0.7 * x) * (
        1.0 + 0.12 * math.sin(2.0 * math.pi * r + 0.8)
    )


def unquantized_successor(
    state: LiveState,
    action: Action,
    disturbance: Disturbance,
    c_max: int,
) -> float:
    """Return the normalized successor before failure, clipping, and projection."""
    validate_live_state(state, c_max)
    return (
        normalized_width(state.width)
        + growth(state.width, state.radial)
        - action.power * control_authority(state.width, state.radial) * disturbance.effectiveness
    )


def project_width(normalized: float) -> int:
    """Project to the nearest grid point, sending exact half ties downward."""
    clipped = min(1.0, max(0.0, normalized))
    return int(math.ceil(clipped * (N_WIDTHS - 1) - 0.5))


def transition(
    state: State,
    action: Action,
    disturbance: Disturbance,
    c_max: int,
) -> State:
    """Apply the known replay map."""
    if isinstance(state, FailureState):
        return FAILURE
    raw = unquantized_successor(state, action, disturbance, c_max)
    if raw >= 1.0:
        return FAILURE
    return LiveState(project_width(raw), state.radial, state.stake)


def reward(state: State, action: Action, c_max: int) -> float:
    """Return the known stage reward."""
    if isinstance(state, FailureState):
        return 0.0
    validate_live_state(state, c_max)
    x = normalized_width(state.width)
    physical = (1.0 - STAKE_WEIGHT) * (
        1.0 - (x**2 + POWER_PENALTY * action.power**2) / (1.0 + POWER_PENALTY)
    )
    return physical + STAKE_WEIGHT * normalized_stake(state.stake, c_max)


def is_suppressed(state: State) -> bool:
    """Return whether a live width is strictly below the 2 cm threshold."""
    return isinstance(state, LiveState) and width_cm(state.width) < SUPPRESSION_WIDTH_CM
