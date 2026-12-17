"""Finite state, action, and disturbance encodings."""

from __future__ import annotations

from dataclasses import dataclass
from enum import IntEnum

from context_replay.config import (
    ACTION_VALUES,
    DISTURBANCE_EFFECTIVENESS,
    N_RADIAL,
    N_WIDTHS,
)


class Action(IntEnum):
    """Action indices in the pinned deterministic tie-breaking order."""

    MEDIUM = 0
    LOW = 1
    FULL = 2

    @property
    def power(self) -> float:
        return float(ACTION_VALUES[int(self)])


class Disturbance(IntEnum):
    """Observed disturbance categories in the pinned CDF order."""

    ALIGNED = 0
    MODERATELY_MISALIGNED = 1
    SEVERELY_MISALIGNED = 2

    @property
    def effectiveness(self) -> float:
        return float(DISTURBANCE_EFFECTIVENESS[int(self)])


@dataclass(frozen=True, slots=True)
class LiveState:
    """A live finite state."""

    width: int
    radial: int
    stake: int


@dataclass(frozen=True, slots=True)
class FailureState:
    """The unique absorbing failure state."""


FAILURE = FailureState()
type State = LiveState | FailureState


def state_count(c_max: int) -> int:
    """Return the number of live states plus the failure state."""
    _validate_c_max(c_max)
    return N_WIDTHS * N_RADIAL * (c_max + 1) + 1


def validate_live_state(state: LiveState, c_max: int) -> None:
    """Raise ``ValueError`` unless ``state`` belongs to the C-resolution space."""
    _validate_c_max(c_max)
    if not 0 <= state.width < N_WIDTHS:
        raise ValueError(f"width must be in [0, {N_WIDTHS - 1}]")
    if not 0 <= state.radial < N_RADIAL:
        raise ValueError(f"radial must be in [0, {N_RADIAL - 1}]")
    if not 0 <= state.stake <= c_max:
        raise ValueError(f"stake must be in [0, {c_max}]")


def encode_state(state: State, c_max: int) -> int:
    """Encode a state, placing failure after all lexicographic live states."""
    if state is FAILURE or isinstance(state, FailureState):
        return state_count(c_max) - 1
    validate_live_state(state, c_max)
    return (state.width * N_RADIAL + state.radial) * (c_max + 1) + state.stake


def decode_state(state_id: int, c_max: int) -> State:
    """Invert :func:`encode_state`."""
    count = state_count(c_max)
    if not 0 <= state_id < count:
        raise ValueError(f"state_id must be in [0, {count - 1}]")
    if state_id == count - 1:
        return FAILURE
    physical, stake = divmod(state_id, c_max + 1)
    width, radial = divmod(physical, N_RADIAL)
    return LiveState(width, radial, stake)


def _validate_c_max(c_max: int) -> None:
    if not isinstance(c_max, int) or isinstance(c_max, bool) or c_max < 0:
        raise ValueError("c_max must be a nonnegative integer")
