"""Physical coordinates and the pinned nonlinear feature map."""

from __future__ import annotations

import math

from context_replay.config import N_RADIAL, N_WIDTHS, W_MAX_CM
from context_replay.encodings import LiveState, validate_live_state


def normalized_width(width: int) -> float:
    """Map a width index to ``[0, 1]``."""
    if not 0 <= width < N_WIDTHS:
        raise ValueError(f"width must be in [0, {N_WIDTHS - 1}]")
    return width / (N_WIDTHS - 1)


def width_cm(width: int) -> float:
    """Map a width index to centimeters."""
    return W_MAX_CM * normalized_width(width)


def normalized_radial(radial: int) -> float:
    """Map a radial index to ``[0, 1]``."""
    if not 0 <= radial < N_RADIAL:
        raise ValueError(f"radial must be in [0, {N_RADIAL - 1}]")
    return radial / (N_RADIAL - 1)


def normalized_stake(stake: int, c_max: int) -> float:
    """Return the midpoint-normalized mission stake."""
    validate_live_state(LiveState(0, 0, stake), c_max)
    return (stake + 0.5) / (c_max + 1)


def feature_map(state: LiveState, c_max: int) -> tuple[float, float]:
    """Return the supplied two-dimensional feature map for a live state."""
    validate_live_state(state, c_max)
    x = normalized_width(state.width)
    r = normalized_radial(state.radial)
    phi1 = r
    phi2 = min(1.0, max(0.0, 0.5 + 0.4 * math.cos(2.0 * math.pi * r) + 0.8 * (x - 0.5)))
    return phi1, phi2


def alignment_scores(phi1: float, phi2: float) -> tuple[float, float]:
    """Return the two nonparallel alignment scores."""
    return 0.25 * phi1 + 0.75 * phi2, 0.75 * phi1 + 0.25 * phi2
