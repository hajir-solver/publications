"""Initial-state schedules and common-random-number streams."""

from __future__ import annotations

import numpy as np

from context_replay.config import (
    COMMON_SCHEDULE_SEED,
    HORIZON,
    INITIAL_WIDTHS_CM,
    N_RADIAL,
    W_MAX_CM,
)
from context_replay.encodings import LiveState


def initial_physical_cycle() -> np.ndarray:
    """Return the fixed seed-0 permutation of the 96 physical initial states."""
    width_indices = [round(width / W_MAX_CM * 24) for width in INITIAL_WIDTHS_CM]
    support = np.array(
        [(width, radial) for width in width_indices for radial in range(N_RADIAL)],
        dtype=np.int16,
    )
    rng = np.random.default_rng(COMMON_SCHEDULE_SEED)
    cycle = support[rng.permutation(len(support))]
    cycle.setflags(write=False)
    return cycle


def stake_uniforms(episodes: int) -> np.ndarray:
    """Return the separate fixed seed-0 latent stake sequence."""
    _validate_episodes(episodes)
    rng = np.random.default_rng(COMMON_SCHEDULE_SEED)
    uniforms = rng.random(episodes)
    uniforms.setflags(write=False)
    return uniforms


def initial_states(episodes: int, c_max: int) -> tuple[LiveState, ...]:
    """Return the common initial-state schedule at stake resolution ``c_max``."""
    _validate_episodes(episodes)
    if c_max < 0:
        raise ValueError("c_max must be nonnegative")
    cycle = initial_physical_cycle()
    stakes = np.minimum(c_max, np.floor((c_max + 1) * stake_uniforms(episodes))).astype(int)
    return tuple(
        LiveState(
            int(cycle[episode % len(cycle), 0]),
            int(cycle[episode % len(cycle), 1]),
            int(stakes[episode]),
        )
        for episode in range(episodes)
    )


def disturbance_uniforms(seed: int, episodes: int, horizon: int = HORIZON) -> np.ndarray:
    """Pre-generate the common disturbance uniforms for one learning seed."""
    if seed < 1:
        raise ValueError("learning seeds must be positive; seed 0 is reserved")
    _validate_episodes(episodes)
    if horizon < 1:
        raise ValueError("horizon must be positive")
    rng = np.random.default_rng(seed)
    uniforms = rng.random((episodes, horizon))
    uniforms.setflags(write=False)
    return uniforms


def _validate_episodes(episodes: int) -> None:
    if episodes < 0:
        raise ValueError("episodes must be nonnegative")
