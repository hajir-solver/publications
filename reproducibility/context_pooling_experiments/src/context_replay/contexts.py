"""Surjective nonlinear context maps."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from context_replay.config import N_RADIAL, N_WIDTHS
from context_replay.encodings import FailureState, LiveState, State, validate_live_state
from context_replay.features import feature_map


@dataclass(frozen=True, slots=True)
class ContextMap:
    """A lexicographically reindexed occupied-cell context map."""

    resolution: int
    physical_labels: np.ndarray
    occupied_cells: np.ndarray

    @property
    def failure_label(self) -> int:
        return len(self.occupied_cells)

    @property
    def context_count(self) -> int:
        return self.failure_label + 1

    @property
    def cell_centers(self) -> np.ndarray:
        return (self.occupied_cells.astype(np.float64) + 0.5) / self.resolution

    def label(self, state: State, c_max: int) -> int:
        """Return the contiguous context label for ``state``."""
        if isinstance(state, FailureState):
            return self.failure_label
        validate_live_state(state, c_max)
        return int(self.physical_labels[state.width, state.radial])


def quantize_feature(value: float, resolution: int) -> int:
    """Apply the pinned feature quantizer."""
    if resolution < 1:
        raise ValueError("resolution must be positive")
    if not 0.0 <= value <= 1.0:
        raise ValueError("feature value must lie in [0, 1]")
    return min(resolution - 1, int(np.floor(resolution * value)))


def build_context_map(resolution: int) -> ContextMap:
    """Build the surjective context map over all physical states."""
    if resolution < 1:
        raise ValueError("resolution must be positive")
    pairs = np.empty((N_WIDTHS * N_RADIAL, 2), dtype=np.int16)
    index = 0
    for width in range(N_WIDTHS):
        for radial in range(N_RADIAL):
            phi1, phi2 = feature_map(LiveState(width, radial, 0), 0)
            pairs[index] = (
                quantize_feature(phi1, resolution),
                quantize_feature(phi2, resolution),
            )
            index += 1
    occupied, inverse = np.unique(pairs, axis=0, return_inverse=True)
    labels = inverse.reshape(N_WIDTHS, N_RADIAL)
    labels.setflags(write=False)
    occupied.setflags(write=False)
    return ContextMap(resolution, labels, occupied)
