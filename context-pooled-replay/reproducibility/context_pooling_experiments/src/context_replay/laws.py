"""Pinned exact- and smooth-tier disturbance laws."""

from __future__ import annotations

from enum import StrEnum

import numpy as np

from context_replay.config import EXACT_CONTEXT_RESOLUTION, LAW_LIPSCHITZ_CONSTANT
from context_replay.contexts import ContextMap, build_context_map
from context_replay.encodings import Disturbance, FailureState, State
from context_replay.features import alignment_scores, feature_map


class Tier(StrEnum):
    EXACT = "E"
    SMOOTH = "L"


def sigmoid(value: float) -> float:
    """Return the logistic sigmoid."""
    if value >= 0.0:
        return 1.0 / (1.0 + np.exp(-value))
    exponential = np.exp(value)
    return float(exponential / (1.0 + exponential))


def nested_law(lambda1: float, lambda2: float) -> np.ndarray:
    """Build probabilities in disturbance order ``(0, 1, 2)``."""
    law = np.array(
        [
            (1.0 - lambda2) * (1.0 - lambda1),
            (1.0 - lambda2) * lambda1,
            lambda2,
        ],
        dtype=np.float64,
    )
    law.setflags(write=False)
    return law


def exact_context_laws(context_map: ContextMap | None = None) -> np.ndarray:
    """Return one exact Tier-E law per occupied live context."""
    mapping = context_map or build_context_map(EXACT_CONTEXT_RESOLUTION)
    if mapping.resolution != EXACT_CONTEXT_RESOLUTION:
        raise ValueError("Tier E requires resolution 4")
    laws = []
    for phi1, phi2 in mapping.cell_centers:
        rho1, rho2 = alignment_scores(float(phi1), float(phi2))
        lambda2 = 0.50 * sigmoid((rho2 - 0.50) / 0.05)
        lambda1 = 0.80 * sigmoid((rho1 - 0.50) / 0.07)
        laws.append(nested_law(lambda1, lambda2))
    result = np.asarray(laws)
    result.setflags(write=False)
    return result


def disturbance_law(
    state: State,
    c_max: int,
    tier: Tier,
    context_map: ContextMap | None = None,
) -> np.ndarray:
    """Return the true categorical disturbance law at ``state``."""
    if isinstance(state, FailureState):
        return nested_law(0.0, 0.0)
    if tier is Tier.EXACT:
        mapping = context_map or build_context_map(EXACT_CONTEXT_RESOLUTION)
        return exact_context_laws(mapping)[mapping.label(state, c_max)]
    if tier is Tier.SMOOTH:
        phi1, phi2 = feature_map(state, c_max)
        rho1, rho2 = alignment_scores(phi1, phi2)
        lambda2 = 0.35 * sigmoid((rho2 - 0.65) / 0.50)
        lambda1 = 0.80 * sigmoid((rho1 - 0.50) / 0.50)
        return nested_law(lambda1, lambda2)
    raise ValueError(f"unsupported tier: {tier}")


def context_tolerance(tier: Tier, resolution: int) -> float:
    """Return the supplied context mismatch tolerance."""
    if resolution < 1:
        raise ValueError("resolution must be positive")
    if tier is Tier.EXACT:
        if resolution != EXACT_CONTEXT_RESOLUTION:
            raise ValueError("Tier E requires resolution 4")
        return 0.0
    if tier is Tier.SMOOTH:
        return LAW_LIPSCHITZ_CONSTANT / resolution
    raise ValueError(f"unsupported tier: {tier}")


def sample_disturbance(law: np.ndarray, uniform: float) -> Disturbance:
    """Map a shared uniform through the CDF in fixed category order."""
    probabilities = np.asarray(law, dtype=np.float64)
    if probabilities.shape != (3,):
        raise ValueError("law must have shape (3,)")
    if np.any(probabilities < 0.0) or not np.isclose(probabilities.sum(), 1.0, atol=1e-12):
        raise ValueError("law must be a probability vector")
    if not 0.0 <= uniform < 1.0:
        raise ValueError("uniform must lie in [0, 1)")
    cdf = np.cumsum(probabilities)
    cdf[-1] = 1.0
    return Disturbance(int(np.searchsorted(cdf, uniform, side="right")))
