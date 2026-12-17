"""Stage-specific empirical disturbance pools and frozen episode snapshots."""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from enum import StrEnum

import numpy as np

from context_replay.config import (
    EXACT_CONTEXT_RESOLUTION,
    HORIZON,
    LAW_LIPSCHITZ_CONSTANT,
    N_RADIAL,
    N_WIDTHS,
)
from context_replay.contexts import ContextMap, build_context_map
from context_replay.encodings import (
    Action,
    Disturbance,
    State,
    encode_state,
    state_count,
)
from context_replay.laws import Tier


class PoolingMode(StrEnum):
    """The four pre-registered empirical pooling structures."""

    CONTEXT_REPLAY = "context_replay"
    PHYSICAL_REPLAY = "physical_replay"
    STATEWISE_REPLAY = "statewise_replay"
    CONTEXT_NO_REPLAY = "context_no_replay"


@dataclass(frozen=True, slots=True)
class PoolLayout:
    """A contiguous within-stage pool labeling."""

    mode: PoolingMode
    c_max: int
    tier: Tier
    resolution: int
    labels: np.ndarray
    pools_per_stage: int
    epsilon: float

    @property
    def total_stage_pools(self) -> int:
        return HORIZON * self.pools_per_stage

    @property
    def signature(self) -> tuple[PoolingMode, int, Tier, int, int]:
        return self.mode, self.c_max, self.tier, self.resolution, self.pools_per_stage

    def pool_id(self, state: State, action: Action) -> int:
        """Return the within-stage pool for a physical visit."""
        if not isinstance(action, Action):
            raise ValueError("action must be an Action")
        return int(self.labels[encode_state(state, self.c_max), int(action)])


@dataclass(frozen=True, slots=True)
class EpisodeObservation:
    """One exactly observed disturbance from a physical trajectory visit."""

    stage: int
    state: State
    action: Action
    disturbance: Disturbance


@dataclass(frozen=True, slots=True)
class FrozenEmpiricalModel:
    """An immutable episode-start copy of empirical sufficient statistics."""

    layout_signature: tuple[PoolingMode, int, Tier, int, int]
    visit_counts: np.ndarray
    category_counts: np.ndarray
    empirical_laws: np.ndarray


class EmpiricalPools:
    """Mutable statistics updated only through complete episode batches."""

    def __init__(self, layout: PoolLayout) -> None:
        self.layout = layout
        shape = (HORIZON + 1, layout.pools_per_stage)
        self.visit_counts = np.zeros(shape, dtype=np.int64)
        self.category_counts = np.zeros((*shape, len(Disturbance)), dtype=np.int64)

    def snapshot(self) -> FrozenEmpiricalModel:
        """Copy the current statistics into a read-only episode model."""
        visits = self.visit_counts.copy()
        categories = self.category_counts.copy()
        laws = np.zeros_like(categories, dtype=np.float64)
        np.divide(
            categories,
            visits[..., None],
            out=laws,
            where=visits[..., None] > 0,
        )
        for array in (visits, categories, laws):
            array.setflags(write=False)
        return FrozenEmpiricalModel(self.layout.signature, visits, categories, laws)

    def update_after_episode(self, observations: Iterable[EpisodeObservation]) -> None:
        """Atomically append exactly observed disturbances after an episode."""
        resolved: list[tuple[int, int, int]] = []
        for observation in tuple(observations):
            if not isinstance(observation, EpisodeObservation):
                raise ValueError("observations must contain EpisodeObservation values")
            if not 1 <= observation.stage <= HORIZON:
                raise ValueError(f"stage must be in [1, {HORIZON}]")
            if not isinstance(observation.action, Action):
                raise ValueError("observation action must be an Action")
            if not isinstance(observation.disturbance, Disturbance):
                raise ValueError("observation disturbance must be a Disturbance")
            pool = self.layout.pool_id(observation.state, observation.action)
            resolved.append((observation.stage, pool, int(observation.disturbance)))

        if not resolved:
            return
        stages, pools, disturbances = (np.asarray(values) for values in zip(*resolved, strict=True))
        np.add.at(self.visit_counts, (stages, pools), 1)
        np.add.at(self.category_counts, (stages, pools, disturbances), 1)


def build_pool_layout(
    mode: PoolingMode,
    c_max: int,
    tier: Tier,
    resolution: int = EXACT_CONTEXT_RESOLUTION,
) -> PoolLayout:
    """Construct one of the four pinned pool granularities."""
    if not isinstance(mode, PoolingMode):
        raise ValueError("mode must be a PoolingMode")
    if not isinstance(tier, Tier):
        raise ValueError("tier must be a Tier")
    count = state_count(c_max)
    if resolution < 1:
        raise ValueError("resolution must be positive")
    if (
        mode in (PoolingMode.CONTEXT_REPLAY, PoolingMode.CONTEXT_NO_REPLAY)
        and tier is Tier.EXACT
        and resolution != EXACT_CONTEXT_RESOLUTION
    ):
        raise ValueError("Tier E context pooling requires resolution 4")

    labels = np.empty((count, len(Action)), dtype=np.int32)
    context_map: ContextMap | None = None
    if mode in (PoolingMode.CONTEXT_REPLAY, PoolingMode.CONTEXT_NO_REPLAY):
        context_map = build_context_map(resolution)
        base_pools = context_map.context_count
        epsilon = 0.0 if tier is Tier.EXACT else LAW_LIPSCHITZ_CONSTANT / resolution
    elif mode is PoolingMode.PHYSICAL_REPLAY:
        base_pools = N_WIDTHS * N_RADIAL + 1
        epsilon = 0.0
    else:
        base_pools = count
        epsilon = 0.0

    for state_id in range(count):
        if mode in (PoolingMode.CONTEXT_REPLAY, PoolingMode.CONTEXT_NO_REPLAY):
            assert context_map is not None
            context = (
                context_map.failure_label
                if state_id == count - 1
                else int(
                    context_map.physical_labels[
                        state_id // ((c_max + 1) * N_RADIAL),
                        (state_id // (c_max + 1)) % N_RADIAL,
                    ]
                )
            )
            for action in Action:
                labels[state_id, int(action)] = (
                    context * len(Action) + int(action)
                    if mode is PoolingMode.CONTEXT_NO_REPLAY
                    else context
                )
        elif mode is PoolingMode.PHYSICAL_REPLAY:
            physical = (
                N_WIDTHS * N_RADIAL
                if state_id == count - 1
                else state_id // (c_max + 1)
            )
            labels[state_id] = physical
        else:
            labels[state_id] = state_id

    pools_per_stage = (
        base_pools * len(Action) if mode is PoolingMode.CONTEXT_NO_REPLAY else base_pools
    )
    labels.setflags(write=False)
    return PoolLayout(mode, c_max, tier, resolution, labels, pools_per_stage, epsilon)
