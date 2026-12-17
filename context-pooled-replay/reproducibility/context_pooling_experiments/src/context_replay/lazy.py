"""Episode-local lazy recursive refresh."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from types import MappingProxyType

import numpy as np

from context_replay.config import HORIZON
from context_replay.dense import DenseKnownModel, build_dense_known_model
from context_replay.encodings import Action, Disturbance, State, encode_state, state_count
from context_replay.fresh import FreshPlannerConfig, confidence_bonus
from context_replay.pools import FrozenEmpiricalModel


@dataclass(frozen=True, slots=True)
class LazyRow:
    """One memoized optimistic stage-state row."""

    stage: int
    state_id: int
    q_values: np.ndarray
    value: float
    action: Action


@dataclass(frozen=True, slots=True)
class LazyWork:
    """Read-only accounting for one episode-local planner."""

    refreshed_rows: int
    cache_hits: int
    recursive_requests: int
    rows_by_stage: tuple[int, ...]
    row_keys: tuple[tuple[int, int], ...]


class LazyRecursivePlanner:
    """Query-driven planner bound to one frozen empirical snapshot."""

    def __init__(
        self,
        config: FreshPlannerConfig,
        snapshot: FrozenEmpiricalModel,
        model: DenseKnownModel | None = None,
    ) -> None:
        self.config = config
        self.snapshot = snapshot
        self.model = model or build_dense_known_model(config.layout.c_max)
        self._validate_inputs()
        self._rows: dict[tuple[int, int], LazyRow] = {}
        self._refresh_counts: dict[tuple[int, int], int] = {}
        self._cache_hits = 0
        self._recursive_requests = 0
        self._rows_by_stage = [0] * (HORIZON + 1)

    @property
    def cached_rows(self) -> Mapping[tuple[int, int], LazyRow]:
        """Return a read-only view of materialized rows."""
        return MappingProxyType(self._rows)

    @property
    def refresh_counts(self) -> Mapping[tuple[int, int], int]:
        """Return a read-only view of per-key refresh counts."""
        return MappingProxyType(self._refresh_counts)

    @property
    def work(self) -> LazyWork:
        """Snapshot the current episode-local work counters."""
        return LazyWork(
            refreshed_rows=len(self._rows),
            cache_hits=self._cache_hits,
            recursive_requests=self._recursive_requests,
            rows_by_stage=tuple(self._rows_by_stage),
            row_keys=tuple(sorted(self._rows)),
        )

    def refresh(self, stage: int, state: State | int) -> LazyRow:
        """Refresh a row recursively, or reuse its episode-local cached value."""
        if not 1 <= stage <= HORIZON:
            raise ValueError(f"stage must be in [1, {HORIZON}]")
        state_id = self._resolve_state_id(state)
        key = (stage, state_id)
        self._recursive_requests += 1
        cached = self._rows.get(key)
        if cached is not None:
            self._cache_hits += 1
            return cached

        cap = float(HORIZON - stage + 1)
        q_values = np.full(len(Action), cap, dtype=np.float64)
        layout = self.config.layout
        for action in Action:
            pool = int(layout.labels[state_id, int(action)])
            count = int(self.snapshot.visit_counts[stage, pool])
            if count == 0:
                continue
            if stage == HORIZON:
                successor_values = np.zeros(len(Disturbance), dtype=np.float64)
            else:
                successor_values = np.array(
                    [
                        self.refresh(
                            stage + 1,
                            int(self.model.successors[state_id, int(action), int(disturbance)]),
                        ).value
                        for disturbance in Disturbance
                    ],
                    dtype=np.float64,
                )
            law = self.snapshot.empirical_laws[stage, pool]
            expectation = float(np.sum(law * successor_values))
            bonus = confidence_bonus(
                stage,
                count,
                self.config.confidence,
                layout.epsilon,
                self.config.statistical_bonus_scale,
            )
            q_values[int(action)] = min(
                cap,
                float(self.model.rewards[state_id, int(action)]) + expectation + bonus,
            )

        action = Action(int(np.argmax(q_values)))
        q_values.setflags(write=False)
        row = LazyRow(stage, state_id, q_values, float(q_values[int(action)]), action)
        self._rows[key] = row
        self._refresh_counts[key] = self._refresh_counts.get(key, 0) + 1
        self._rows_by_stage[stage] += 1
        return row

    def _resolve_state_id(self, state: State | int) -> int:
        if isinstance(state, bool):
            raise ValueError("state must be a State or state ID")
        if isinstance(state, int):
            count = state_count(self.config.layout.c_max)
            if not 0 <= state < count:
                raise ValueError(f"state ID must be in [0, {count - 1}]")
            return state
        return encode_state(state, self.config.layout.c_max)

    def _validate_inputs(self) -> None:
        layout = self.config.layout
        if self.snapshot.layout_signature != layout.signature:
            raise ValueError("snapshot and planner pool layouts do not match")
        expected_pool_shape = (HORIZON + 1, layout.pools_per_stage)
        expected_law_shape = (*expected_pool_shape, len(Disturbance))
        if self.snapshot.visit_counts.shape != expected_pool_shape:
            raise ValueError("snapshot visit-count shape does not match layout")
        if self.snapshot.category_counts.shape != expected_law_shape:
            raise ValueError("snapshot category-count shape does not match layout")
        if self.snapshot.empirical_laws.shape != expected_law_shape:
            raise ValueError("snapshot empirical-law shape does not match layout")
        if any(
            array.flags.writeable
            for array in (
                self.snapshot.visit_counts,
                self.snapshot.category_counts,
                self.snapshot.empirical_laws,
            )
        ):
            raise ValueError("lazy planner requires an immutable episode snapshot")
        if self.model.c_max != layout.c_max:
            raise ValueError("dense model and planner configuration do not match")
        count = state_count(layout.c_max)
        if self.model.rewards.shape != (count, len(Action)):
            raise ValueError("dense reward shape does not match planner configuration")
        if self.model.successors.shape != (count, len(Action), len(Disturbance)):
            raise ValueError("dense successor shape does not match planner configuration")
        if self.model.rewards.flags.writeable or self.model.successors.flags.writeable:
            raise ValueError("lazy planner requires immutable known mechanics")
