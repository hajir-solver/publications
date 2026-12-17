"""Exact, read-only episode-policy evaluation under the true law."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from types import MappingProxyType
from typing import Protocol

import numpy as np

from context_replay.config import EXACT_CONTEXT_RESOLUTION, HORIZON
from context_replay.contexts import ContextMap, build_context_map
from context_replay.dense import DenseKnownModel, build_dense_known_model
from context_replay.encodings import (
    Action,
    Disturbance,
    State,
    decode_state,
    encode_state,
    state_count,
)
from context_replay.laws import Tier, disturbance_law
from context_replay.lazy import LazyRecursivePlanner, LazyWork
from context_replay.oracle import OracleSolution


class DeterministicPolicy(Protocol):
    """Interface required by the exact evaluator."""

    c_max: int

    def action(self, stage: int, state: State | int) -> Action:
        """Return the deterministic action for a one-based stage-state row."""

    @property
    def materialized_rows(self) -> int:
        """Return evaluation-local policy rows materialized so far."""


@dataclass(frozen=True, slots=True)
class DenseEpisodePolicy:
    """Immutable snapshot of a dense deterministic nonstationary policy."""

    c_max: int
    actions: np.ndarray

    def __post_init__(self) -> None:
        expected = (HORIZON + 1, state_count(self.c_max))
        actions = np.asarray(self.actions)
        if actions.shape != expected:
            raise ValueError(f"policy must have shape {expected}")
        if not np.issubdtype(actions.dtype, np.integer) or np.issubdtype(
            actions.dtype, np.bool_
        ):
            raise ValueError("policy entries must have an integer dtype")
        if np.any(actions[1:] < 0) or np.any(actions[1:] >= len(Action)):
            raise ValueError(f"policy action indices must be in [0, {len(Action) - 1}]")

        frozen = np.array(actions, dtype=np.int8, copy=True)
        frozen.setflags(write=False)
        object.__setattr__(self, "actions", frozen)

    def action(self, stage: int, state: State | int) -> Action:
        """Return the action at a valid executed stage-state row."""
        state_id = _resolve_stage_state(stage, state, self.c_max)
        return Action(int(self.actions[stage, state_id]))

    @property
    def materialized_rows(self) -> int:
        """Dense policy snapshots require no evaluation-time materialization."""
        return 0


class LazyEpisodePolicy:
    """Evaluation-local clone of a frozen lazy learner policy.

    The clone shares immutable episode inputs but owns an independent lazy cache
    and independent refresh accounting.
    """

    def __init__(self, learner: LazyRecursivePlanner) -> None:
        self.c_max = learner.config.layout.c_max
        self.tier = learner.config.layout.tier
        self._planner = LazyRecursivePlanner(
            learner.config,
            learner.snapshot,
            learner.model,
        )

    def action(self, stage: int, state: State | int) -> Action:
        """Materialize and return an action using only the evaluation cache."""
        return self._planner.refresh(stage, state).action

    @property
    def materialized_rows(self) -> int:
        """Number of rows refreshed in the evaluation-local policy cache."""
        return self._planner.work.refreshed_rows

    @property
    def work(self) -> LazyWork:
        """Snapshot evaluation-local lazy refresh work."""
        return self._planner.work


@dataclass(frozen=True, slots=True)
class EvaluationWork:
    """Work performed by the evaluation-owned value and policy caches."""

    value_rows: int
    value_cache_hits: int
    value_rows_by_stage: tuple[int, ...]
    policy_rows: int


@dataclass(frozen=True, slots=True)
class EpisodeEvaluation:
    """Exact value and pseudo-regret for one episode's initial state."""

    initial_state_id: int
    optimal_value: float
    policy_value: float
    pseudo_regret: float
    work: EvaluationWork


class TruePolicyEvaluator:
    """Closure-based exact evaluator with an evaluation-only memoization cache."""

    def __init__(
        self,
        policy: DeterministicPolicy,
        tier: Tier,
        model: DenseKnownModel | None = None,
        true_laws: np.ndarray | None = None,
    ) -> None:
        if not isinstance(tier, Tier):
            raise ValueError("tier must be Tier.EXACT or Tier.SMOOTH")
        policy_tier = getattr(policy, "tier", tier)
        if policy_tier is not tier:
            raise ValueError("policy tier and evaluation tier must agree")

        self.policy = policy
        self.tier = tier
        self.c_max = policy.c_max
        self.model = model or build_dense_known_model(self.c_max)
        if self.model.c_max != self.c_max:
            raise ValueError("model and policy c_max must agree")
        if true_laws is not None:
            expected = (state_count(self.c_max), len(Disturbance))
            if true_laws.shape != expected:
                raise ValueError(f"true_laws must have shape {expected}")
            if true_laws.flags.writeable:
                raise ValueError("true_laws must be read-only")

        self._values: dict[tuple[int, int], float] = {}
        self._laws: dict[int, np.ndarray] = {}
        self._true_laws = true_laws
        self._cache_hits = 0
        self._rows_by_stage = [0] * (HORIZON + 1)
        self._context_map: ContextMap | None = (
            build_context_map(EXACT_CONTEXT_RESOLUTION) if tier is Tier.EXACT else None
        )

    def value(self, stage: int, state: State | int) -> float:
        """Return the exact true-law value from a one-based stage-state row."""
        state_id = _resolve_stage_state(stage, state, self.c_max)
        key = (stage, state_id)
        if key in self._values:
            self._cache_hits += 1
            return self._values[key]

        action = self.policy.action(stage, state_id)
        continuation = 0.0
        if stage < HORIZON:
            successors = self.model.successors[state_id, int(action)]
            successor_values = np.array(
                [
                    self.value(stage + 1, int(successor))
                    for successor in successors
                ],
                dtype=np.float64,
            )
            continuation = float(np.dot(self._law(state_id), successor_values))

        result = float(self.model.rewards[state_id, int(action)] + continuation)
        self._values[key] = result
        self._rows_by_stage[stage] += 1
        return result

    def initial_value(self, initial_state: State | int) -> float:
        """Return ``V_1^pi(S_1)`` exactly under the true law."""
        return self.value(1, initial_state)

    def evaluate_episode(
        self,
        oracle: OracleSolution,
        initial_state: State | int,
    ) -> EpisodeEvaluation:
        """Compute exact episode pseudo-regret against the true-model oracle."""
        if oracle.c_max != self.c_max or oracle.tier is not self.tier:
            raise ValueError("oracle and evaluator benchmark configurations must agree")
        initial_state_id = _resolve_stage_state(1, initial_state, self.c_max)
        policy_value = self.initial_value(initial_state_id)
        optimal_value = float(oracle.values[1, initial_state_id])
        pseudo_regret = optimal_value - policy_value
        if pseudo_regret < -1e-12:
            raise RuntimeError(
                "policy value exceeds the true-model optimum beyond tolerance"
            )
        return EpisodeEvaluation(
            initial_state_id,
            optimal_value,
            policy_value,
            pseudo_regret,
            self.work,
        )

    @property
    def cached_values(self) -> Mapping[tuple[int, int], float]:
        """Return a read-only view of the evaluation value cache."""
        return MappingProxyType(self._values)

    @property
    def work(self) -> EvaluationWork:
        """Snapshot evaluation-only cache and policy work."""
        return EvaluationWork(
            len(self._values),
            self._cache_hits,
            tuple(self._rows_by_stage),
            self.policy.materialized_rows,
        )

    def _law(self, state_id: int) -> np.ndarray:
        if self._true_laws is not None:
            return self._true_laws[state_id]
        law = self._laws.get(state_id)
        if law is None:
            law = np.array(
                disturbance_law(
                    decode_state(state_id, self.c_max),
                    self.c_max,
                    self.tier,
                    self._context_map,
                ),
                dtype=np.float64,
                copy=True,
            )
            law.setflags(write=False)
            self._laws[state_id] = law
        return law


def evaluate_episode_pseudo_regret(
    oracle: OracleSolution,
    policy: DeterministicPolicy,
    initial_state: State | int,
    model: DenseKnownModel | None = None,
) -> EpisodeEvaluation:
    """Evaluate one episode exactly and return its true pseudo-regret."""
    evaluator = TruePolicyEvaluator(policy, oracle.tier, model)
    return evaluator.evaluate_episode(oracle, initial_state)


def _resolve_stage_state(stage: int, state: State | int, c_max: int) -> int:
    if not 1 <= stage <= HORIZON:
        raise ValueError(f"stage must be in [1, {HORIZON}]")
    if isinstance(state, bool):
        raise ValueError("state must be a State or state ID")
    if isinstance(state, int):
        count = state_count(c_max)
        if not 0 <= state < count:
            raise ValueError(f"state ID must be in [0, {count - 1}]")
        return state
    return encode_state(state, c_max)
