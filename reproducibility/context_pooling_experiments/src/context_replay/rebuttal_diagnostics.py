"""Read-only ground-truth diagnostics for the rebuttal experiments.

These routines never update empirical pools. Policy evaluation and row diagnostics
own separate lazy caches, so their work must not be counted as learner work.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from typing import Any

import numpy as np

from context_replay.config import HORIZON, LAW_LIPSCHITZ_CONSTANT, N_RADIAL, N_WIDTHS
from context_replay.contexts import build_context_map
from context_replay.dense import DenseTrueModel
from context_replay.encodings import Action, LiveState, State, encode_state, state_count
from context_replay.evaluation import DeterministicPolicy, LazyEpisodePolicy
from context_replay.features import alignment_scores
from context_replay.fresh import confidence_bonus
from context_replay.laws import Tier, disturbance_law, nested_law, sigmoid
from context_replay.lazy import LazyRecursivePlanner


def audit_tier_l_tolerances(
    resolutions: Iterable[int] = (2, 8, 14),
) -> list[dict[str, Any]]:
    """Enumerate exact finite-grid radii and diameters of every Tier-L pool.

    Reference laws are evaluated at quantization-cell centers, which need not
    represent physical states. These references are for validation only: the
    actual smooth environment law is never quantized or changed. Mission stakes
    do not affect features or laws, so the 600 physical states suffice.
    """
    states = [LiveState(w, i, 0) for w in range(N_WIDTHS) for i in range(N_RADIAL)]
    laws = np.array([disturbance_law(s, 0, Tier.SMOOTH) for s in states])
    audits: list[dict[str, Any]] = []
    for resolution in resolutions:
        if isinstance(resolution, bool) or not isinstance(resolution, int) or resolution < 1:
            raise ValueError("resolutions must contain positive integers")
        mapping = build_context_map(resolution)
        labels = mapping.physical_labels.reshape(-1)
        original = LAW_LIPSCHITZ_CONSTANT / resolution
        tighter = LAW_LIPSCHITZ_CONSTANT / (2 * resolution)
        contexts: list[dict[str, Any]] = []
        for label, center in enumerate(mapping.cell_centers):
            rho1, rho2 = alignment_scores(float(center[0]), float(center[1]))
            reference = nested_law(
                0.80 * sigmoid((rho1 - 0.50) / 0.50),
                0.35 * sigmoid((rho2 - 0.65) / 0.50),
            )
            members = laws[labels == label]
            radius = float(np.max(np.sum(np.abs(members - reference), axis=1)))
            diameter = float(
                np.max(np.sum(np.abs(members[:, None, :] - members[None, :, :]), axis=2))
            )
            contexts.append(
                {
                    "context": label,
                    "cell": [int(x) for x in mapping.occupied_cells[label]],
                    "reference_feature": [float(x) for x in center],
                    "reference_law": reference.tolist(),
                    "physical_state_count": len(members),
                    "reference_max_l1_radius": radius,
                    "max_l1_diameter": diameter,
                    "failure_context": False,
                }
            )
        contexts.append(
            {
                "context": mapping.failure_label,
                "cell": None,
                "reference_feature": None,
                "reference_law": [1.0, 0.0, 0.0],
                "physical_state_count": 1,
                "reference_max_l1_radius": 0.0,
                "max_l1_diameter": 0.0,
                "failure_context": True,
            }
        )
        maximum_radius = max(c["reference_max_l1_radius"] for c in contexts)
        maximum_diameter = max(c["max_l1_diameter"] for c in contexts)
        audits.append(
            {
                "resolution": resolution,
                "contexts_per_stage": mapping.context_count,
                "epsilon_original": original,
                "epsilon_tighter": tighter,
                "max_reference_l1_radius": maximum_radius,
                "max_within_context_l1_diameter": maximum_diameter,
                "tighter_reference_bound_verified": maximum_radius <= tighter + 1e-12,
                "pairwise_bound_verified": maximum_diameter <= 2 * tighter + 1e-12,
                "contexts": contexts,
            }
        )
    return audits


@dataclass(frozen=True, slots=True)
class ControlPolicyEvaluation:
    """Exact physical outcomes from one initial state through transition H.

    Squared power includes the action causing failure and excludes actions in
    the absorbing state. Failure already present initially has probability one.
    """

    initial_state_id: int
    failure_probability: float
    expected_squared_power: float
    expected_live_steps: float
    evaluation_value_rows: int
    evaluation_policy_rows: int


class ControlPolicyEvaluator:
    """Evaluate failure and power exactly using an evaluation-owned policy."""

    def __init__(self, policy: DeterministicPolicy, true_model: DenseTrueModel) -> None:
        if policy.c_max != true_model.known.c_max:
            raise ValueError("policy and true model c_max must agree")
        if getattr(policy, "tier", true_model.tier) is not true_model.tier:
            raise ValueError("policy and true model tiers must agree")
        self.policy = policy
        self.true_model = true_model
        self.c_max = policy.c_max
        self._failure_id = state_count(self.c_max) - 1
        self._values: dict[tuple[int, int], tuple[float, float, float]] = {}

    def outcomes(self, stage: int, state: State | int) -> tuple[float, float, float]:
        """Return (failure probability, squared power, live decisions).

        Stage H+1 is supported as the terminal state after the last transition.
        """
        if not 1 <= stage <= HORIZON + 1:
            raise ValueError(f"stage must be in [1, {HORIZON + 1}]")
        state_id = _state_id(state, self.c_max)
        if state_id == self._failure_id:
            return 1.0, 0.0, 0.0
        if stage == HORIZON + 1:
            return 0.0, 0.0, 0.0
        key = stage, state_id
        if key in self._values:
            return self._values[key]
        action = self.policy.action(stage, state_id)
        successors = self.true_model.known.successors[state_id, int(action)]
        children = np.array([self.outcomes(stage + 1, int(s)) for s in successors])
        failure, power, live_steps = self.true_model.laws[state_id] @ children
        result = float(failure), float(action.power**2 + power), float(1.0 + live_steps)
        self._values[key] = result
        return result

    def evaluate(self, initial_state: State | int) -> ControlPolicyEvaluation:
        """Return exact outcomes and evaluation-only work counts."""
        state_id = _state_id(initial_state, self.c_max)
        failure, power, live_steps = self.outcomes(1, state_id)
        return ControlPolicyEvaluation(
            state_id,
            failure,
            power,
            live_steps,
            len(self._values),
            self.policy.materialized_rows,
        )


def evaluate_control_policy(
    learner: LazyRecursivePlanner,
    true_model: DenseTrueModel,
    initial_state: State | int,
) -> ControlPolicyEvaluation:
    """Clone the episode policy and evaluate it without touching learner work."""
    _validate_model(learner, true_model)
    return ControlPolicyEvaluator(LazyEpisodePolicy(learner), true_model).evaluate(initial_state)


class TrajectoryDiagnostics:
    """Ground-truth row checks using a separate frozen-episode lazy planner.

    Call ``row`` only at the actual trajectory states for trajectory-weighted
    summaries. Internally queried descendants are diagnostic work, not extra
    trajectory observations. This class performs no seed-level aggregation.
    """

    def __init__(
        self,
        learner: LazyRecursivePlanner,
        true_model: DenseTrueModel,
        oracle_values: np.ndarray | None = None,
        *,
        atol: float = 1e-12,
    ) -> None:
        _validate_model(learner, true_model)
        if atol < 0 or not np.isfinite(atol):
            raise ValueError("atol must be finite and nonnegative")
        if oracle_values is not None:
            expected = (HORIZON + 2, state_count(learner.config.layout.c_max))
            if oracle_values.shape != expected:
                raise ValueError(f"oracle_values must have shape {expected}")
        self.planner = LazyRecursivePlanner(learner.config, learner.snapshot, learner.model)
        self.true_model = true_model
        self.oracle_values = oracle_values
        self.atol = atol

    def row(
        self,
        stage: int,
        state: State | int,
        chosen_action: Action | int | None = None,
    ) -> dict[str, Any]:
        """Return JSON-ready per-action diagnostics of one executed state.

        Directional error uses (true - empirical) times the current optimistic
        continuation. Its positive side is the quantity the bonus must cover.
        For an unseen action pool, empirical-error/bonus quantities are ``None``.
        Clipping-changed argmax is defined only when all action pools are seen.
        """
        planner = self.planner
        state_id = _state_id(state, planner.config.layout.c_max)
        row = planner.refresh(stage, state_id)
        selected = int(row.action)
        if chosen_action is not None and int(chosen_action) != selected:
            raise ValueError("chosen action differs from the frozen episode policy")
        cap, remaining = float(HORIZON - stage + 1), HORIZON - stage
        true_law = self.true_model.laws[state_id]
        records: list[dict[str, Any]] = []
        for action in Action:
            action_id = int(action)
            pool = int(planner.config.layout.labels[state_id, action_id])
            count = int(planner.snapshot.visit_counts[stage, pool])
            successors = planner.model.successors[state_id, action_id]
            continuation = (
                np.zeros(len(successors))
                if remaining == 0
                else np.array([planner.refresh(stage + 1, int(s)).value for s in successors])
            )
            span = float(np.ptp(continuation))
            true_expectation = float(true_law @ continuation)
            reward = float(planner.model.rewards[state_id, action_id])
            true_backup = reward + true_expectation
            empirical_expectation = bonus = error = unclipped = law_error = None
            covered = None
            if count > 0:
                law = planner.snapshot.empirical_laws[stage, pool]
                empirical_expectation = float(law @ continuation)
                error = true_expectation - empirical_expectation
                bonus = float(
                    confidence_bonus(
                        stage,
                        count,
                        planner.config.confidence,
                        planner.config.layout.epsilon,
                        planner.config.statistical_bonus_scale,
                    )
                )
                unclipped = reward + empirical_expectation + bonus
                covered = error <= bonus + self.atol
                law_error = float(np.sum(np.abs(law - true_law)))
            q_value = float(row.q_values[action_id])
            records.append(
                {
                    "action": action_id,
                    "power": action.power,
                    "pool": pool,
                    "count": count,
                    "seen": count > 0,
                    "q_value": q_value,
                    "true_backup": true_backup,
                    "empirical_expectation": empirical_expectation,
                    "true_expectation": true_expectation,
                    "directional_error": error,
                    "bonus": bonus,
                    "bonus_covers_error": covered,
                    "local_residual": q_value - true_backup,
                    "local_optimism_violated": q_value < true_backup - self.atol,
                    "law_l1_error_to_state": law_error,
                    "successor_value_span": span,
                    "span_fraction_of_horizon": span / remaining if remaining else 0.0,
                    "unclipped_score": unclipped,
                    "at_ceiling": q_value >= cap - self.atol,
                }
            )
        all_seen = all(a["seen"] for a in records)
        unclipped_action = (
            int(np.argmax([a["unclipped_score"] for a in records])) if all_seen else None
        )
        value_error = (
            float(row.value - self.oracle_values[stage, state_id])
            if self.oracle_values is not None
            else None
        )
        return {
            "stage": stage,
            "state_id": state_id,
            "failure_state": state_id == state_count(planner.config.layout.c_max) - 1,
            "chosen_action": selected,
            "value": row.value,
            "value_optimism_error": value_error,
            "value_optimism_violated": (
                value_error < -self.atol if value_error is not None else None
            ),
            "all_actions_seen": all_seen,
            "all_actions_at_ceiling": all(a["at_ceiling"] for a in records),
            "unclipped_greedy_action": unclipped_action,
            "clipping_changed_argmax": (
                selected != unclipped_action if all_seen else None
            ),
            "chosen": records[selected],
            "actions": records,
        }


def _state_id(state: State | int, c_max: int) -> int:
    if isinstance(state, bool):
        raise ValueError("state must be a State or integer ID")
    if isinstance(state, (int, np.integer)):
        result = int(state)
        if not 0 <= result < state_count(c_max):
            raise ValueError("state ID is out of range")
        return result
    return encode_state(state, c_max)


def _validate_model(learner: LazyRecursivePlanner, true_model: DenseTrueModel) -> None:
    if learner.config.layout.c_max != true_model.known.c_max:
        raise ValueError("learner and true model c_max must agree")
    if learner.config.layout.tier is not true_model.tier:
        raise ValueError("learner and true model tiers must agree")
    if learner.model is not true_model.known and (
        not np.array_equal(learner.model.rewards, true_model.known.rewards)
        or not np.array_equal(learner.model.successors, true_model.known.successors)
    ):
        raise ValueError("learner and true model known mechanics must agree")
