from __future__ import annotations

import numpy as np
import pytest

from context_replay.config import HORIZON
from context_replay.dense import DenseKnownModel, DenseTrueModel
from context_replay.encodings import FAILURE, Action, state_count
from context_replay.evaluation import DenseEpisodePolicy
from context_replay.fresh import make_fresh_planner_config
from context_replay.laws import Tier, context_tolerance
from context_replay.lazy import LazyRecursivePlanner
from context_replay.pools import EmpiricalPools, PoolingMode, build_pool_layout
from context_replay.rebuttal_diagnostics import (
    ControlPolicyEvaluator,
    TrajectoryDiagnostics,
    audit_tier_l_tolerances,
    evaluate_control_policy,
)


def _geometric_model(hazard: float = 0.25) -> DenseTrueModel:
    """Independent analytic test instance with geometric time to failure."""
    size = state_count(0)
    rewards = np.zeros((size, 3))
    rewards[0] = (0.1, 0.3, 0.7)
    successors = np.broadcast_to(np.arange(size)[:, None, None], (size, 3, 3)).copy()
    successors[0, :, :] = (0, size - 1, 0)
    laws = np.tile((1.0 - hazard, hazard, 0.0), (size, 1))
    laws[-1] = (1.0, 0.0, 0.0)
    for array in (rewards, successors, laws):
        array.setflags(write=False)
    return DenseTrueModel(DenseKnownModel(0, rewards, successors), Tier.EXACT, laws)


def _learner(model: DenseTrueModel, seen: bool = True) -> LazyRecursivePlanner:
    layout = build_pool_layout(PoolingMode.CONTEXT_REPLAY, 0, Tier.EXACT)
    pools = EmpiricalPools(layout)
    if seen:
        pools.visit_counts[1:] = 1
        pools.category_counts[1:, :, 0] = 1
    return LazyRecursivePlanner(
        make_fresh_planner_config(layout, 100), pools.snapshot(), model.known
    )


@pytest.mark.parametrize(("resolution", "contexts"), [(2, 5), (8, 49), (14, 139)])
def test_tighter_reference_bound_holds_exhaustively_without_changing_original(
    resolution: int, contexts: int
) -> None:
    audit = audit_tier_l_tolerances((resolution,))[0]
    assert audit["contexts_per_stage"] == contexts
    assert sum(c["physical_state_count"] for c in audit["contexts"]) == 601
    assert audit["max_reference_l1_radius"] <= 0.575 / resolution + 1e-12
    assert audit["max_within_context_l1_diameter"] <= 1.15 / resolution + 1e-12
    assert audit["tighter_reference_bound_verified"]
    assert audit["pairwise_bound_verified"]
    assert context_tolerance(Tier.SMOOTH, resolution) == audit["epsilon_original"]
    assert audit["contexts"][-1]["reference_max_l1_radius"] == 0.0
    assert audit["contexts"][-1]["max_l1_diameter"] == 0.0


def test_control_evaluator_matches_geometric_failure_and_stopped_power() -> None:
    hazard = 0.25
    model = _geometric_model(hazard)
    policy = DenseEpisodePolicy(
        0, np.full((HORIZON + 1, state_count(0)), int(Action.LOW), dtype=np.int8)
    )
    evaluator = ControlPolicyEvaluator(policy, model)
    result = evaluator.evaluate(0)
    failure = 1 - (1 - hazard) ** HORIZON
    live_steps = failure / hazard
    assert result.failure_probability == pytest.approx(failure, abs=1e-12)
    assert result.expected_live_steps == pytest.approx(live_steps, abs=1e-12)
    assert result.expected_squared_power == pytest.approx(0.25**2 * live_steps, abs=1e-12)
    assert evaluator.outcomes(HORIZON, 0) == pytest.approx((hazard, 0.25**2, 1.0))
    assert evaluator.outcomes(HORIZON + 1, 0) == (0.0, 0.0, 0.0)
    failed = evaluator.evaluate(FAILURE)
    assert failed.failure_probability == 1.0
    assert failed.expected_squared_power == failed.expected_live_steps == 0.0


def test_row_diagnostics_check_clipping_and_error_without_mutating_learner() -> None:
    model = _geometric_model()
    learner = _learner(model)
    stage = HORIZON - 1
    chosen = learner.refresh(stage, 0).action
    work_before = learner.work
    rows_before = dict(learner.cached_rows)
    counts_before = learner.snapshot.visit_counts.copy()
    diagnostics = TrajectoryDiagnostics(learner, model)
    result = diagnostics.row(stage, 0, chosen)

    assert result["all_actions_seen"]
    assert result["all_actions_at_ceiling"]
    assert result["chosen_action"] == int(Action.MEDIUM)
    assert result["unclipped_greedy_action"] == int(Action.FULL)
    assert result["clipping_changed_argmax"]
    for record in result["actions"]:
        # At the last stage all pools have been seen, so U_H(0)=max reward=.7,
        # while U_H(failure)=0. Empirical law=(1,0,0), true law=(.75,.25,0).
        assert record["successor_value_span"] == pytest.approx(0.7)
        assert record["span_fraction_of_horizon"] == pytest.approx(0.7)
        assert record["directional_error"] == pytest.approx(-0.175)
        assert record["law_l1_error_to_state"] == pytest.approx(0.5)
        assert record["bonus_covers_error"]
        reward = model.known.rewards[0, record["action"]]
        assert record["local_residual"] == pytest.approx(2.0 - reward - 0.525)
    control = evaluate_control_policy(learner, model, 0)
    assert 0.0 <= control.failure_probability <= 1.0
    assert control.evaluation_policy_rows > 0
    assert learner.work == work_before
    assert dict(learner.cached_rows) == rows_before
    assert np.array_equal(learner.snapshot.visit_counts, counts_before)


def test_unseen_and_terminal_diagnostics_do_not_invent_confidence_quantities() -> None:
    model = _geometric_model()
    learner = _learner(model, seen=False)
    diagnostics = TrajectoryDiagnostics(learner, model)
    record = diagnostics.row(HORIZON, 0)
    assert not record["all_actions_seen"]
    assert record["clipping_changed_argmax"] is None
    assert record["unclipped_greedy_action"] is None
    for action in record["actions"]:
        assert action["bonus"] is None
        assert action["directional_error"] is None
        assert action["bonus_covers_error"] is None
        assert action["successor_value_span"] == 0.0
        assert action["span_fraction_of_horizon"] == 0.0
    assert learner.work.refreshed_rows == 0
    with pytest.raises(ValueError, match="chosen action"):
        diagnostics.row(HORIZON, 0, Action.FULL)
