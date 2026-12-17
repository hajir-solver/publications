from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from context_replay.config import HORIZON, N_WIDTHS
from context_replay.dense import DenseKnownModel, build_dense_known_model
from context_replay.encodings import (
    FAILURE,
    Action,
    Disturbance,
    LiveState,
    decode_state,
    encode_state,
    state_count,
)
from context_replay.fresh import make_fresh_planner_config, plan_fresh_with_model
from context_replay.laws import Tier
from context_replay.lazy import LazyRecursivePlanner
from context_replay.pools import (
    EmpiricalPools,
    EpisodeObservation,
    FrozenEmpiricalModel,
    PoolingMode,
    build_pool_layout,
)
from context_replay.rebuttal_runtime import ComponentFreshPlanner, benchmark_snapshot


@pytest.fixture(scope="module")
def known_model() -> DenseKnownModel:
    return build_dense_known_model(0)


def _populated_snapshot(layout, seed: int = 31) -> FrozenEmpiricalModel:
    """Use valid heterogeneous histories, including unvisited action pools."""
    rng = np.random.default_rng(seed)
    shape = (HORIZON + 1, layout.pools_per_stage, len(Disturbance))
    categories = rng.integers(1, 80, size=shape, dtype=np.int64)
    categories *= 50
    categories[rng.random(shape[:2]) < 0.25] = 0
    categories[0] = 0
    visits = categories.sum(axis=-1)
    laws = np.zeros(shape, dtype=np.float64)
    np.divide(categories, visits[..., None], out=laws, where=visits[..., None] > 0)
    for array in (visits, categories, laws):
        array.setflags(write=False)
    return FrozenEmpiricalModel(layout.signature, visits, categories, laws)


@pytest.mark.parametrize(
    ("mode", "tier", "resolution", "scale"),
    [
        (PoolingMode.CONTEXT_REPLAY, Tier.EXACT, 4, 1.0),
        (PoolingMode.CONTEXT_REPLAY, Tier.EXACT, 4, 0.1),
        (PoolingMode.CONTEXT_REPLAY, Tier.SMOOTH, 8, 0.1),
        (PoolingMode.CONTEXT_NO_REPLAY, Tier.EXACT, 4, 0.1),
        (PoolingMode.PHYSICAL_REPLAY, Tier.EXACT, 4, 1.0),
        (PoolingMode.STATEWISE_REPLAY, Tier.EXACT, 4, 0.1),
    ],
)
def test_component_plan_matches_all_ambient_rows_and_lazy_queries(
    known_model: DenseKnownModel,
    mode: PoolingMode,
    tier: Tier,
    resolution: int,
    scale: float,
) -> None:
    layout = build_pool_layout(mode, 0, tier, resolution)
    snapshot = _populated_snapshot(layout)
    before = tuple(
        array.copy()
        for array in (snapshot.visit_counts, snapshot.category_counts, snapshot.empirical_laws)
    )
    config = make_fresh_planner_config(layout, 10_000, statistical_bonus_scale=scale)
    initial_id = encode_state(LiveState(11, 3, 0), 0)
    component = ComponentFreshPlanner(config, snapshot, initial_id, model=known_model)
    plan = component.plan()
    fresh = plan_fresh_with_model(config, snapshot, known_model)

    assert len(component.state_ids) == N_WIDTHS + 1
    assert np.array_equal(plan.state_ids, component.state_ids)
    assert set(known_model.successors[component.state_ids].ravel()) <= set(component.state_ids)
    for local_id, state_id_raw in enumerate(component.state_ids):
        state_id = int(state_id_raw)
        assert component.local_index(state_id) == local_id
        state = decode_state(state_id, 0)
        assert state is FAILURE or (state.radial == 3 and state.stake == 0)
        for stage in range(1, HORIZON + 1):
            np.testing.assert_allclose(
                plan.q_row(stage, state_id),
                fresh.q_values[stage, state_id],
                rtol=0.0,
                atol=1e-12,
            )
            assert plan.value(stage, state_id) == pytest.approx(
                fresh.values[stage, state_id], rel=0.0, abs=1e-12
            )
            assert int(plan.action(stage, state_id)) == int(fresh.policy[stage, state_id])
    assert np.all(plan.values[HORIZON + 1] == 0)

    lazy = LazyRecursivePlanner(config, snapshot, known_model)
    for stage, width in ((1, 11), (5, 0), (HORIZON, 24)):
        lazy.refresh(stage, encode_state(LiveState(width, 3, 0), 0))
    for (stage, state_id), row in lazy.cached_rows.items():
        np.testing.assert_allclose(
            row.q_values, plan.q_row(stage, state_id), rtol=0.0, atol=1e-12
        )
        assert row.action == plan.action(stage, state_id)
    assert lazy.work.refreshed_rows <= HORIZON * (N_WIDTHS + 1)
    for actual, original in zip(
        (snapshot.visit_counts, snapshot.category_counts, snapshot.empirical_laws),
        before,
        strict=True,
    ):
        np.testing.assert_array_equal(actual, original)
        assert not actual.flags.writeable


def test_unseen_component_rows_keep_maximal_initialization_and_tie_breaking(
    known_model: DenseKnownModel,
) -> None:
    layout = build_pool_layout(PoolingMode.CONTEXT_REPLAY, 0, Tier.EXACT)
    snapshot = EmpiricalPools(layout).snapshot()
    config = make_fresh_planner_config(layout, 10, statistical_bonus_scale=0.1)
    initial_id = encode_state(LiveState(12, 2, 0), 0)
    component = ComponentFreshPlanner(config, snapshot, initial_id, model=known_model)
    plan = component.plan()
    for stage in range(1, HORIZON + 1):
        assert np.all(plan.q_values[stage] == HORIZON - stage + 1)
        assert np.all(plan.values[stage] == HORIZON - stage + 1)
        assert np.all(plan.policy[stage] == int(Action.MEDIUM))
    with pytest.raises((ValueError, KeyError)):
        component.local_index(encode_state(LiveState(12, 4, 0), 0))


def test_component_preserves_nonzero_stake_encoding() -> None:
    layout = build_pool_layout(PoolingMode.CONTEXT_REPLAY, 4, Tier.EXACT)
    snapshot = _populated_snapshot(layout)
    config = make_fresh_planner_config(layout, 100, statistical_bonus_scale=0.1)
    model = build_dense_known_model(4)
    initial_id = encode_state(LiveState(13, 23, 4), 4)
    component = ComponentFreshPlanner(config, snapshot, initial_id, model=model)
    expected_ids = {
        encode_state(LiveState(width, 23, 4), 4) for width in range(N_WIDTHS)
    } | {encode_state(FAILURE, 4)}
    assert set(component.state_ids) == expected_ids
    plan = component.plan()
    fresh = plan_fresh_with_model(config, snapshot, model)
    np.testing.assert_allclose(
        plan.q_values,
        fresh.q_values[:, component.state_ids],
        rtol=0.0,
        atol=1e-12,
    )


def test_terminal_backup_preserves_action_specific_unseen_pools(
    known_model: DenseKnownModel,
) -> None:
    layout = build_pool_layout(PoolingMode.CONTEXT_NO_REPLAY, 0, Tier.EXACT)
    pools = EmpiricalPools(layout)
    state = LiveState(10, 7, 0)
    pools.update_after_episode(
        [
            EpisodeObservation(HORIZON, state, Action.MEDIUM, Disturbance.ALIGNED),
            EpisodeObservation(HORIZON, state, Action.FULL, Disturbance.ALIGNED),
        ]
    )
    config = make_fresh_planner_config(layout, 10, statistical_bonus_scale=0.1)
    state_id = encode_state(state, 0)
    plan = ComponentFreshPlanner(
        config, pools.snapshot(), state_id, model=known_model
    ).plan()
    terminal = plan.q_row(HORIZON, state_id)
    assert terminal[int(Action.LOW)] == 1.0
    for action in (Action.MEDIUM, Action.FULL):
        assert terminal[int(action)] == known_model.rewards[state_id, int(action)]
    assert plan.action(HORIZON, state_id) == Action.LOW


def test_failure_initial_state_has_singleton_closed_component(
    known_model: DenseKnownModel,
) -> None:
    layout = build_pool_layout(PoolingMode.CONTEXT_REPLAY, 0, Tier.EXACT)
    snapshot = _populated_snapshot(layout)
    config = make_fresh_planner_config(layout, 100)
    failure_id = state_count(0) - 1
    component = ComponentFreshPlanner(config, snapshot, failure_id, model=known_model)
    plan = component.plan()
    fresh = plan_fresh_with_model(config, snapshot, known_model)
    assert list(component.state_ids) == [failure_id]
    np.testing.assert_allclose(
        plan.q_values[:, 0], fresh.q_values[:, failure_id], rtol=0.0, atol=1e-12
    )


def test_mismatched_snapshot_is_rejected(known_model: DenseKnownModel) -> None:
    layout = build_pool_layout(PoolingMode.CONTEXT_REPLAY, 0, Tier.EXACT)
    other = build_pool_layout(PoolingMode.PHYSICAL_REPLAY, 0, Tier.EXACT)
    config = make_fresh_planner_config(layout, 100)
    with pytest.raises(ValueError):
        ComponentFreshPlanner(
            config, EmpiricalPools(other).snapshot(), 0, model=known_model
        ).plan()


def test_benchmark_smoke_checks_equivalence_before_reporting_timings(
    known_model: DenseKnownModel,
) -> None:
    layout = build_pool_layout(PoolingMode.CONTEXT_REPLAY, 0, Tier.EXACT)
    snapshot = _populated_snapshot(layout)
    config = make_fresh_planner_config(layout, 100, statistical_bonus_scale=0.1)
    report = benchmark_snapshot(
        config,
        snapshot,
        encode_state(LiveState(11, 3, 0), 0),
        np.linspace(0.01, 0.99, HORIZON),
        model=known_model,
        repeats=2,
        warmups=0,
        rng_seed=73,
    )
    assert report["equivalence"]["status"] == "passed"
    assert report["equivalence"]["identical_actions_and_trajectories"]
    assert report["equivalence"]["max_absolute_q_error"] <= 1e-12
    assert set(report["methods"]) == {"ambient_fresh", "component_fresh", "lazy"}
    for result in report["methods"].values():
        assert len(result["samples_seconds"]) == 2
        assert all(np.isfinite(t) and t >= 0.0 for t in result["samples_seconds"])
    # Reports must be portable artifacts, without hidden NumPy objects or NaNs.
    json.dumps(report, allow_nan=False)


def test_unseen_snapshot_accounting_distinguishes_rows_from_replay_work(
    known_model: DenseKnownModel,
) -> None:
    layout = build_pool_layout(PoolingMode.CONTEXT_REPLAY, 0, Tier.EXACT)
    snapshot = EmpiricalPools(layout).snapshot()
    config = make_fresh_planner_config(layout, 100)
    report = benchmark_snapshot(
        config,
        snapshot,
        encode_state(LiveState(11, 3, 0), 0),
        np.full(HORIZON, 0.5),
        model=known_model,
        repeats=1,
        warmups=0,
    )
    expected_rows = {
        "ambient_fresh": HORIZON * state_count(0),
        "component_fresh": HORIZON * (N_WIDTHS + 1),
        "lazy": HORIZON,
    }
    for method, rows in expected_rows.items():
        work = report["methods"][method]["work"]
        assert work["computed_rows"] == rows
        assert work["all_actions_zero_count_rows"] == rows
        assert work["positive_count_action_backups"] == 0
        assert work["weighted_nonterminal_replay_terms"] == 0
        assert work["replay_successor_table_lookups"] == 0
        assert work["empirical_law_updates_during_timing"] == 0
    lazy_work = report["methods"]["lazy"]["work"]
    assert lazy_work["refresh_requests"] == HORIZON
    assert lazy_work["cache_hits"] == 0
    assert np.sum(snapshot.visit_counts) == 0


@pytest.mark.parametrize("existing", ["output", "journal"])
def test_runtime_cli_refuses_to_overwrite_existing_artifacts(
    tmp_path: Path, existing: str
) -> None:
    output = tmp_path / "runtime.json"
    journal = output.with_suffix(".snapshots.jsonl")
    protected = output if existing == "output" else journal
    untouched = journal if existing == "output" else output
    original = b"previous experiment result\n"
    protected.write_bytes(original)
    script = Path(__file__).resolve().parents[1] / "scripts" / "run_rebuttal_runtime.py"
    result = subprocess.run(
        [
            sys.executable,
            str(script),
            "--episodes", "1",
            "--checkpoints", "1",
            "--repeats", "1",
            "--warmups", "0",
            "--seed", "201",
            "--output", str(output),
        ],
        capture_output=True,
        text=True,
        check=False,
        timeout=10,
    )
    assert result.returncode == 2
    assert "--overwrite" in result.stderr
    assert protected.read_bytes() == original
    assert not untouched.exists()
