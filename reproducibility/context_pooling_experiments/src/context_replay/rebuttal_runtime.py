"""Paired planner timing on immutable snapshots of the original benchmark.

This module changes neither the environment nor either published planner.  The
component baseline uses the original vectorized Bellman backup on the closed
set of widths at the episode's fixed radial bin and mission stake, plus failure.
Timing repeats are measurement repeats; training seeds are independent units.
"""

from __future__ import annotations

import hashlib
import platform
import sys
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from types import MappingProxyType
from typing import Any

import numpy as np

from context_replay.config import HORIZON, N_WIDTHS
from context_replay.dense import (
    DenseKnownModel,
    build_dense_known_model,
    build_dense_true_model,
)
from context_replay.encodings import (
    Action,
    Disturbance,
    FailureState,
    LiveState,
    decode_state,
    encode_state,
    state_count,
)
from context_replay.fresh import (
    FreshPlan,
    FreshPlannerConfig,
    _validate_snapshot,
    fresh_bellman_backup,
    make_fresh_planner_config,
    plan_fresh_with_model,
)
from context_replay.laws import Tier, sample_disturbance
from context_replay.lazy import LazyRecursivePlanner
from context_replay.pools import (
    EmpiricalPools,
    EpisodeObservation,
    FrozenEmpiricalModel,
    PoolingMode,
    build_pool_layout,
)
from context_replay.schedules import disturbance_uniforms, initial_states

METHODS = ("ambient_fresh", "component_fresh", "lazy")
DEFAULT_CHECKPOINTS = (100, 1000, 10_000)
DEFAULT_SEEDS = (201, 202, 203, 204, 205)


@dataclass(frozen=True, slots=True)
class ComponentFreshPlan:
    """A fresh plan indexed locally, with explicit global-state query methods."""

    state_ids: np.ndarray
    values: np.ndarray
    q_values: np.ndarray
    policy: np.ndarray
    _indices: Mapping[int, int]

    def local_index(self, state_id: int) -> int:
        try:
            return self._indices[int(state_id)]
        except KeyError as error:
            raise ValueError("state is outside this episode's closed component") from error

    def action(self, stage: int, state_id: int) -> Action:
        return Action(int(self.policy[stage, self.local_index(state_id)]))

    def q_row(self, stage: int, state_id: int) -> np.ndarray:
        return self.q_values[stage, self.local_index(state_id)]

    def value(self, stage: int, state_id: int) -> float:
        return float(self.values[stage, self.local_index(state_id)])


class ComponentFreshPlanner:
    """Original fresh backup restricted to a transition-closed component.

    Construction gathers and relabels known mechanics, and is included in the
    component planner's measured time.  No ambient value array is allocated.
    """

    def __init__(
        self,
        config: FreshPlannerConfig,
        snapshot: FrozenEmpiricalModel,
        initial_state_id: int,
        model: DenseKnownModel | None = None,
    ) -> None:
        _validate_snapshot(config, snapshot)
        self.config = config
        self.snapshot = snapshot
        self.model = model or build_dense_known_model(config.layout.c_max)
        if self.model.c_max != config.layout.c_max:
            raise ValueError("known model and planner configuration do not match")
        state = decode_state(int(initial_state_id), config.layout.c_max)
        failure = state_count(config.layout.c_max) - 1
        ids = [failure] if isinstance(state, FailureState) else [
            encode_state(LiveState(width, state.radial, state.stake), config.layout.c_max)
            for width in range(N_WIDTHS)
        ] + [failure]
        self.state_ids = np.asarray(ids, dtype=np.int32)
        self._indices = MappingProxyType({int(s): i for i, s in enumerate(ids)})
        global_successors = self.model.successors[self.state_ids]
        self.successors = np.searchsorted(self.state_ids, global_successors).astype(np.int32)
        if np.any(self.successors >= len(ids)) or not np.array_equal(
            self.state_ids[self.successors], global_successors
        ):
            raise ValueError("the selected state component is not closed under replay")
        self.rewards = self.model.rewards[self.state_ids]
        self.labels = config.layout.labels[self.state_ids]
        for array in (self.state_ids, self.successors, self.rewards, self.labels):
            array.setflags(write=False)

    def local_index(self, state_id: int) -> int:
        try:
            return self._indices[int(state_id)]
        except KeyError as error:
            raise ValueError("state is outside this episode's closed component") from error

    def plan(self) -> ComponentFreshPlan:
        count = len(self.state_ids)
        values = np.zeros((HORIZON + 2, count), dtype=np.float64)
        q_values = np.zeros((HORIZON + 1, count, len(Action)), dtype=np.float64)
        policy = np.zeros((HORIZON + 1, count), dtype=np.int8)
        for stage in range(HORIZON, 0, -1):
            q_values[stage] = fresh_bellman_backup(
                self.rewards,
                self.successors,
                values[stage + 1],
                self.labels,
                self.snapshot.visit_counts[stage],
                self.snapshot.empirical_laws[stage],
                stage,
                self.config.confidence,
                self.config.layout.epsilon,
                self.config.statistical_bonus_scale,
            )
            policy[stage] = np.argmax(q_values[stage], axis=1)
            values[stage] = np.max(q_values[stage], axis=1)
        for array in (values, q_values, policy):
            array.setflags(write=False)
        return ComponentFreshPlan(self.state_ids, values, q_values, policy, self._indices)


def _trajectory(
    action_at: Callable[[int, int], int],
    initial_state_id: int,
    uniforms: np.ndarray,
    model: DenseKnownModel,
    true_laws: np.ndarray,
) -> dict[str, list[int]]:
    states, actions, disturbances = [int(initial_state_id)], [], []
    for stage, uniform in enumerate(uniforms, start=1):
        state_id = states[-1]
        action = int(action_at(stage, state_id))
        disturbance = int(sample_disturbance(true_laws[state_id], float(uniform)))
        actions.append(action)
        disturbances.append(disturbance)
        states.append(int(model.successors[state_id, action, disturbance]))
    return {"states": states, "actions": actions, "disturbances": disturbances}


def _summary(samples: Sequence[float]) -> dict[str, float]:
    q25, q50, q75 = np.percentile(samples, [25, 50, 75])
    return {"median_seconds": float(q50), "q25_seconds": float(q25),
            "q75_seconds": float(q75), "iqr_seconds": float(q75 - q25)}


def _row_work(
    config: FreshPlannerConfig,
    snapshot: FrozenEmpiricalModel,
    model: DenseKnownModel,
    state_ids_by_stage: Mapping[int, np.ndarray],
    *,
    lazy: LazyRecursivePlanner | None = None,
) -> dict[str, Any]:
    rows = zero_rows = positive_actions = terminal_actions = distinct_children = 0
    for stage, ids in state_ids_by_stage.items():
        if not len(ids):
            continue
        counts = snapshot.visit_counts[stage, config.layout.labels[ids]]
        seen = counts > 0
        rows += len(ids)
        zero_rows += int(np.count_nonzero(~np.any(seen, axis=1)))
        positive_actions += int(np.count_nonzero(seen))
        if stage == HORIZON:
            terminal_actions += int(np.count_nonzero(seen))
        else:
            distinct_children += len(np.unique(model.successors[ids][seen]))
    nonterminal = positive_actions - terminal_actions
    work = {
        "computed_rows": rows,
        "all_actions_zero_count_rows": zero_rows,
        "terminal_rows": len(state_ids_by_stage.get(HORIZON, ())),
        "positive_count_action_backups": positive_actions,
        "positive_terminal_action_backups": terminal_actions,
        "weighted_nonterminal_replay_terms": nonterminal * len(Disturbance),
        "distinct_successor_stage_state_rows": distinct_children,
        # The dense backup indexes zero-valued terminal successors; lazy skips them.
        "replay_successor_table_lookups": (
            nonterminal if lazy is not None else positive_actions
        ) * len(Disturbance),
        "physical_observations_used_during_timing": 0,
        "empirical_law_updates_during_timing": 0,
    }
    work.update({
        "refresh_requests": lazy.work.recursive_requests if lazy is not None else None,
        "cache_hits": lazy.work.cache_hits if lazy is not None else None,
    })
    return work


def _lazy_cache_bytes(planner: LazyRecursivePlanner) -> int:
    """Estimate retained Python cache objects, without shared inputs or peaks."""
    seen: set[int] = set()

    def size(obj: Any) -> int:
        if id(obj) in seen:
            return 0
        seen.add(id(obj))
        amount = sys.getsizeof(obj)
        if isinstance(obj, dict):
            amount += sum(size(k) + size(v) for k, v in obj.items())
        elif isinstance(obj, (tuple, list)):
            amount += sum(size(v) for v in obj)
        elif hasattr(obj, "q_values"):
            amount += sum(size(getattr(obj, key)) for key in
                          ("stage", "state_id", "q_values", "value", "action"))
        return amount

    return sum(size(obj) for obj in
               (planner._rows, planner._refresh_counts, planner._rows_by_stage))


def benchmark_snapshot(
    config: FreshPlannerConfig,
    snapshot: FrozenEmpiricalModel,
    initial_state_id: int,
    uniforms: Sequence[float],
    model: DenseKnownModel | None = None,
    repeats: int = 7,
    warmups: int = 1,
    rng_seed: int = 0,
    true_laws: np.ndarray | None = None,
) -> dict[str, Any]:
    """Verify three planners, then time cold-cache queries on one fixed episode.

    Simulation is performed before timing.  Timed queries follow its common
    verified state sequence, eliminating environment/oracle cost.  Component
    construction is timed, shared dense mechanics and empirical snapshots are not.
    """
    if repeats < 1 or warmups < 0:
        raise ValueError("repeats must be positive and warmups nonnegative")
    uniforms_array = np.asarray(uniforms, dtype=np.float64)
    if uniforms_array.shape != (HORIZON,) or not np.all(
        np.isfinite(uniforms_array) & (uniforms_array >= 0) & (uniforms_array < 1)
    ):
        raise ValueError("uniforms must contain H finite values in [0, 1)")
    known = model or build_dense_known_model(config.layout.c_max)
    laws = true_laws if true_laws is not None else build_dense_true_model(
        config.layout.c_max, config.layout.tier, known
    ).laws
    ambient = plan_fresh_with_model(config, snapshot, known)
    component_builder = ComponentFreshPlanner(config, snapshot, initial_state_id, known)
    component = component_builder.plan()
    ids = component.state_ids
    error = float(np.max(np.abs(component.q_values - ambient.q_values[:, ids])))
    np.testing.assert_allclose(component.q_values, ambient.q_values[:, ids], rtol=0, atol=1e-12)
    np.testing.assert_allclose(component.values, ambient.values[:, ids], rtol=0, atol=1e-12)
    np.testing.assert_array_equal(component.policy, ambient.policy[:, ids])
    trajectory = _trajectory(
        lambda h, s, plan=ambient: int(plan.policy[h, s]),
        initial_state_id, uniforms_array, known, laws
    )
    component_trajectory = _trajectory(
        component.action, initial_state_id, uniforms_array, known, laws
    )
    lazy = LazyRecursivePlanner(config, snapshot, known)
    lazy_trajectory = _trajectory(
        lambda h, s, planner=lazy: int(planner.refresh(h, s).action),
        initial_state_id, uniforms_array, known, laws,
    )
    if trajectory != component_trajectory or trajectory != lazy_trajectory:
        raise AssertionError("planner actions or trajectories differ before timing")
    for (stage, state_id), row in lazy.cached_rows.items():
        difference = float(np.max(np.abs(row.q_values - ambient.q_values[stage, state_id])))
        error = max(error, difference)
        np.testing.assert_allclose(row.q_values, ambient.q_values[stage, state_id],
                                   rtol=0, atol=1e-12)
        if int(row.action) != int(ambient.policy[stage, state_id]):
            raise AssertionError("cached greedy actions differ before timing")
    verified_lazy_rows = lazy.work.refreshed_rows

    def timed(method: str) -> float:
        start = time.perf_counter_ns()
        if method == "ambient_fresh":
            plan = plan_fresh_with_model(config, snapshot, known)
            actions = [int(plan.policy[h, s]) for h, s in
                       enumerate(trajectory["states"][:-1], start=1)]
        elif method == "component_fresh":
            plan = ComponentFreshPlanner(config, snapshot, initial_state_id, known).plan()
            actions = [int(plan.action(h, s)) for h, s in
                       enumerate(trajectory["states"][:-1], start=1)]
        else:
            learner = LazyRecursivePlanner(config, snapshot, known)
            actions = [int(learner.refresh(h, s).action) for h, s in
                       enumerate(trajectory["states"][:-1], start=1)]
        elapsed = (time.perf_counter_ns() - start) / 1e9
        if actions != trajectory["actions"]:
            raise AssertionError("timed planner did not reproduce verified actions")
        return elapsed

    arrays: dict[str, FreshPlan | ComponentFreshPlan] = {
        "ambient_fresh": ambient, "component_fresh": component,
    }
    methods: dict[str, Any] = {}
    for name in METHODS:
        if name == "lazy":
            by_stage = {h: np.asarray([s for stage, s in lazy.cached_rows if stage == h],
                                     dtype=np.int32) for h in range(1, HORIZON + 1)}
            memory = {
                "retained_value_array_payload_bytes": sum(
                    row.q_values.nbytes for row in lazy.cached_rows.values()
                ),
                "retained_python_cache_bytes_estimate": _lazy_cache_bytes(lazy),
            }
        else:
            selected = (np.arange(state_count(config.layout.c_max))
                        if name == "ambient_fresh" else ids)
            by_stage = {h: selected for h in range(1, HORIZON + 1)}
            plan = arrays[name]
            memory = {"retained_value_array_payload_bytes": sum(
                array.nbytes for array in (plan.values, plan.q_values, plan.policy)
            )}
            if name == "component_fresh":
                memory["component_construction_workspace_array_payload_bytes"] = sum(
                    array.nbytes for array in (component_builder.state_ids,
                    component_builder.rewards, component_builder.successors,
                    component_builder.labels)
                )
        methods[name] = {
            "work": _row_work(config, snapshot, known, by_stage,
                              lazy=lazy if name == "lazy" else None),
            "memory_estimates": memory,
        }
    # Do not retain the ambient verification plan throughout the lazy timings.
    del ambient, component, component_builder, lazy, arrays, plan
    rng = np.random.default_rng(rng_seed)
    for _ in range(warmups):
        for method in rng.permutation(METHODS):
            timed(str(method))
    samples: dict[str, list[float]] = {method: [] for method in METHODS}
    orders = []
    for _ in range(repeats):
        order = [str(x) for x in rng.permutation(METHODS)]
        orders.append(order)
        for method in order:
            samples[method].append(timed(method))
    for name in METHODS:
        methods[name].update({"samples_seconds": samples[name], **_summary(samples[name])})
    return {
        "equivalence": {"status": "passed", "max_absolute_q_error": error,
                        "checked_component_rows": HORIZON * len(ids),
                        "checked_lazy_rows": verified_lazy_rows,
                        "identical_actions_and_trajectories": True},
        "initial_state_id": int(initial_state_id),
        "component_state_ids": ids.tolist(),
        "trajectory": trajectory,
        "uniforms": uniforms_array.tolist(),
        "snapshot_visit_count_sha256": hashlib.sha256(snapshot.visit_counts.tobytes()).hexdigest(),
        "snapshot_category_count_sha256": hashlib.sha256(
            snapshot.category_counts.tobytes()
        ).hexdigest(),
        "physical_observations_in_snapshot": int(snapshot.visit_counts.sum()),
        "bonus_scale": config.statistical_bonus_scale,
        "episode_budget_in_confidence": config.episode_budget,
        "confidence": config.confidence,
        "warmups": warmups, "repeats": repeats, "timing_orders": orders,
        "timing_scope": "cold planner construction, Bellman planning, and H action queries",
        "excluded_from_timing": ["shared known-model construction", "snapshot construction",
                                 "simulation", "oracle evaluation", "empirical pool updates",
                                 "equivalence checks", "memory/work accounting"],
        "memory_scope": "retained value array/cache estimates plus separately labeled component "
                        "construction workspace; not peak RSS or peak allocation; excludes shared "
                        "inputs, transient backup arrays and allocator overhead",
        "shared_input_array_bytes": sum(array.nbytes for array in (
            known.rewards, known.successors, config.layout.labels,
            snapshot.visit_counts, snapshot.category_counts, snapshot.empirical_laws,
        )),
        "methods": methods,
        "paired_median_ratios": {
            "component_fresh_over_lazy": methods["component_fresh"]["median_seconds"]
            / methods["lazy"]["median_seconds"],
            "ambient_fresh_over_lazy": methods["ambient_fresh"]["median_seconds"]
            / methods["lazy"]["median_seconds"],
        },
    }


def run_runtime_experiment(
    *,
    episodes: int = 10_000,
    checkpoints: Sequence[int] = DEFAULT_CHECKPOINTS,
    seeds: Sequence[int] = DEFAULT_SEEDS,
    bonus_scales: Sequence[float] = (1.0, 0.1),
    repeats: int = 7,
    warmups: int = 1,
    c_max: int = 20,
    progress: Callable[[dict[str, Any]], None] | None = None,
) -> dict[str, Any]:
    """Train original lazy learners and probe after the requested episode counts.

    Each probe uses the next scheduled initial state and uniform vector, and
    never updates training pools.  There is no oracle/pseudo-regret evaluation.
    """
    points = sorted(set(checkpoints))
    if episodes < 1 or not points or points[0] < 1 or points[-1] > episodes:
        raise ValueError("checkpoints must lie in [1, episodes]")
    if not seeds or len(set(seeds)) != len(seeds) or any(seed < 1 for seed in seeds):
        raise ValueError("training seeds must be distinct positive integers")
    if (not bonus_scales or len(set(bonus_scales)) != len(bonus_scales)
            or any(not np.isfinite(c) or c < 0 for c in bonus_scales)):
        raise ValueError("bonus scales must be distinct, finite and nonnegative")
    if repeats < 1 or warmups < 0:
        raise ValueError("repeats must be positive and warmups nonnegative")
    started = datetime.now(UTC).isoformat()
    setup_start = time.perf_counter()
    model = build_dense_known_model(c_max)
    true_laws = build_dense_true_model(c_max, Tier.EXACT, model).laws
    layout = build_pool_layout(PoolingMode.CONTEXT_REPLAY, c_max, Tier.EXACT)
    schedule = initial_states(episodes + 1, c_max)
    setup_seconds = time.perf_counter() - setup_start
    results = []
    training_records = []
    for seed in seeds:
        uniforms = disturbance_uniforms(seed, episodes + 1)
        for scale in bonus_scales:
            pools = EmpiricalPools(layout)
            config = make_fresh_planner_config(layout, episodes, 0.05, scale)
            training_seconds = snapshot_seconds = update_seconds = 0.0
            for index in range(episodes):
                training_start = time.perf_counter()
                snapshot_start = time.perf_counter()
                snapshot = pools.snapshot()
                snapshot_seconds += time.perf_counter() - snapshot_start
                learner = LazyRecursivePlanner(config, snapshot, model)
                state_id = encode_state(schedule[index], c_max)
                observations = []
                for stage in range(1, HORIZON + 1):
                    action = learner.refresh(stage, state_id).action
                    disturbance = sample_disturbance(
                        true_laws[state_id], float(uniforms[index, stage - 1])
                    )
                    observations.append(EpisodeObservation(
                        stage, decode_state(state_id, c_max), action, disturbance
                    ))
                    state_id = int(model.successors[state_id, int(action), int(disturbance)])
                update_start = time.perf_counter()
                pools.update_after_episode(observations)
                update_seconds += time.perf_counter() - update_start
                training_seconds += time.perf_counter() - training_start
                completed = index + 1
                if completed in points:
                    record = benchmark_snapshot(
                        config, pools.snapshot(), encode_state(schedule[completed], c_max),
                        uniforms[completed], model=model, repeats=repeats, warmups=warmups,
                        rng_seed=seed * 100_003 + completed, true_laws=true_laws,
                    )
                    record.update({"seed": seed, "completed_training_episodes": completed,
                                   "probe_episode": completed + 1})
                    results.append(record)
                    if progress is not None:
                        progress(record)
            training_records.append({
                "seed": seed, "bonus_scale": scale, "training_seconds": training_seconds,
                "snapshot_construction_seconds": snapshot_seconds,
                "empirical_pool_update_seconds": update_seconds,
                "physical_observations": int(pools.visit_counts.sum()),
            })
    seed_summaries = []
    for scale in bonus_scales:
        for checkpoint in points:
            group = [record for record in results
                     if record["bonus_scale"] == scale
                     and record["completed_training_episodes"] == checkpoint]
            method_summaries = {}
            for method in METHODS:
                seed_medians = [record["methods"][method]["median_seconds"] for record in group]
                method_summaries[method] = {
                    "seed_medians_seconds": seed_medians,
                    "summary_across_seed_medians": _summary(seed_medians),
                }
            ratios = [record["paired_median_ratios"]["component_fresh_over_lazy"]
                      for record in group]
            q25, q50, q75 = np.percentile(ratios, [25, 50, 75])
            seed_summaries.append({
                "bonus_scale": scale, "completed_training_episodes": checkpoint,
                "seeds": [record["seed"] for record in group],
                "independent_seed_count": len(group), "methods": method_summaries,
                "component_fresh_over_lazy_seed_ratios": ratios,
                "paired_ratio_summary": {"median": float(q50), "q25": float(q25),
                                         "q75": float(q75), "iqr": float(q75 - q25)},
            })
    return {
        "schema_version": 1,
        "experiment": "frozen_snapshot_runtime",
        "started_utc": started, "completed_utc": datetime.now(UTC).isoformat(),
        "config": {"episodes": episodes, "checkpoints": points, "seeds": list(seeds),
                   "bonus_scales": list(bonus_scales), "repeats": repeats, "warmups": warmups,
                   "c_max": c_max, "horizon": HORIZON, "tier": "E",
                   "pooling_mode": layout.mode.value, "context_resolution": 4,
                   "failure_probability": 0.05},
        "metadata": {"python": sys.version, "numpy": np.__version__,
                     "platform": platform.platform(), "processor": platform.processor(),
                     "clock": "perf_counter_ns", "shared_setup_seconds": setup_seconds,
                     "statistical_unit": "training seed; timing repeats are not independent seeds",
                     "oracle_evaluation_performed": False,
                     "full_paper_configuration": episodes == 10_000 and c_max == 20
                     and points == list(DEFAULT_CHECKPOINTS) and tuple(seeds) == DEFAULT_SEEDS
                     and tuple(bonus_scales) == (1.0, 0.1)},
        "training": training_records,
        "seed_summaries": seed_summaries,
        "snapshots": results,
    }
