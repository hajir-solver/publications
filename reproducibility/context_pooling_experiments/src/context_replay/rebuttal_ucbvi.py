"""Stationary, known-reward UCBVI-CH external baseline.

Reference: Azar, Osband and Munos (ICML 2017), Algorithms 1--3,
https://proceedings.mlr.press/v70/azar17a/azar17a.pdf . We implement the
algorithm's ``L = log(5*S*A*T/p)`` (the theorem statement uses a different
logarithm), ``b = c*7*H*L/sqrt(N(s,a))``, global cap H, and monotone Q updates.
``c=1`` is the published bonus; other coefficients are empirical calibrations.

Counts pool observations across stages. Only actually observed (s,a,s') triples
enter the empirical transition model. In particular the planner receives no
disturbance labels, replay successors, context map, or true transition laws.
The benchmark adapter uses those quantities solely to simulate and evaluate.
Unvisited pairs remain optimistic even at the last stage or failure state.
"""

from __future__ import annotations

import hashlib
import time
from collections.abc import Callable, Iterable, Iterator
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from typing import Any

import numpy as np

from context_replay.config import ACTION_VALUES, HORIZON
from context_replay.dense import build_dense_known_model, build_dense_true_model
from context_replay.dynamics import is_suppressed
from context_replay.encodings import Action, Disturbance, LiveState, decode_state, encode_state
from context_replay.evaluation import DenseEpisodePolicy, TruePolicyEvaluator
from context_replay.experiment import ExperimentConfig, OutputMode
from context_replay.features import width_cm
from context_replay.laws import sample_disturbance
from context_replay.oracle import solve_true_model
from context_replay.rebuttal_diagnostics import ControlPolicyEvaluator
from context_replay.schedules import disturbance_uniforms, initial_states

Transition = tuple[int, int, int]


@dataclass(frozen=True, slots=True)
class UCBVIPlan:
    """Immutable policy/value snapshot; executed stages are indexed 1 through H."""

    q_values: np.ndarray
    values: np.ndarray
    actions: np.ndarray


class UCBVIPlanner:
    """Sparse empirical transitions and vectorized finite-horizon backups.

    Sparse storage grows with distinct observed triples, without presuming a
    bound on the number of possible successors. Dense storage is O(H*S*A),
    rather than O(S*S*A). Call ``plan`` once before each episode and ``update``
    once after it. Tie breaking is the input reward table's action order.
    """

    def __init__(
        self,
        rewards: np.ndarray,
        *,
        horizon: int = HORIZON,
        episodes: int,
        confidence_p: float = 0.05,
        bonus_scale: float = 1.0,
    ) -> None:
        rewards = np.asarray(rewards, dtype=np.float64)
        if rewards.ndim != 2 or min(rewards.shape) < 1:
            raise ValueError("rewards must be a nonempty [states, actions] table")
        if not np.all(np.isfinite(rewards)) or np.any((rewards < 0) | (rewards > 1)):
            raise ValueError("known rewards must be finite and in [0, 1]")
        for value, name in ((horizon, "horizon"), (episodes, "episodes")):
            if isinstance(value, bool) or not isinstance(value, (int, np.integer)) or value < 1:
                raise ValueError(f"{name} must be a positive integer")
        if not np.isfinite(confidence_p) or not 0 < confidence_p < 1:
            raise ValueError("confidence_p must lie in (0, 1)")
        if not np.isfinite(bonus_scale) or bonus_scale < 0:
            raise ValueError("bonus_scale must be finite and nonnegative")
        self.rewards = rewards.copy()
        self.rewards.setflags(write=False)
        self.states, self.action_count = rewards.shape
        self.horizon = int(horizon)
        self.episodes = int(episodes)
        self.confidence_p = float(confidence_p)
        self.bonus_scale = float(bonus_scale)
        self.total_steps = self.horizon * self.episodes
        self.log_factor = float(np.log(5 * self.states * self.action_count
                                       * self.total_steps / self.confidence_p))
        self.bonus_numerator = self.bonus_scale * 7 * self.horizon * self.log_factor
        self._visits = np.zeros((self.states, self.action_count), dtype=np.int64)
        self._previous_q = np.full(
            (self.horizon + 1, self.states, self.action_count),
            float(self.horizon),
        )
        self._previous_q[0] = 0.0
        self._edge_lookup: dict[tuple[int, int], int] = {}
        self._edge_rows = np.empty(64, dtype=np.int64)
        self._edge_successors = np.empty(64, dtype=np.int64)
        self._edge_counts = np.zeros(64, dtype=np.int64)
        self._edges = 0
        self.plans_computed = 0

    @property
    def visit_counts(self) -> np.ndarray:
        """Read-only copy of stationary [state, action] physical counts."""
        counts = self._visits.copy()
        counts.setflags(write=False)
        return counts

    @property
    def observed_transition_count(self) -> int:
        """Number of distinct observed (state, action, successor) triples."""
        return self._edges

    def count(self, state: int, action: int) -> int:
        """Return a pair's visit count without copying the whole table."""
        self._validate_id(state, self.states, "state")
        self._validate_id(action, self.action_count, "action")
        return int(self._visits[state, action])

    def update(self, transitions: Iterable[Transition]) -> None:
        """Add physical observations after an episode; validation is atomic."""
        batch = tuple(transitions)
        for state, action, successor in batch:
            self._validate_id(state, self.states, "state")
            self._validate_id(action, self.action_count, "action")
            self._validate_id(successor, self.states, "successor")
        for state, action, successor in batch:
            row = int(state) * self.action_count + int(action)
            key = (row, int(successor))
            edge = self._edge_lookup.get(key)
            if edge is None:
                if self._edges == len(self._edge_rows):
                    capacity = 2 * len(self._edge_rows)
                    for name in ("_edge_rows", "_edge_successors", "_edge_counts"):
                        old = getattr(self, name)
                        new = np.zeros(capacity, dtype=old.dtype)
                        new[:self._edges] = old[:self._edges]
                        setattr(self, name, new)
                edge = self._edges
                self._edges += 1
                self._edge_lookup[key] = edge
                self._edge_rows[edge] = row
                self._edge_successors[edge] = successor
            self._edge_counts[edge] += 1
            self._visits[state, action] += 1

    def plan(self) -> UCBVIPlan:
        """Perform the published monotone Bellman updates on the frozen history."""
        counts = self._visits.ravel()
        visited = counts > 0
        bonus = np.full(len(counts), float(self.horizon))
        bonus[visited] = self.bonus_numerator / np.sqrt(counts[visited])
        rows = self._edge_rows[:self._edges]
        successors = self._edge_successors[:self._edges]
        probabilities = self._edge_counts[:self._edges] / counts[rows]
        values = np.zeros((self.horizon + 2, self.states))
        actions = np.zeros((self.horizon + 1, self.states), dtype=np.int64)
        q_values = self._previous_q.copy()
        for stage in range(self.horizon, 0, -1):
            continuation = np.bincount(
                rows,
                weights=probabilities * values[stage + 1, successors],
                minlength=len(counts),
            )
            candidate = self.rewards.ravel() + continuation + bonus
            candidate[~visited] = self.horizon
            np.minimum(candidate, self.horizon, out=candidate)
            np.minimum(q_values[stage].ravel(), candidate, out=q_values[stage].ravel())
            actions[stage] = np.argmax(q_values[stage], axis=1)
            values[stage] = np.max(q_values[stage], axis=1)
        # Own this array as the previous iterate; never mutate returned snapshots.
        self._previous_q = q_values
        for array in (q_values, values, actions):
            array.setflags(write=False)
        self.plans_computed += 1
        return UCBVIPlan(q_values, values, actions)

    def train(
        self,
        rollout: Callable[[UCBVIPlan, int], Iterable[Transition]],
        *,
        episodes: int | None = None,
    ) -> Iterator[UCBVIPlan]:
        """Yield frozen plans after callback rollouts and end-of-episode updates.

        The callback receives a plan and zero-based episode index. It is solely
        responsible for environment interaction and must return actual triples.
        This generic loop does not receive a model or a disturbance alphabet.
        """
        count = self.episodes if episodes is None else episodes
        if isinstance(count, bool) or not isinstance(count, (int, np.integer)) or count < 1:
            raise ValueError("training episodes must be a positive integer")
        for episode in range(count):
            plan = self.plan()
            self.update(rollout(plan, episode))
            yield plan

    @staticmethod
    def _validate_id(value: int, upper: int, name: str) -> None:
        if isinstance(value, bool) or not isinstance(value, (int, np.integer)):
            raise ValueError(f"{name} must be an integer ID")
        if not 0 <= value < upper:
            raise ValueError(f"{name} ID must lie in [0, {upper})")


def run_ucbvi_job(
    config: ExperimentConfig,
    raw_config: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Run one external-baseline seed with the existing experiment schema.

    ``config.arms`` is only a placeholder required by ExperimentConfig and is
    ignored. The sole returned arm is ``ucbvi_ch``. Simulator/oracle tables never
    enter UCBVIPlanner; only their known rewards and observed triples do.
    """
    if config.episodes < 1:
        raise ValueError("episodes must be positive")
    started = datetime.now(UTC)
    clock = time.perf_counter()
    schedule = initial_states(config.episodes, config.c_max)
    uniforms = disturbance_uniforms(config.seed, config.episodes)
    known = build_dense_known_model(config.c_max)
    true_model = build_dense_true_model(config.c_max, config.tier, known)
    oracle = solve_true_model(config.c_max, config.tier, known, true_model.laws)
    learner = UCBVIPlanner(
        known.rewards,
        episodes=config.episodes,
        confidence_p=config.confidence_p,
        bonus_scale=config.statistical_bonus_scale,
    )
    episode_records: list[dict[str, Any]] = []
    cumulative_regret = 0.0
    failure_id = learner.states - 1
    for index, initial_state in enumerate(schedule):
        episode_clock = time.perf_counter()
        planning_clock = time.perf_counter()
        plan = learner.plan()
        planning_seconds = time.perf_counter() - planning_clock
        policy = DenseEpisodePolicy(config.c_max, plan.actions)
        evaluation_clock = time.perf_counter()
        evaluator = TruePolicyEvaluator(policy, config.tier, known, true_model.laws)
        evaluation = evaluator.evaluate_episode(oracle, initial_state)
        control_evaluation = ControlPolicyEvaluator(policy, true_model).evaluate(initial_state)
        evaluation_seconds = time.perf_counter() - evaluation_clock
        rollout_clock = time.perf_counter()
        state_id = encode_state(initial_state, config.c_max)
        transitions: list[Transition] = []
        state_ids, actions, disturbances, rewards = [], [], [], []
        live_widths: list[float] = []
        zero_count_actions = clipped = suppressed_stages = 0
        first_suppression_stage = None
        failure_entered = False
        for stage in range(1, HORIZON + 1):
            action = int(plan.actions[stage, state_id])
            state_ids.append(state_id)
            zero_count_actions += int(learner.count(state_id, action) == 0)
            if stage <= HORIZON // 2:
                clipped += int(np.all(np.isclose(
                    plan.q_values[stage, state_id], HORIZON, rtol=0, atol=1e-12,
                )))
            if state_id != failure_id:
                live_state = decode_state(state_id, config.c_max)
                assert isinstance(live_state, LiveState)
                live_widths.append(width_cm(live_state.width))
                if is_suppressed(live_state):
                    suppressed_stages += 1
                    if first_suppression_stage is None:
                        first_suppression_stage = stage
            # These tables are the simulator, not the learned transition model.
            disturbance = sample_disturbance(true_model.laws[state_id], uniforms[index, stage - 1])
            successor = int(known.successors[state_id, action, int(disturbance)])
            failure_entered |= state_id != failure_id and successor == failure_id
            transitions.append((state_id, action, successor))
            actions.append(action)
            disturbances.append(int(disturbance))
            rewards.append(float(known.rewards[state_id, action]))
            state_id = successor
        learner.update(transitions)
        rollout_seconds = time.perf_counter() - rollout_clock
        cumulative_regret += evaluation.pseudo_regret
        digest = hashlib.sha256()
        for items, dtype in ((state_ids, np.int32), (actions, np.int8),
                             (disturbances, np.int8), (uniforms[index], np.float64)):
            digest.update(np.asarray(items, dtype=dtype).tobytes())
        record = {
            "episode": index + 1,
            "initial_state_id": evaluation.initial_state_id,
            "optimal_value": evaluation.optimal_value,
            "policy_value": evaluation.policy_value,
            "expected_failure_probability": control_evaluation.failure_probability,
            "expected_squared_power": control_evaluation.expected_squared_power,
            "expected_live_steps": control_evaluation.expected_live_steps,
            "pseudo_regret": evaluation.pseudo_regret,
            "cumulative_pseudo_regret": cumulative_regret,
            "failure_entered": bool(failure_entered),
            "suppressed_stages": suppressed_stages,
            "first_suppression_stage": first_suppression_stage,
            "total_power": float(sum(ACTION_VALUES[action] for action in actions)),
            "mean_live_width_cm": float(np.mean(live_widths)) if live_widths else None,
            "realized_return": float(sum(rewards)),
            "zero_count_actions": zero_count_actions,
            "zero_count_action_fraction": zero_count_actions / HORIZON,
            "action_counts": np.bincount(actions, minlength=len(Action)).tolist(),
            "disturbance_counts": np.bincount(disturbances, minlength=len(Disturbance)).tolist(),
            "trajectory_digest": digest.hexdigest(),
            "early_stage_all_actions_clipped": clipped,
            "early_stage_physical_decisions": HORIZON // 2,
            "learner_work": {"refreshed_rows": HORIZON * learner.states,
                             "observed_transition_triples": learner.observed_transition_count},
            "evaluation_work": asdict(evaluation.work),
            "control_evaluation_work": {
                "value_rows": control_evaluation.evaluation_value_rows,
                "policy_rows": control_evaluation.evaluation_policy_rows,
            },
            "runtime_seconds": {"planning": planning_seconds, "evaluation": evaluation_seconds,
                                "rollout": rollout_seconds,
                                "total": time.perf_counter() - episode_clock},
        }
        if config.output_mode is OutputMode.DETAILED:
            record.update({"state_ids": state_ids, "actions": actions,
                           "disturbances": disturbances, "rewards": rewards,
                           "uniforms": uniforms[index].tolist()})
        episode_records.append(record)
    counts = learner.visit_counts
    physical_visits = int(counts.sum())
    if physical_visits != config.episodes * HORIZON:
        raise RuntimeError("UCBVI physical visit totals do not equal K*H")
    window = episode_records[-min(1000, len(episode_records)):]
    summary = {
        "physical_visits": physical_visits,
        "final_cumulative_pseudo_regret": cumulative_regret,
        "mean_final_1000_pseudo_regret": float(np.mean([r["pseudo_regret"] for r in window])),
        "runtime_seconds": time.perf_counter() - clock,
        "final_nonzero_pools": int(np.count_nonzero(counts)),
        "action_counts": np.sum([r["action_counts"] for r in episode_records], axis=0).tolist(),
        "disturbance_counts": np.sum(
            [r["disturbance_counts"] for r in episode_records], axis=0,
        ).tolist(),
        "late_early_stage_all_actions_clipped_fraction": (
            sum(r["early_stage_all_actions_clipped"] for r in window)
            / sum(r["early_stage_physical_decisions"] for r in window)
        ),
        "final_visit_counts_digest": hashlib.sha256(counts.tobytes()).hexdigest(),
        "observed_transition_triples": learner.observed_transition_count,
    }
    configuration = {
        "source": "Azar, Osband and Munos (2017), Algorithms 1--3",
        "source_url": "https://proceedings.mlr.press/v70/azar17a/azar17a.pdf",
        "bonus_formula": "c * 7 * H * log(5*S*A*T/p) / sqrt(N(s,a))",
        "log_factor": learner.log_factor,
        "bonus_numerator": learner.bonus_numerator,
        "statistical_bonus_scale": learner.bonus_scale,
        "counts": "stationary state-action counts pooled across stages",
        "clipping": "global H cap and minimum with previous episode Q",
        "unseen_pairs": "Q=H at every stage, including terminal stage and failure state",
        "transition_information": "observed next states only; no disturbance labels or replay map",
    }
    resolved = {**asdict(config), "tier": config.tier.value, "arms": ["ucbvi_ch"],
                "output_mode": config.output_mode.value, "horizon": HORIZON,
                "action_order": list(ACTION_VALUES)}
    return {
        "schema_version": 2,
        "status": "completed",
        "output_mode": config.output_mode.value,
        "trajectory_digest_algorithm": "sha256",
        "config": raw_config if raw_config is not None else resolved,
        "resolved": resolved,
        "metadata": {"started_utc": started.isoformat(),
                     "completed_utc": datetime.now(UTC).isoformat(),
                     "runtime_seconds": time.perf_counter() - clock,
                     "validation": {"status": "passed", "checks": {
                         "physical_visit_totals": physical_visits == config.episodes * HORIZON,
                         "finite_pseudo_regret": all(np.isfinite(r["pseudo_regret"])
                                                     for r in episode_records),
                     }}},
        "arms": [{"arm": "ucbvi_ch", "pooling_mode": "stationary_state_action",
                  "stationary_pairs": learner.states * learner.action_count,
                  "confidence": configuration, "episodes": episode_records, "summary": summary}],
    }
