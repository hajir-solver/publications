#!/usr/bin/env python3
"""Enumerate mismatch tolerances and exact oracle/constant-action reference outcomes."""

import argparse
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import numpy as np

from context_replay.config import HORIZON
from context_replay.encodings import Action, encode_state
from context_replay.evaluation import DenseEpisodePolicy, TruePolicyEvaluator
from context_replay.experiment import write_json_atomic
from context_replay.laws import Tier
from context_replay.rebuttal import benchmark_models
from context_replay.rebuttal_diagnostics import ControlPolicyEvaluator, audit_tier_l_tolerances
from context_replay.schedules import initial_states


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--initial-episodes", type=int, default=10000)
    parser.add_argument(
        "--output", type=Path, default=Path("results/rebuttal/environment_audit.json")
    )
    args = parser.parse_args()
    if args.initial_episodes < 1:
        parser.error("initial-episodes must be positive")
    distribution = Counter(encode_state(s, 20) for s in initial_states(args.initial_episodes, 20))
    references = []
    for tier in ("E", "L"):
        known, true, oracle = benchmark_models(tier)
        count = len(known.rewards)
        policies = {"oracle": DenseEpisodePolicy(20, oracle.policy)}
        for action in Action:
            policies[f"constant_power_{action.power:g}"] = DenseEpisodePolicy(
                20, np.full((HORIZON + 1, count), int(action), dtype=np.int8)
            )
        for name, policy in policies.items():
            values = TruePolicyEvaluator(policy, Tier(tier), known, true.laws)
            controls = ControlPolicyEvaluator(policy, true)
            rows = []
            for state_id, frequency in distribution.items():
                metrics = controls.evaluate(state_id)
                rows.append(
                    (frequency, args.initial_episodes, values.initial_value(state_id), metrics)
                )
            references.append(
                {
                    "tier": tier,
                    "policy": name,
                    "mean_return": sum(n / K * v for n, K, v, c in rows),
                    "failure_probability": sum(
                        n / K * c.failure_probability for n, K, v, c in rows
                    ),
                    "expected_squared_power": sum(
                        n / K * c.expected_squared_power for n, K, v, c in rows
                    ),
                    "expected_live_steps": sum(
                        n / K * c.expected_live_steps for n, K, v, c in rows
                    ),
                }
            )
            print(tier, name, references[-1], flush=True)
    result = {
        "status": "completed",
        "initial_schedule_episodes": args.initial_episodes,
        "distinct_initial_states": len(distribution),
        "reference_outcomes": references,
        "tier_l_tolerances": audit_tier_l_tolerances(),
        "reward_scale": (
            "Per-stage reward in [0,1]; episode return in [0,20]. "
            "Power excludes absorbing-state actions."
        ),
    }
    write_json_atomic(result, args.output)
    print(f"Wrote {args.output}")


if __name__ == "__main__":
    main()
