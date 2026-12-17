"""Run paired runtime checks without changing the benchmark or original planners.

Tiny smoke: python scripts/run_rebuttal_runtime.py --episodes 2 --checkpoints 1 2
    --repeats 1 --warmups 0 --seed 201 --bonus-scales 1 0.1
Defaults are the full 5-seed, 10,000-episode protocol; no oracle is evaluated.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from context_replay.rebuttal_runtime import (  # noqa: E402
    DEFAULT_CHECKPOINTS,
    DEFAULT_SEEDS,
    run_runtime_experiment,
)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--episodes", type=int, default=10_000)
    parser.add_argument("--checkpoints", type=int, nargs="+")
    parser.add_argument("--repeats", type=int, default=7)
    parser.add_argument("--warmups", type=int, default=1)
    parser.add_argument("--seed", type=int, action="append", help="repeat for multiple seeds")
    parser.add_argument("--bonus-scales", type=float, nargs="+", default=[1.0, 0.1])
    parser.add_argument("--c-max", type=int, default=20, help="paper value 20")
    parser.add_argument("--output", type=Path, default=Path("outputs/rebuttal_runtime.json"))
    parser.add_argument("--overwrite", action="store_true",
                        help="explicitly replace existing output and checkpoint journal")
    args = parser.parse_args()
    checkpoints = args.checkpoints if args.checkpoints is not None else [
        point for point in DEFAULT_CHECKPOINTS if point <= args.episodes
    ] or [args.episodes]
    args.output.parent.mkdir(parents=True, exist_ok=True)
    journal_path = args.output.with_suffix(".snapshots.jsonl")
    if not args.overwrite and (args.output.exists() or journal_path.exists()):
        parser.error(
            "output or checkpoint journal exists; choose a new --output or use --overwrite"
        )
    with journal_path.open("w", encoding="utf-8") as journal:
        def progress(record):
            journal.write(json.dumps(record, allow_nan=False, sort_keys=True) + "\n")
            journal.flush()
            print(f"seed={record['seed']} c={record['bonus_scale']} "
                  f"checkpoint={record['completed_training_episodes']}: equivalence passed",
                  flush=True)

        result = run_runtime_experiment(
            episodes=args.episodes, checkpoints=checkpoints, seeds=args.seed or DEFAULT_SEEDS,
            bonus_scales=args.bonus_scales, repeats=args.repeats, warmups=args.warmups,
            c_max=args.c_max, progress=progress,
        )
    descriptor, temporary = tempfile.mkstemp(prefix=".runtime-", dir=args.output.parent)
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8") as handle:
            json.dump(result, handle, indent=2, sort_keys=True, allow_nan=False)
            handle.write("\n")
        os.replace(temporary, args.output)
    finally:
        Path(temporary).unlink(missing_ok=True)
    print(f"Wrote {args.output} and checkpoint journal {journal_path}")


if __name__ == "__main__":
    main()
