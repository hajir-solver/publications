#!/usr/bin/env python3
"""Plan or execute independent reproducible rebuttal jobs."""

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from context_replay.experiment import write_json_atomic
from context_replay.rebuttal import load_suite, run_jobs, source_fingerprint


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/rebuttal_core.yaml"))
    parser.add_argument("--output", type=Path, default=Path("results/rebuttal"))
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--manifest-only", action="store_true")
    parser.add_argument("--study", action="append")
    parser.add_argument("--split", choices=["calibration", "evaluation", "pilot"])
    parser.add_argument("--arm", action="append")
    parser.add_argument("--scale", action="append", type=float)
    parser.add_argument("--seed", action="append", type=int)
    parser.add_argument("--max-jobs", type=int)
    args = parser.parse_args()
    raw, all_jobs = load_suite(args.config)
    jobs = [
        j
        for j in all_jobs
        if (not args.study or j.study in args.study)
        and (not args.split or j.split == args.split)
        and (not args.arm or j.arm in args.arm)
        and (not args.scale or j.statistical_bonus_scale in args.scale)
        and (not args.seed or j.seed in args.seed)
    ]
    if args.max_jobs is not None:
        if args.max_jobs < 1:
            parser.error("--max-jobs must be positive")
        jobs = jobs[: args.max_jobs]
    manifest = {
        "schema_version": 1,
        "config_path": str(args.config),
        "suite": raw,
        "source_sha256": source_fingerprint(),
        "jobs": [j.to_dict() for j in all_jobs],
        "execution_selection": [j.job_id for j in jobs],
    }
    target = args.output / f"manifest_{args.config.stem}.json"
    write_json_atomic(manifest, target)
    print(
        json.dumps(
            {
                "manifest": str(target),
                "suite_jobs": len(all_jobs),
                "selected_jobs": len(jobs),
                "selected_interactions": sum(j.episodes * j.horizon for j in jobs),
            },
            indent=2,
        )
    )
    if not args.manifest_only:
        if not jobs:
            parser.error("filters select no jobs")
        run_jobs(jobs, args.output / "raw", args.workers)


if __name__ == "__main__":
    main()
