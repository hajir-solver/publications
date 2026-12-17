"""Reconstruct statistical tables from retained seed metrics, without raw episodes."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from context_replay.rebuttal import source_fingerprint
from context_replay.rebuttal_analysis import (
    JOB_FIELDS, METRIC_UNITS, SELECTION_OBJECTIVE, TIE_RULE, _write_table,
    group_metrics, load_manifest, paired_comparisons, select_calibration,
    selected_evaluation_rows,
)

EXPECTED_SOURCE = "aa35b261e4fc3225278f6d21a760a7dae2d84b93959de78cb2295db2bf7e43d0"
INTEGER_FIELDS = {
    "resolution", "episodes", "c_max", "horizon", "seed", "endpoint_episode",
    "late_window_episodes",
}
FLOAT_FIELDS = {"statistical_bonus_scale", "confidence_p", *METRIC_UNITS}
ENDPOINTS = (1000, 5000, 10000)


def require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def close(left: float, right: float, label: str) -> None:
    require(math.isclose(left, right, abs_tol=1e-8, rel_tol=1e-8), label)


def read_seed_metrics(path: Path, jobs: list[dict]) -> list[dict]:
    expected = {job["job_id"]: job for job in jobs}
    require(len(expected) == 865, "This compact package requires the full 865-job manifest")
    required = set(JOB_FIELDS) | INTEGER_FIELDS | set(METRIC_UNITS) | {"job_id", "analysis_status"}
    rows, observed = [], set()
    with path.open(newline="", encoding="utf-8") as stream:
        reader = csv.DictReader(stream)
        require(required <= set(reader.fieldnames or []), "Missing seed-metric columns")
        for line, raw in enumerate(reader, 2):
            row = dict(raw)
            require(None not in row, f"Extra CSV fields at line {line}")
            for key in INTEGER_FIELDS:
                row[key] = int(row[key])
            for key in FLOAT_FIELDS:
                row[key] = float(row[key])
                require(math.isfinite(row[key]), f"Nonfinite {key} at line {line}")
            job_id = row["job_id"]
            require(job_id in expected, f"Unplanned job {job_id}")
            job = expected[job_id]
            for key in (*JOB_FIELDS, "seed"):
                require(row[key] == job[key], f"Manifest mismatch: {job_id}/{key}")
            require(row["analysis_status"] == "complete_planned_grid", "Exploratory rows are disallowed")
            endpoint = row["endpoint_episode"]
            identity = (job_id, endpoint)
            require(identity not in observed, f"Duplicate row {identity}")
            observed.add(identity)
            require(endpoint in ENDPOINTS and endpoint <= row["episodes"], f"Bad endpoint {identity}")
            require(row["late_window_episodes"] == min(1000, endpoint), f"Bad late window {identity}")
            h = row["horizon"]
            require(-1e-8 <= row["cumulative_pseudo_regret"] <= endpoint*h+1e-8, "Regret out of bounds")
            close(row["cumulative_pseudo_regret"] / endpoint,
                  row["mean_pseudo_regret_per_episode"], f"Cumulative/mean mismatch {identity}")
            close(row["mean_pseudo_regret_per_episode"] / h,
                  row["mean_pseudo_regret_per_interaction"], f"Interaction mean mismatch {identity}")
            close(row["late_mean_pseudo_regret_per_episode"] / h,
                  row["late_mean_pseudo_regret_per_interaction"], f"Late interaction mismatch {identity}")
            close(row["mean_optimal_value"] - row["mean_policy_value"],
                  row["mean_pseudo_regret_per_episode"], f"Reward/regret mismatch {identity}")
            close(row["late_mean_optimal_value"] - row["late_mean_policy_value"],
                  row["late_mean_pseudo_regret_per_episode"], f"Late reward/regret mismatch {identity}")
            for prefix in ("mean_", "late_mean_"):
                require(-1e-8 <= row[prefix+"expected_failure_probability"] <= 1+1e-8,
                        f"Failure probability out of bounds {identity}")
                for suffix in ("policy_value", "optimal_value", "expected_squared_power", "expected_live_steps"):
                    require(-1e-8 <= row[prefix+suffix] <= h+1e-8, f"Outcome out of bounds {identity}")
            rows.append(row)
    require(observed == {(job_id, k) for job_id in expected for k in ENDPOINTS},
            "Missing or extra planned job/endpoints")
    return sorted(rows, key=lambda row: (row["job_id"], row["endpoint_episode"]))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=Path("results/rebuttal/manifest_rebuttal_full.json"))
    parser.add_argument("--seed-metrics", type=Path, default=Path("results/rebuttal/analysis_full/seed_metrics.csv"))
    parser.add_argument("--output-directory", type=Path, required=True)
    parser.add_argument("--paired-seeds", action="store_true", help="Also write the regenerable large paired-seed table")
    args = parser.parse_args()
    out = args.output_directory.resolve()
    for input_path in (args.manifest.resolve(), args.seed_metrics.resolve()):
        require(out != input_path and out not in input_path.parents, "Output directory would contain an input")
    require(not out.exists() or (out.is_dir() and not any(out.iterdir())), "Output must be a new or empty directory")
    manifest_data = json.loads(args.manifest.read_text())
    require(source_fingerprint() == manifest_data.get("source_sha256") == EXPECTED_SOURCE,
            "Frozen source and manifest fingerprints must agree")
    jobs = load_manifest(args.manifest)
    rows = read_seed_metrics(args.seed_metrics, jobs)
    selections = select_calibration(rows, jobs)
    selected = selected_evaluation_rows(rows, selections)
    seed_pairs, pairs = paired_comparisons(rows)
    calibrated_seed_pairs, calibrated_pairs = paired_comparisons(selected, calibrated=True)
    tables = {
        "seed_metrics": rows,
        "group_metrics": group_metrics(rows),
        "selected_scales": [{**row, "analysis_status": "complete_planned_grid"} for row in selections],
        "selected_evaluation_seed_metrics": selected,
        "selected_evaluation_metrics": group_metrics(selected),
        "paired_differences": pairs + calibrated_pairs,
    }
    if args.paired_seeds:
        tables["paired_seed_differences"] = seed_pairs + calibrated_seed_pairs
    out.mkdir(parents=True, exist_ok=True)
    for name, table in tables.items():
        _write_table(out / f"{name}.csv", table)
    metadata = {
        "analysis_status": "complete_summary_grid_reanalysis",
        "expected_jobs": len(jobs), "retained_seed_metric_rows": len(rows),
        "endpoints": list(ENDPOINTS), "source_sha256": EXPECTED_SOURCE,
        "input_manifest_sha256": hashlib.sha256(args.manifest.read_bytes()).hexdigest(),
        "input_seed_metrics_sha256": hashlib.sha256(args.seed_metrics.read_bytes()).hexdigest(),
        "selection_objective": SELECTION_OBJECTIVE, "tie_rule": TIE_RULE,
        "evaluation_used_for_selection": False,
        "bootstrap_samples": 5000, "bootstrap_seed": 0,
        "raw_episodes_revalidated": False,
        "scope": "Recomputed statistics from retained seed summaries; no learning or raw-episode audit performed.",
        "tables": {name: len(table) for name, table in tables.items()},
    }
    (out / "reanalysis_metadata.json").write_text(json.dumps(metadata, indent=2)+"\n")
    print(json.dumps(metadata, indent=2))


if __name__ == "__main__":
    main()
