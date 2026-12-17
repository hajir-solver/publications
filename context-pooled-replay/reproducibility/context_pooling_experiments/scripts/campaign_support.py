"""Execution bookkeeping and cross-file timing summaries; frozen src/ is untouched."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import statistics
import sys
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np

from context_replay.rebuttal import load_suite, source_fingerprint, validate_complete

EXPECTED_SOURCE = "aa35b261e4fc3225278f6d21a760a7dae2d84b93959de78cb2295db2bf7e43d0"
ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "results/rebuttal"
METHODS = ("ambient_fresh", "component_fresh", "lazy")


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")


def write_csv(path, rows):
    fields = list(dict.fromkeys(key for row in rows for key in row))
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def coverage(require_complete=False):
    assert source_fingerprint() == EXPECTED_SOURCE
    _, jobs = load_suite(ROOT / "configs/rebuttal_full.yaml")
    expected = {job.job_id: job for job in jobs}
    paths = sorted((OUTPUT / "raw").glob("*.json"))
    complete, invalid, checksums, durations = [], [], {}, defaultdict(list)
    for path in paths:
        job = expected.get(path.stem)
        if job is None or not validate_complete(path, job, EXPECTED_SOURCE):
            invalid.append(str(path.relative_to(ROOT)))
            continue
        raw = json.loads(path.read_text())
        complete.append(job)
        checksums[str(path.relative_to(ROOT))] = hashlib.sha256(path.read_bytes()).hexdigest()
        duration = raw["summary"].get("runtime_seconds")
        if duration is not None:
            durations[(job.study, job.arm, job.statistical_bonus_scale)].append(duration)
    completed_ids = {job.job_id for job in complete}
    missing = sorted(set(expected) - completed_ids)
    counts = Counter((job.study, job.split, job.arm) for job in complete)
    result = {
        "status": "complete_planned_grid" if not missing and not invalid else "incomplete",
        "expected_jobs": len(jobs), "completed_jobs": len(complete),
        "missing_job_ids": missing, "invalid_or_unplanned_files": invalid,
        "source_sha256": EXPECTED_SOURCE,
        "counts": [{"study": k[0], "split": k[1], "arm": k[2], "completed": v}
                   for k, v in sorted(counts.items())],
        "observed_runtime_seconds": [
            {"study": k[0], "arm": k[1], "coefficient": k[2], "n_jobs": len(v),
             "mean": statistics.fmean(v), "minimum": min(v), "maximum": max(v)}
            for k, v in sorted(durations.items())],
        "raw_sha256": checksums,
    }
    write_json(OUTPUT / "coverage_summary.json", result)
    print(json.dumps({k: result[k] for k in
                      ("status", "expected_jobs", "completed_jobs", "counts", "observed_runtime_seconds")}, indent=2))
    if require_complete:
        assert result["status"] == "complete_planned_grid", "learning grid incomplete"
    return result


def core_view():
    """Manifest-filtered links permit strict core analysis after a resumed full run."""
    manifest = json.loads((OUTPUT / "manifest_rebuttal_core.json").read_text())
    directory = OUTPUT / "core_raw_view"
    directory.mkdir(exist_ok=True)
    expected = {job["job_id"] for job in manifest["jobs"]}
    assert len(expected) == 160
    assert all(path.stem in expected for path in directory.glob("*.json"))
    for job_id in sorted(expected):
        original = OUTPUT / "raw" / f"{job_id}.json"
        assert original.is_file(), f"Missing core result: {job_id}"
        link = directory / original.name
        if link.is_symlink():
            assert link.resolve() == original.resolve()
        elif link.exists():
            raise ValueError(f"Unexpected non-link in core view: {link}")
        else:
            link.symlink_to(Path("../raw") / original.name)
    print(directory)


def validate_timing(path, seed, coefficient):
    raw = json.loads(path.read_text())
    assert raw["schema_version"] == 1 and raw["experiment"] == "frozen_snapshot_runtime"
    expected = {"episodes": 10000, "horizon": 20, "c_max": 20,
                "seeds": [seed], "bonus_scales": [coefficient],
                "checkpoints": [100, 1000, 10000], "repeats": 7, "warmups": 1,
                "tier": "E", "context_resolution": 4}
    assert all(raw["config"].get(k) == v for k, v in expected.items()), path
    assert raw.get("completed_utc")
    assert len(raw["snapshots"]) == 3
    assert {r["completed_training_episodes"] for r in raw["snapshots"]} == {100, 1000, 10000}
    assert len(raw["training"]) == 1 and raw["training"][0]["physical_observations"] == 200000
    for record in raw["snapshots"]:
        assert record["seed"] == seed and record["bonus_scale"] == coefficient
        assert record["episode_budget_in_confidence"] == 10000
        assert record["repeats"] == 7 and record["warmups"] == 1
        assert record["equivalence"]["status"] == "passed"
        assert record["equivalence"]["identical_actions_and_trajectories"] is True
        assert record["physical_observations_in_snapshot"] == 20 * record["completed_training_episodes"]
        for method in METHODS:
            samples = record["methods"][method]["samples_seconds"]
            assert len(samples) == 7 and all(np.isfinite(v) and v > 0 for v in samples)
            assert np.isclose(statistics.median(samples), record["methods"][method]["median_seconds"])
    return raw


def summarize_timing():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    directory = OUTPUT / "runtime"
    assert (directory / "source_sha256.txt").read_text().strip() == EXPECTED_SOURCE
    rows, files = [], []
    for seed in range(201, 206):
        for coefficient, label in ((1.0, "1"), (0.1, "0.1")):
            path = directory / f"seed{seed}_c{label}.json"
            raw = validate_timing(path, seed, coefficient)
            files.append({"path": str(path.relative_to(ROOT)),
                          "sha256": hashlib.sha256(path.read_bytes()).hexdigest()})
            for record in raw["snapshots"]:
                for method in METHODS:
                    data = record["methods"][method]
                    rows.append({"seed": seed, "coefficient": coefficient,
                                 "checkpoint": record["completed_training_episodes"],
                                 "method": method,
                                 "median_seconds": statistics.median(data["samples_seconds"]),
                                 "evaluated_rows": data["work"]["computed_rows"],
                                 **data["memory_estimates"]})
    write_csv(directory / "timing_seed_medians.csv", rows)
    rng = np.random.default_rng(0)

    def summary(values):
        values = np.asarray(values, dtype=float)
        assert len(values) == 5
        boot = values[rng.integers(0, 5, size=(5000, 5))].mean(axis=1)
        low, high = np.quantile(boot, [0.025, 0.975])
        return {"n_seeds": 5, "mean": float(values.mean()),
                "median": float(np.median(values)),
                "standard_error": float(values.std(ddof=1) / np.sqrt(5)),
                "ci95_low": float(low), "ci95_high": float(high)}

    aggregated, ratios = [], []
    for coefficient in (1.0, 0.1):
        for checkpoint in (100, 1000, 10000):
            group = [r for r in rows if r["coefficient"] == coefficient and r["checkpoint"] == checkpoint]
            for method in METHODS:
                method_rows = [r for r in group if r["method"] == method]
                assert {r["seed"] for r in method_rows} == set(range(201, 206))
                aggregated.append({"coefficient": coefficient, "checkpoint": checkpoint,
                                   "method": method,
                                   **summary([r["median_seconds"] for r in method_rows]),
                                   "mean_evaluated_rows": statistics.fmean(r["evaluated_rows"] for r in method_rows)})
            indexed = {(r["seed"], r["method"]): r for r in group}
            for baseline in ("ambient_fresh", "component_fresh"):
                values = [indexed[seed, baseline]["median_seconds"] /
                          indexed[seed, "lazy"]["median_seconds"] for seed in range(201, 206)]
                ratios.append({"coefficient": coefficient, "checkpoint": checkpoint,
                               "ratio": f"{baseline}_over_lazy", **summary(values)})
    write_csv(directory / "timing_summary.csv", aggregated)
    write_csv(directory / "timing_paired_ratios.csv", ratios)
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.5), sharey=True, constrained_layout=True)
    for ax, coefficient in zip(axes, (1.0, 0.1), strict=True):
        for method in METHODS:
            group = [r for r in aggregated if r["coefficient"] == coefficient and r["method"] == method]
            x = [r["checkpoint"] for r in group]
            y = np.array([r["mean"] * 1000 for r in group])
            ax.plot(x, y, "o-", label=method.replace("_", " "))
            ax.fill_between(x, [r["ci95_low"] * 1000 for r in group],
                            [r["ci95_high"] * 1000 for r in group], alpha=.15)
        ax.set(xscale="log", yscale="log", xlabel="Completed training episodes",
               title=f"Statistical coefficient {coefficient:g}")
        ax.grid(alpha=.2)
    axes[0].set_ylabel("Planning + action queries (ms)")
    axes[1].legend(fontsize=8)
    fig.suptitle("Mean of five seed medians with pointwise 95% bootstrap intervals\n"
                 "Seven timing repeats per snapshot; both axes logarithmic", fontsize=11)
    fig.savefig(directory / "timing_summary.png", dpi=180)
    fig.savefig(directory / "timing_summary.pdf")
    plt.close(fig)
    write_json(directory / "timing_coverage.json", {
        "status": "complete_planned_grid", "training_runs": 10, "snapshots": 30,
        "seeds_per_coefficient_checkpoint": 5, "all_equivalence_checks": "passed",
        "source_sha256": EXPECTED_SOURCE, "files": files,
        "aggregation": "Median of seven repeats within each snapshot; mean, SE, percentile bootstrap 95% CI across five independent seed medians. Ratios are paired by seed.",
        "timing_scope": "Checkpoint cold planner construction, Bellman planning and H action queries; excludes simulation, oracle evaluation, snapshot construction and empirical-law updates.",
        "memory_scope": "Retained-array/cache estimates, not measured peak RSS.",
    })
    print("Validated ten timing runs, thirty snapshots, and five seeds per condition.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("coverage", "final-coverage", "core-view", "validate-timing", "summarize-timing"))
    parser.add_argument("--file", type=Path)
    parser.add_argument("--seed", type=int)
    parser.add_argument("--coefficient", type=float)
    args = parser.parse_args()
    if args.mode in ("coverage", "final-coverage"):
        coverage(args.mode == "final-coverage")
        if args.mode == "final-coverage":
            from quiet_timing_gate import wait_for_quiet
            wait_for_quiet(OUTPUT)
    elif args.mode == "core-view":
        core_view()
    elif args.mode == "validate-timing":
        validate_timing(args.file, args.seed, args.coefficient)
    else:
        summarize_timing()


if __name__ == "__main__":
    main()
