"""Verify retained experiment summaries or export Figure 1 data for a new study.

The standard verification works on a temporary copy. The export option reads
an already analyzed study and does not compare it with the archived results.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

ANALYSIS = (
    "seed_metrics",
    "group_metrics",
    "selected_scales",
    "selected_evaluation_seed_metrics",
    "selected_evaluation_metrics",
    "paired_differences",
)
REPORTS = ("exact_comparison", "main_paired_contrasts", "tier_l_comparison")
TIMING = ("timing_seed_medians", "timing_summary", "timing_paired_ratios")
FIGURE_COLUMNS = (
    "tier",
    "series",
    "c",
    "m",
    "contexts",
    "seeds",
    "metric",
    "mean",
    "ci95_low",
    "ci95_high",
)
STUDY = Path(__file__).resolve().parents[1] / "context_pooling_experiments"
FIGURE_CSV = STUDY.parent / "figure1/benchmark_results.csv"


def require(ok, message):
    if not ok:
        raise ValueError(message)


def read_csv(path):
    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def close(a, b):
    if a == b:
        return True
    try:
        return math.isclose(float(a), float(b), rel_tol=1e-12, abs_tol=1e-12)
    except (TypeError, ValueError):
        return False


def same(left, right):
    a, b = read_csv(left), read_csv(right)
    require(len(a) == len(b) > 0, f"Row count mismatch in {left}")
    for i, (x, y) in enumerate(zip(a, b, strict=True), start=2):
        require(x.keys() == y.keys(), f"Column mismatch in {left}")
        for key in x:
            require(
                close(x[key], y[key]),
                f"{left.name}, line {i}, {key}: {x[key]!r} differs from {y[key]!r}",
            )


def figure_rows(results):
    """Select the 16 Tier E and 12 Tier L estimates shown in Figure 1."""
    groups = results / "analysis_full/group_metrics.csv"
    audit = results / "environment_audit.json"
    sizes = {
        a["resolution"]: a["contexts_per_stage"]
        for a in json.loads(audit.read_text())["tier_l_tolerances"]
    }
    expected = {}
    for row in read_csv(groups):
        if row["split"] != "evaluation" or row["endpoint_episode"] != "10000":
            continue
        if row["arm"] in ("ucbvi_ch", "state_action_no_replay"):
            continue
        tier, arm, m = row["tier"], row["arm"], int(row["resolution"])
        if tier == "E":
            metric = "cumulative_pseudo_regret"
            count = "17" if arm in ("context_no_replay", "nonlinear_context_replay") else ""
        else:
            metric = "late_mean_pseudo_regret_per_episode"
            count = ""
            if arm == "nonlinear_context_replay":
                arm, count = row["tolerance_mode"], str(sizes[m])
        if row["metric"] == metric:
            key = (tier, arm, float(row["statistical_bonus_scale"]), m)
            require(key not in expected, f"Duplicate figure data {key}")
            expected[key] = dict(
                contexts=count,
                seeds=row["n_seeds"],
                metric=metric,
                mean=row["mean"],
                ci95_low=row["ci95_low"],
                ci95_high=row["ci95_high"],
            )
    exact = (
        "nonlinear_context_replay",
        "context_no_replay",
        "physical_table_replay",
        "statewise_replay",
    )
    approximate = (
        "original",
        "cell_center",
        "physical_table_replay",
        "statewise_replay",
    )
    keys = [("E", arm, c, 4) for c in (0.03, 0.1, 0.25, 1.0) for arm in exact]
    keys += [("L", arm, 0.1, m) for m in (2, 8, 14) for arm in approximate]
    require(set(expected) == set(keys), "Unexpected Figure 1 design")
    return [dict(tier=t, series=a, c=c, m=m, **expected[t, a, c, m]) for t, a, c, m in keys]


def write_figure(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=FIGURE_COLUMNS)
        writer.writeheader()
        writer.writerows(rows)


def check_repeated_references(rows):
    """A reference seed reused across three grids counts once at each endpoint."""
    groups = {}
    for record in rows:
        if record["tier"] != "L" or record["arm"] not in (
            "physical_table_replay",
            "statewise_replay",
        ):
            continue
        key = (record["arm"], record["seed"], record["endpoint_episode"])
        groups.setdefault(key, []).append(record)
    require(len(groups) == 2 * 20 * 3, "Missing Tier L reference seeds or endpoints")
    for key, copies in groups.items():
        require(
            sorted(int(r["resolution"]) for r in copies) == [2, 8, 14],
            f"Missing reference grid {key}",
        )
        for field in copies[0].keys() - {"job_id", "resolution"}:
            require(len({r[field] for r in copies}) == 1, f"Reference mismatch for {key}, {field}")
    print("Matched 40 Tier L reference jobs across all three grids and endpoints.")


def check_curves(results):
    """Link each saved curve to its job, calendar and 10,000-episode endpoint."""
    endpoints = read_csv(results / "analysis_full/seed_metrics.csv")
    check_repeated_references(endpoints)
    final = {r["job_id"]: r for r in endpoints if r["endpoint_episode"] == "10000"}
    require(len(final) == 865, "Expected 865 complete endpoints")
    checkpoints = range(1, 10001, 101)
    seen = {job: set() for job in final}
    with (results / "diagnostics_full/learningcurves_by_seed.csv").open(
        newline="", encoding="utf-8"
    ) as src:
        for row in csv.DictReader(src):
            job, k = row["job_id"], int(row["episode"])
            require(
                job in final and k in checkpoints and k not in seen[job],
                f"Invalid curve point {job}, {k}",
            )
            endpoint = final[job]
            for field in (
                "study",
                "tier",
                "split",
                "arm",
                "resolution",
                "tolerance_mode",
                "seed",
                "statistical_bonus_scale",
            ):
                require(
                    close(row[field], endpoint[field]),
                    f"Curve metadata mismatch in {job}, {field}",
                )
            total = float(row["cumulative_pseudo_regret"])
            require(
                math.isfinite(total) and close(total / k, row["mean_pseudo_regret_to_date"]),
                f"Curve mean mismatch in {job}, {k}",
            )
            if k == 10000:
                require(
                    close(total, endpoint["cumulative_pseudo_regret"]),
                    f"Curve endpoint mismatch in {job}",
                )
            seen[job].add(k)
    require(all(len(v) == len(checkpoints) for v in seen.values()), "Missing curve points")
    print("Verified all 86,500 curve points and matched 865 final endpoints.")


def check_calibration(results):
    """Compare the six final choices with the pre-evaluation selection record."""
    archived = read_csv(results / "analysis_calibration/selected_scales.csv")
    new = read_csv(results / "analysis_full/selected_scales.csv")
    by_arm = {r["arm"]: r for r in new}
    require(
        len(by_arm) == len(new) == len(archived) == 6,
        "Expected six calibration choices",
    )
    for row in archived:
        arm = row["arm"]
        current = by_arm.pop(arm)
        require(
            row.keys() == current.keys() - {"analysis_status"},
            f"Calibration fields for {arm}",
        )
        for field in row:
            require(
                close(current[field], row[field]),
                f"Calibration mismatch for {arm}, {field}",
            )
    print("Matched all six choices to the separate calibration record.")


def diagnostics(results):
    import numpy as np

    # Reproduce the reported pointwise diagnostics only from job-level summaries.
    # The historical full script additionally requires omitted episode histories.
    group_fields = (
        "study",
        "arm",
        "resolution",
        "statistical_bonus_scale",
        "tolerance_mode",
    )

    def key(row):
        return tuple(row[t] for t in group_fields)

    groups = {}
    for row in read_csv(results / "diagnostics_full/diagnostics_by_job.csv"):
        if (
            row["split"] == "evaluation"
            and row["diagnostic_scope"] == "sampled_checkpoint_rows_only"
        ):
            groups.setdefault(key(row), []).append(row)
    require(
        len(groups) == 32,
        "Expected 32 evaluation conditions with checkpoint diagnostics",
    )
    for k, rows in groups.items():
        require(sorted(int(r["seed"]) for r in rows) == list(range(201, 221)), str(k))
    rng = np.random.default_rng(0)
    summary = read_csv(results / "supplementary/diagnostic_seed_summary.csv")
    require(len(summary) == 12 * len(groups), "Incomplete diagnostic table")

    def check_grid(table, field, size):
        names = {r[field] for r in table}
        require(
            len(names) == size
            and {(key(r), r[field]) for r in table}
            == {(k, name) for k in groups for name in names},
            f"Incomplete grid of {field} records",
        )

    check_grid(summary, "metric", 12)
    for row in summary:
        metric = row["metric"]
        values = np.array([float(r[metric]) for r in groups[key(row)] if r[metric] != ""])
        n = len(values)
        require(n == int(row["n_eligible_seeds"]), metric)
        if not n:
            require(
                not any(row[t] for t in ("mean", "standard_error", "ci95_low", "ci95_high")),
                metric,
            )
            continue
        boot = values[rng.integers(0, n, size=(5000, n))].mean(axis=1)
        low, high = np.quantile(boot, (0.025, 0.975))
        require(close(values.mean(), row["mean"]), metric)
        if n > 1:
            require(close(values.std(ddof=1) / np.sqrt(n), row["standard_error"]), metric)
            require(close(low, row["ci95_low"]) and close(high, row["ci95_high"]), metric)
    counts = read_csv(results / "supplementary/diagnostic_denominators.csv")
    require(len(counts) == 9 * len(groups), "Incomplete diagnostic counts")
    check_grid(counts, "denominator", 9)
    for row in counts:
        require(int(row["n_seeds"]) == 20, "Diagnostic denominator seed count")
        field = row["denominator"]
        data = [int(r[field]) for r in groups[key(row)]]
        require(
            (min(data), max(data), sum(data))
            == tuple(
                map(
                    int,
                    (
                        row["minimum_per_seed"],
                        row["maximum_per_seed"],
                        row["total_observations"],
                    ),
                )
            ),
            field,
        )
    print("Diagnostics: 384 summaries and 288 denominator records agree with per-job results.")


def verify_files(source, destination=None):
    """Check a distribution manifest and optionally create a pristine work tree."""
    names = set()
    for line in (source / "SHA256SUMS").read_text(encoding="utf-8").splitlines():
        expected, name = line.split("  ", 1)
        rel = Path(name)
        require(
            rel.parts and not rel.is_absolute() and ".." not in rel.parts and rel not in names,
            f"Invalid or duplicate manifest entry {name}",
        )
        names.add(rel)
        path = source / rel
        require(
            path.resolve().is_relative_to(source.resolve()),
            f"Path leaves package {name}",
        )
        data = path.read_bytes()
        require(
            hashlib.sha256(data).hexdigest() == expected,
            f"Checksum mismatch for {name}",
        )
        if destination is not None:
            target = destination / rel
            target.parent.mkdir(parents=True, exist_ok=True)
            with target.open("xb") as stream:
                stream.write(data)
    require(names, "Empty checksum manifest")
    return len(names)


def verify(source, figure_csv, work):
    """Rebuild and compare the analysis before rendering from the working copy."""
    root = work / "study"
    root.mkdir()
    n = verify_files(source, root)
    require(n == 135, "Expected the compact 135-file checksum manifest")
    print(
        f"Verified {n} archived study files. Recomputing statistics and bootstrap intervals...",
        flush=True,
    )
    env = dict(
        os.environ,
        PYTHONDONTWRITEBYTECODE="1",
        PYTHONOPTIMIZE="0",
        PYTHONUTF8="1",
        MPLCONFIGDIR=str(work / "mpl"),
        MPLBACKEND="Agg",
    )

    def run(*cmd):
        # The archived drivers print long JSON reports. Keep them available on failure.
        proc = subprocess.run(
            [sys.executable, *cmd],
            cwd=root,
            check=False,
            env=env,
            text=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
        )
        if proc.returncode:
            raise RuntimeError(f"{cmd[0]} failed\n{proc.stdout.strip()}")

    results = root / "results/rebuttal"
    stored = source / "results/rebuttal"
    analysis = work / "analysis"
    run("scripts/reanalyze_compact.py", "--output-directory", str(analysis))
    for name in ANALYSIS:
        path = analysis / f"{name}.csv"
        same(path, stored / "analysis_full" / path.name)
        shutil.copyfile(path, results / "analysis_full" / path.name)
    check_calibration(results)
    # Remove old outputs only in this disposable copy. A skipped write must fail.
    outputs = [
        Path(folder) / f"{name}.csv"
        for folder, names in (("report_tables", REPORTS), ("runtime", TIMING))
        for name in names
    ]
    for path in outputs:
        (results / path).unlink()
    run("scripts/build_report_tables.py")
    run("scripts/campaign_support.py", "summarize-timing")
    for path in outputs:
        same(results / path, stored / path)
    print("Matched six analysis tables, three comparisons and three timing summaries.")
    diagnostics(results)
    check_curves(results)
    write_figure(work / "benchmark_results.csv", figure_rows(results))
    same(work / "benchmark_results.csv", figure_csv)
    print(
        "Verified all 28 Figure 1 estimates, intervals, seed counts and context counts.",
        flush=True,
    )
    return root


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("package", type=Path, nargs="?", default=STUDY, help="study directory")
    parser.add_argument(
        "figure_csv",
        type=Path,
        nargs="?",
        default=FIGURE_CSV,
        help="reference Figure 1 CSV",
    )
    parser.add_argument(
        "--export-figure",
        type=Path,
        metavar="NEW_CSV",
        help="only export the Figure 1 data for a completed study",
    )
    args = parser.parse_args()
    source = args.package.resolve()
    try:
        if args.export_figure:
            target = args.export_figure.resolve()
            if target.is_relative_to(source):
                parser.error("select an output outside the study directory")
            write_figure(target, figure_rows(source / "results/rebuttal"))
            print(f"Exported 28 Figure 1 records to {target}")
        else:
            with tempfile.TemporaryDirectory() as tmp:
                verify(source, args.figure_csv, Path(tmp).resolve())
    except (OSError, ValueError, KeyError, RuntimeError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
