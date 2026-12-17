"""Recompute the Section V and Appendix S.7 diagnostics from per-job summaries.

All averages give each learning seed equal weight. The retained data support
checks of the reported aggregates, not reconstruction of individual transitions.
"""

import argparse
import csv
import json
import math
from pathlib import Path
from statistics import fmean

STUDY = Path(__file__).resolve().parents[1] / "context_pooling_experiments"
RESULTS = STUDY / "results/rebuttal"
CHECKPOINTS = [1, *range(100, 10_001, 100)]
SAMPLED_ROWS = 20 * len(CHECKPOINTS)


def require(condition, message):
    if not condition:
        raise ValueError(message)


def check_fraction(row, name, expected):
    """Check denominator eligibility and the stored per-job fraction."""
    numerator = int(row[name + "_numerator"])
    denominator = int(row[name + "_denominator"])
    value = row[name + "_fraction"]
    where = f"{row['job_id']}, {name}"
    require(0 <= numerator <= denominator == expected, f"Unexpected counts at {where}")
    if denominator:
        require(
            math.isclose(float(value), numerator / denominator, rel_tol=1e-12),
            f"Inconsistent fraction at {where}",
        )
    else:
        require(not value, f"Ineligible fraction at {where} must be blank")


def validate_job(row, job):
    key = row["job_id"]
    for field in ("arm", "study", "split", "seed", "tier", "resolution", "tolerance_mode"):
        require(row[field] == str(job[field]), f"{key}: manifest mismatch for {field}")
    require(
        float(row["statistical_bonus_scale"]) == job["statistical_bonus_scale"],
        f"{key}: incorrect coefficient",
    )
    # UCBVI-CH has late ceiling counters but no detailed checkpoint observations.
    detailed = row["arm"] != "ucbvi_ch"
    episodes = CHECKPOINTS if detailed else []
    n = SAMPLED_ROWS if detailed else 0
    require(
        json.loads(row["sampled_checkpoint_episodes"]) == episodes
        and int(row["sampled_checkpoint_count"]) == len(episodes)
        and int(row["sampled_rows"]) == n,
        f"{key}: incorrect checkpoint coverage",
    )
    require(
        row["late_clipping_counters_complete"] == "True"
        and int(row["late_clipping_observed_episodes"]) == 1000
        and int(row["late_clipping_window_start_episode"]) == 9001,
        f"{key}: incomplete late window",
    )
    check_fraction(row, "late_clipping", 10 * 1000)
    for name in (
        "all_actions_at_ceiling",
        "all_actions_seen",
        "absorbing_state",
        "value_optimism_violated",
        "chosen_local_optimism_violated",
    ):
        check_fraction(row, name, n)
    eligible = int(row["all_actions_seen_numerator"])
    chosen_seen = int(row["chosen_seen_rows"])
    require(
        eligible == int(row["clipping_eligible_all_seen_rows"]) and eligible <= chosen_seen <= n,
        f"{key}: inconsistent seen counts",
    )
    check_fraction(row, "clipping_changed_argmax", eligible)
    check_fraction(row, "chosen_bonus_covers_error", chosen_seen)
    require(int(row["chosen_span_fraction_of_horizon_n"]) == n, f"{key}: incorrect span count")


def summarize(rows, scale):
    group = [
        row
        for row in rows
        if row["tier"] == "E"
        and row["split"] == "evaluation"
        and row["arm"] == "nonlinear_context_replay"
        and float(row["statistical_bonus_scale"]) == scale
    ]
    require(
        sorted(int(row["seed"]) for row in group) == list(range(201, 221)),
        f"Missing or duplicate Tier E seed at c={scale}",
    )
    # Absorption contributes zero span. Remove its weight within each seed,
    # then average the seed means. Pooling all live rows would change the weights.
    spans = [float(row["chosen_span_fraction_of_horizon_mean"]) for row in group]
    absorbed = [int(row["absorbing_state_numerator"]) for row in group]
    live = [
        span * SAMPLED_ROWS / (SAMPLED_ROWS - count)
        for span, count in zip(spans, absorbed, strict=True)
    ]
    return {
        "multiplier": scale,
        "n_seeds": len(group),
        "physical_starts": len({(episode - 1) % 96 for episode in CHECKPOINTS}),
        "sampled_rows": SAMPLED_ROWS * len(group),
        "absorbing_rows": sum(absorbed),
        "mean_span_fraction": fmean(spans),
        "mean_live_span_fraction": fmean(live),
        "mean_late_ceiling_fraction": fmean(float(r["late_clipping_fraction"]) for r in group),
        "mean_action_change_fraction": fmean(
            float(r["clipping_changed_argmax_fraction"]) for r in group
        ),
        "optimism_violations": sum(int(r["value_optimism_violated_numerator"]) for r in group),
    }


def check_diagnostics():
    manifest = json.loads((RESULTS / "manifest_rebuttal_full.json").read_text("utf-8"))
    jobs = {job["job_id"]: job for job in manifest["jobs"]}
    source = RESULTS / "diagnostics_full/diagnostics_by_job.csv"
    with source.open(encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    require(
        len(rows) == len(manifest["jobs"]) == len(jobs) == 865
        and {r["job_id"] for r in rows} == jobs.keys(),
        "Incomplete or duplicate jobs",
    )
    for row in rows:
        validate_job(row, jobs[row["job_id"]])
    detailed = sum(int(row["sampled_rows"]) > 0 for row in rows)
    require(detailed == 740, "Expected 740 jobs with detailed diagnostics")
    summaries = [summarize(rows, c) for c in (0.03, 0.1, 0.25, 1.0)]
    low, high = summaries[0], summaries[-1]
    require(high["physical_starts"] == 25, "Unexpected physical coverage")
    require(
        high["sampled_rows"] == 40_400 and high["absorbing_rows"] == 19_471,
        "Unexpected Tier E sampled counts",
    )
    require(
        high["optimism_violations"] == 0 and low["optimism_violations"] == 42,
        "Unexpected optimism violation count",
    )
    for record, field, rounded in (
        (high, "mean_span_fraction", "6.82%"),
        (high, "mean_live_span_fraction", "13.16%"),
        (high, "mean_action_change_fraction", "26.78%"),
        (low, "mean_action_change_fraction", "0.25%"),
    ):
        require(f"{record[field]:.2%}" == rounded, f"{field} differs from Appendix S.7")
    print(
        f"Checked late counts in all {len(rows)} jobs. Detailed checkpoints in {detailed} jobs "
        f"cover {high['physical_starts']} of 96 physical starts. "
        f"The other {len(rows) - detailed} jobs use UCBVI-CH."
    )
    print(
        f"Tier E context replay at c=1: normalized span {high['mean_span_fraction']:.2%} "
        f"over all rows and {high['mean_live_span_fraction']:.2%} on live rows."
    )
    print(
        f"Optimism violations among {high['sampled_rows']:,} rows: "
        f"{low['optimism_violations']} at c=0.03 and {high['optimism_violations']} at c=1."
    )
    return summaries


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, help="Save Tier E diagnostics to a new CSV.")
    args = parser.parse_args()
    summaries = check_diagnostics()
    if args.output:
        args.output.parent.mkdir(exist_ok=True, parents=True)
        with args.output.open("x", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=summaries[0])
            writer.writeheader()
            writer.writerows(summaries)


if __name__ == "__main__":
    main()
