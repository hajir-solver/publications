"""Compact reviewer-facing tables derived only from the strict completed analysis."""

import csv
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results/rebuttal"
METRICS = {
    "cumulative_pseudo_regret": "cumulative_regret",
    "late_mean_pseudo_regret_per_episode": "final_1000_regret_per_episode",
    "late_mean_policy_value": "final_1000_expected_return",
    "late_mean_optimal_value": "final_1000_optimal_return",
    "late_mean_expected_failure_probability": "final_1000_failure_probability",
    "late_mean_expected_squared_power": "final_1000_live_squared_power",
    "late_mean_expected_live_steps": "final_1000_live_steps",
}


def read(name):
    with (OUT / "analysis_full" / name).open() as stream:
        return list(csv.DictReader(stream))


def write(path, rows):
    fields = list(dict.fromkeys(k for row in rows for k in row))
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def main():
    meta = json.loads((OUT / "analysis_full/analysis_metadata.json").read_text())
    assert meta["analysis_status"] == "complete_planned_grid"
    assert meta["completed_jobs"] == meta["expected_jobs"] == 865
    assert not meta["evaluation_used_for_selection"]
    groups = read("group_metrics.csv")
    selected = read("selected_scales.csv")
    selected_map = {r["arm"]: float(r["selected_statistical_bonus_scale"]) for r in selected}
    frozen = {r["arm"]: float(r["selected_statistical_bonus_scale"])
              for r in csv.DictReader((OUT / "analysis_calibration/selected_scales.csv").open())}
    assert frozen == selected_map and len(frozen) == 6
    output = OUT / "report_tables"
    output.mkdir(exist_ok=True)

    def compact(study, arm, scale, resolution=4, tolerance="original"):
        rows = [r for r in groups if r["study"] == study and r["split"] == "evaluation"
                and r["arm"] == arm and float(r["statistical_bonus_scale"]) == scale
                and int(r["resolution"]) == resolution and r["tolerance_mode"] == tolerance
                and int(r["endpoint_episode"]) == 10000]
        assert rows
        indexed = {r["metric"]: r for r in rows}
        result = {"study": study, "arm": arm, "coefficient": scale,
                  "resolution": resolution, "tolerance": tolerance, "n_seeds": 20,
                  "episodes": 10000, "late_window": "9001–10000"}
        for source, label in METRICS.items():
            r = indexed[source]
            assert int(r["n_seeds"]) == 20 and int(r["late_window_episodes"]) == 1000
            for statistic in ("mean", "standard_error", "ci95_low", "ci95_high"):
                result[f"{label}_{statistic}"] = float(r[statistic])
        return result

    exact = []
    original = ("nonlinear_context_replay", "context_no_replay", "physical_table_replay", "statewise_replay")
    for scale in (1.0, 0.1):
        for arm in original:
            exact.append({"comparison": f"original_arms_fixed_{scale:g}", **compact("exact", arm, scale)})
    for arm, scale in sorted(selected_map.items()):
        row = {"comparison": "separately_calibrated", **compact("exact", arm, scale)}
        selection = next(r for r in selected if r["arm"] == arm)
        candidates = json.loads(selection["candidate_scales"])
        row["selected_at_lower_grid_boundary"] = scale == min(candidates)
        row["selected_at_upper_grid_boundary"] = scale == max(candidates)
        exact.append(row)
    write(output / "exact_comparison.csv", exact)
    approximate = []
    for resolution in (2, 8, 14):
        for arm, tolerance in (("nonlinear_context_replay", "original"),
                               ("nonlinear_context_replay", "cell_center"),
                               ("physical_table_replay", "original"),
                               ("statewise_replay", "original")):
            approximate.append(compact("approximate", arm, 0.1, resolution, tolerance))
    write(output / "tier_l_comparison.csv", approximate)
    pairs = read("paired_differences.csv")
    contrasts = []
    for row in pairs:
        if int(row["endpoint_episode"]) != 10000 or row["metric"] not in METRICS:
            continue
        left, right = row["left_arm"], row["right_arm"]
        keep = False
        if row["study"] == "exact":
            if row["comparison_mode"] == "calibrated":
                keep = True
            elif "nonlinear_context_replay" in (left, right):
                keep = (
                    float(row["left_scale"]) in (1.0, 0.1) and left in original and right in original)
        elif row["study"] == "approximate":
            keep = (left == right == "nonlinear_context_replay" or
                    set((left, right)) == {"nonlinear_context_replay", "physical_table_replay"})
        if keep:
            assert int(row["n_seeds"]) == 20
            contrasts.append(row)
    write(output / "main_paired_contrasts.csv", contrasts)
    (output / "TABLE_NOTES.txt").write_text(
        "All numbers derive from the strict 865-job full analysis, at K=10000.\n"
        "Means and pointwise 95% percentile-bootstrap intervals use 20 whole evaluation seeds.\n"
        "Paired differences use matched seed differences, with direction explicitly recorded.\n"
        "Selected scales exactly match the calibration-only snapshot recorded before Phase C.\n"
        "Intervals after calibration are conditional on the selected coefficient.\n"
        "The final-1000 window is episodes 9001–10000. Regret is in raw reward units.\n"
        "Power is the expected sum of squared normalized power on live decisions, including\n"
        "the action causing failure and excluding actions after absorption.\n"
        "Each Tier-L resolution is a separate matched comparison. Physical/statewise copies\n"
        "across resolutions are not independent replications.\n"
        "UCBVI and internal coefficients have different confidence normalizations.\n")
    print("Wrote compact exact, Tier-L, and paired-contrast tables; calibration freeze agrees.")


if __name__ == "__main__":
    main()
