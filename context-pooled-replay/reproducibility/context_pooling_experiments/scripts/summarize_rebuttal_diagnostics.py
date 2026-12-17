"""Summarize recorded rebuttal diagnostics without changing or rerunning learners.

Only completed per-job rebuttal-v1 files are used. This script does not infer a
complete experimental grid or select coefficients. Short-budget outputs are
labeled integration-only. Standard errors use independent whole-seed summaries.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import tempfile
from collections import defaultdict
from pathlib import Path
from statistics import fmean, stdev
from typing import Any


GROUP_FIELDS = (
    "study", "split", "arm", "tier", "resolution", "statistical_bonus_scale",
    "tolerance_mode", "episodes", "horizon", "c_max", "confidence_p", "source_sha256",
)
BONUS_NOTE = (
    "A shared numerical alpha is a nominal multiplier only: UCBVI-CH and the "
    "disturbance-pooling planner use different confidence normalizations."
)


def _number(value: Any, label: str) -> float | None:
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{label} must be numeric or null")
    if not math.isfinite(value):
        raise ValueError(f"{label} must be finite")
    return float(value)


def _boolean(value: Any, label: str) -> bool | None:
    if value is not None and not isinstance(value, bool):
        raise ValueError(f"{label} must be boolean or null")
    return value


def _fraction(values: list[Any], name: str) -> dict[str, Any]:
    known = [_boolean(v, name) for v in values if v is not None]
    numerator = sum(v is True for v in known)
    return {
        f"{name}_numerator": numerator,
        f"{name}_denominator": len(known),
        f"{name}_fraction": numerator / len(known) if known else None,
    }


def _numeric(values: list[Any], name: str) -> dict[str, Any]:
    known = [_number(v, name) for v in values if v is not None]
    return {
        f"{name}_n": len(known),
        f"{name}_mean": fmean(known) if known else None,
        f"{name}_max": max(known) if known else None,
    }


def summarize_rows(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Describe sampled trajectory rows; null observations never count as false."""
    all_seen = [r for r in rows if r.get("all_actions_seen") is True]
    chosen_seen = [r["chosen"] for r in rows if r.get("chosen", {}).get("seen") is True]
    selected_errors = [
        r["selected_pool_errors"] for r in rows
        if r.get("chosen", {}).get("seen") is True and r.get("selected_pool_errors") is not None
    ]
    result = {
        "sampled_rows": len(rows),
        "clipping_eligible_all_seen_rows": len(all_seen),
        "chosen_seen_rows": len(chosen_seen),
        "selected_pool_error_rows": len(selected_errors),
    }
    for field, name in (
        ("all_actions_at_ceiling", "all_actions_at_ceiling"),
        ("all_actions_seen", "all_actions_seen"),
        ("failure_state", "absorbing_state"),
        ("value_optimism_violated", "value_optimism_violated"),
    ):
        result.update(_fraction([r.get(field) for r in rows], name))
    for row in rows:
        if row.get("clipping_changed_argmax") is not None and row.get("all_actions_seen") is not True:
            raise ValueError("clipping-change observation requires all action pools seen")
    result.update(_fraction(
        [r.get("clipping_changed_argmax") for r in all_seen], "clipping_changed_argmax"
    ))
    result.update(_fraction(
        [a.get("bonus_covers_error") for a in chosen_seen], "chosen_bonus_covers_error"
    ))
    result.update(_fraction(
        [r.get("chosen", {}).get("local_optimism_violated") for r in rows],
        "chosen_local_optimism_violated",
    ))
    for field in ("directional_error", "bonus", "law_l1_error_to_state"):
        result.update(_numeric([a.get(field) for a in chosen_seen], f"chosen_{field}"))
    for field in ("span_fraction_of_horizon", "successor_value_span", "local_residual"):
        result.update(_numeric(
            [r.get("chosen", {}).get(field) for r in rows], f"chosen_{field}"
        ))
    result.update(_numeric([r.get("value_optimism_error") for r in rows], "value_optimism_error"))
    for field in ("sampling_l1", "pooling_l1", "total_l1"):
        result.update(_numeric([a.get(field) for a in selected_errors], field))
    return result


def clipping_window(
    episodes: list[dict[str, Any]], end: int, window: int = 1000
) -> dict[str, Any]:
    """Original clipping fraction, using all stored episodes in the stated window.

    Its denominator includes every executed step h<=H/2, including unseen and
    absorbing states. If a window has missing counters, its fraction is null.
    """
    if not 1 <= end <= len(episodes) or window < 1:
        raise ValueError("invalid clipping window")
    subset = episodes[max(0, end - window):end]
    numerator = denominator = observed = 0
    for episode in subset:
        count = _number(episode.get("early_stage_all_actions_clipped"), "clipped count")
        total = _number(episode.get("early_stage_physical_decisions"), "decision count")
        if count is None or total is None:
            continue
        if count < 0 or total < count or count != int(count) or total != int(total):
            raise ValueError("invalid clipping counters")
        numerator += int(count)
        denominator += int(total)
        observed += 1
    complete = observed == len(subset)
    return {
        "clipping_window_start_episode": end - len(subset) + 1,
        "clipping_window_episodes": len(subset),
        "clipping_observed_episodes": observed,
        "clipping_numerator": numerator,
        "clipping_denominator": denominator,
        "clipping_counters_complete": complete,
        "clipping_fraction": numerator / denominator if complete and denominator else None,
    }


def episode_points(budget: int, maximum: int = 100) -> list[int]:
    if budget < 1 or not 2 <= maximum <= 100:
        raise ValueError("budget must be positive and maximum points must be in [2,100]")
    if budget <= maximum:
        return list(range(1, budget + 1))
    return sorted({1 + round(i * (budget - 1) / (maximum - 1)) for i in range(maximum)})


def validate_result(raw: dict[str, Any]) -> None:
    if raw.get("schema_version") != "rebuttal-v1" or raw.get("status") != "completed":
        raise ValueError("expected a completed rebuttal-v1 result")
    job = raw["job"]
    for field in GROUP_FIELDS[:-1] + ("seed", "job_id"):
        if field not in job:
            raise ValueError(f"job is missing {field}")
    fingerprint = raw.get("metadata", {}).get("source_sha256")
    if not isinstance(fingerprint, str) or not fingerprint:
        raise ValueError("result is missing its source fingerprint")
    episodes = raw.get("episodes", [])
    if len(episodes) != job["episodes"] or not episodes:
        raise ValueError("incomplete episode trajectory")
    cumulative = 0.0
    for index, episode in enumerate(episodes, 1):
        if episode.get("episode") != index:
            raise ValueError("episode indices must be contiguous")
        regret = _number(episode.get("pseudo_regret"), "pseudo_regret")
        recorded = _number(episode.get("cumulative_pseudo_regret"), "cumulative_pseudo_regret")
        if regret is None or recorded is None or regret < -1e-10:
            raise ValueError("missing or negative pseudo-regret")
        cumulative += regret
        if not math.isclose(cumulative, recorded, rel_tol=1e-10, abs_tol=1e-9):
            raise ValueError("inconsistent cumulative pseudo-regret")


def metadata(raw: dict[str, Any]) -> dict[str, Any]:
    job = raw["job"]
    return {
        **{k: job[k] for k in GROUP_FIELDS[:-1]},
        "source_sha256": raw["metadata"]["source_sha256"],
        "job_id": job["job_id"],
        "seed": job["seed"],
        "evidence_scope": (
            "integration_only_short_budget" if job["episodes"] < 10000
            else "experimental_results_at_declared_budget"
        ),
        "bonus_normalization": (
            "ucbvi_ch" if job["arm"] == "ucbvi_ch" else "pooled_disturbance_l1"
        ),
    }


def summarize_result(
    raw: dict[str, Any], maximum_points: int = 100, window: int = 1000
) -> tuple[dict[str, Any], list[dict[str, Any]], list[dict[str, Any]]]:
    """Return one job summary, checkpoint summaries, and whole-seed curve points."""
    validate_result(raw)
    meta = metadata(raw)
    episodes = raw["episodes"]
    horizon = raw["job"]["horizon"]
    checkpoints, all_rows, sampled = [], [], []
    for point in raw.get("diagnostics") or []:
        episode = point.get("episode")
        if not isinstance(episode, int) or not 1 <= episode <= len(episodes) or episode in sampled:
            raise ValueError("invalid or duplicate diagnostic checkpoint")
        rows = point.get("rows", [])
        if sorted(r.get("stage", -1) for r in rows) != list(range(1, horizon + 1)):
            raise ValueError("each diagnostic checkpoint must contain one row per stage")
        sampled.append(episode)
        all_rows.extend(rows)
        checkpoints.append({
            **meta, "checkpoint_episode": episode,
            "diagnostic_scope": "sampled_checkpoint_rows_only",
            "expected_rows_per_checkpoint": horizon,
            **summarize_rows(rows),
        })
    summary = {
        **meta,
        "diagnostic_scope": "sampled_checkpoint_rows_only" if sampled else "not_recorded",
        "sampled_checkpoint_count": len(sampled),
        "sampled_checkpoint_episodes": json.dumps(sorted(sampled)),
        "expected_rows_per_checkpoint": horizon,
        **summarize_rows(all_rows),
        **{f"late_{k}": v for k, v in clipping_window(episodes, len(episodes), window).items()},
    }
    curves = []
    for end in episode_points(len(episodes), maximum_points):
        cumulative = float(episodes[end - 1]["cumulative_pseudo_regret"])
        curves.append({
            **meta, "episode": end, "cumulative_pseudo_regret": cumulative,
            "mean_pseudo_regret_to_date": cumulative / end,
            **clipping_window(episodes, end, window),
        })
    return summary, checkpoints, curves


def aggregate_curves(seed_rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Mean and SE of whole-seed quantities; never pool individual transitions."""
    grouped: dict[tuple[Any, ...], list[dict[str, Any]]] = defaultdict(list)
    for row in seed_rows:
        grouped[tuple(row[k] for k in GROUP_FIELDS) + (row["episode"],)].append(row)
    result = []
    for key, rows in sorted(grouped.items()):
        seeds = [r["seed"] for r in rows]
        if len(seeds) != len(set(seeds)):
            raise ValueError("duplicate seed within a matched learning-curve group")
        row = {**dict(zip(GROUP_FIELDS, key[:-1], strict=True)), "episode": key[-1]}
        row.update({
            "evidence_scope": rows[0]["evidence_scope"],
            "bonus_normalization": rows[0]["bonus_normalization"],
            "n_seeds": len(seeds), "seeds": json.dumps(sorted(seeds)),
            "clipping_window_episodes": rows[0]["clipping_window_episodes"],
        })
        for metric in (
            "cumulative_pseudo_regret", "mean_pseudo_regret_to_date", "clipping_fraction"
        ):
            values = [r[metric] for r in rows if r[metric] is not None]
            row.update({
                f"{metric}_n_seeds": len(values),
                f"{metric}_mean": fmean(values) if values else None,
                f"{metric}_standard_error": (
                    stdev(values) / math.sqrt(len(values)) if len(values) > 1 else None
                ),
            })
        result.append(row)
    return result


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    fields = list(dict.fromkeys(k for row in rows for k in row))
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        if fields:
            writer.writeheader()
            writer.writerows(rows)


def plot_curves(rows: list[dict[str, Any]], output: Path) -> list[str]:
    """Plot evaluation means with one-SE bands, separately for each coefficient."""
    cache = Path(tempfile.gettempdir()) / "rebuttal-reporting-cache"
    cache.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("MPLCONFIGDIR", str(cache / "matplotlib"))
    os.environ.setdefault("XDG_CACHE_HOME", str(cache))
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    facets = defaultdict(list)
    facet_fields = tuple(k for k in GROUP_FIELDS if k not in ("arm", "split", "tolerance_mode"))
    for row in rows:
        if row["split"] == "evaluation":
            facets[tuple(row[k] for k in facet_fields)].append(row)
    names = []
    for facet, points in sorted(facets.items()):
        info = dict(zip(facet_fields, facet, strict=True))
        fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.3), constrained_layout=True)
        lines = defaultdict(list)
        for point in points:
            lines[point["arm"], point["tolerance_mode"]].append(point)
        for (arm, tolerance), curve in sorted(lines.items()):
            curve.sort(key=lambda r: r["episode"])
            label = arm if tolerance == "original" else f"{arm} ({tolerance})"
            label += f" [n={curve[0]['n_seeds']} seeds]"
            for axis, metric in zip(axes, ("cumulative_pseudo_regret", "clipping_fraction")):
                usable = [r for r in curve if r[f"{metric}_mean"] is not None]
                if not usable:
                    continue
                xs = [r["episode"] for r in usable]
                ys = [r[f"{metric}_mean"] for r in usable]
                line, = axis.plot(xs, ys, label=label)
                band = [r for r in usable if r[f"{metric}_standard_error"] is not None]
                if band:
                    lows = [r[f"{metric}_mean"] - r[f"{metric}_standard_error"] for r in band]
                    highs = [r[f"{metric}_mean"] + r[f"{metric}_standard_error"] for r in band]
                    if metric == "clipping_fraction":
                        lows, highs = [max(0, y) for y in lows], [min(1, y) for y in highs]
                    axis.fill_between(
                        [r["episode"] for r in band], lows, highs, alpha=0.15,
                        color=line.get_color(),
                    )
        axes[0].set_ylabel("Cumulative pseudo-regret (mean ± SE across seeds)")
        axes[1].set_ylabel("Rolling all-action clipping fraction (mean ± SE)")
        axes[1].set_ylim(-0.03, 1.03)
        for axis in axes:
            axis.set_xlabel("Training episode")
            axis.grid(alpha=0.2)
        axes[0].legend(fontsize=7)
        scope = "INTEGRATION ONLY — " if info["episodes"] < 10000 else ""
        fig.suptitle(
            f"{scope}{info['study']}, Tier {info['tier']}, m={info['resolution']}, "
            f"nominal α={info['statistical_bonus_scale']}, K={info['episodes']}\n"
            "Same α does not match UCBVI and pooled-planner confidence normalizations.",
            fontsize=10,
        )
        digest = hashlib.sha256(json.dumps(facet).encode()).hexdigest()[:10]
        name = f"learning_{info['study']}_m{info['resolution']}_alpha{info['statistical_bonus_scale']}_{digest}.png"
        fig.savefig(output / name, dpi=160)
        plt.close(fig)
        names.append(name)
    return names


def run_reporting(
    raw_directory: Path, output_directory: Path, *, plots: bool = False,
    maximum_points: int = 100, window: int = 1000,
) -> dict[str, Any]:
    if not raw_directory.is_dir():
        raise ValueError("raw directory does not exist")
    if output_directory.resolve() == raw_directory.resolve():
        raise ValueError("output directory must differ from the raw directory")
    if not 2 <= maximum_points <= 100 or window < 1:
        raise ValueError("invalid point limit or clipping window")
    summaries, checkpoints, seed_curves, skipped, inputs = [], [], [], [], []
    identifiers = set()
    for path in sorted(raw_directory.rglob("*.json")):
        raw = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(raw, dict) or "job" not in raw:
            skipped.append(str(path))
            continue
        summary, points, curves = summarize_result(raw, maximum_points, window)
        if summary["job_id"] in identifiers:
            raise ValueError(f"duplicate job ID: {summary['job_id']}")
        identifiers.add(summary["job_id"])
        summaries.append(summary)
        checkpoints.extend(points)
        seed_curves.extend(curves)
        inputs.append(str(path))
    if not summaries:
        raise ValueError("no completed per-job results found")
    curves = aggregate_curves(seed_curves)
    output_directory.mkdir(parents=True, exist_ok=True)
    tables = {
        "diagnostics_by_job.csv": summaries,
        "diagnostics_by_checkpoint.csv": checkpoints,
        "learningcurves_by_seed.csv": seed_curves,
        "learningcurves.csv": curves,
    }
    for name, rows in tables.items():
        _write_csv(output_directory / name, rows)
    image_names = plot_curves(curves, output_directory) if plots else []
    notes = f"""# Rebuttal diagnostic reporting

These tables summarize recorded completed jobs only. No planned-grid completeness
check or coefficient selection is performed. Missing grid cells are not inferred.
Budgets below 10,000 episodes are integration-only and are not scientific evidence.

## Denominators

- Each recorded diagnostic checkpoint contains exactly H={summaries[0]['horizon']}
  trajectory rows. The checkpoint schedule is sampled; it is not all training steps.
- Clipping-change eligibility requires every action pool to have been seen.
  Null clipping-change observations are excluded, not converted to false.
- Chosen-action bonus coverage uses seen chosen actions with a non-null coverage
  observation. Separate eligible and observed denominators are reported.
- Value-optimism and local-residual measurements include unseen and absorbing rows.
- The original clipping fraction is recomputed from the full stored episode
  sequence: all actual decisions h<=H/2, including unseen and absorbing states.
  The late statistic uses the last min({window}, K) episodes. Curve points use the
  last min({window}, k) episodes at each displayed k. Missing counters make that
  seed/window fraction null; observed counters remain explicitly counted.
- Numeric metric names ending in `_n` count non-null observations. In Tier L,
  chosen law error includes sampling and pooling error; the separately recorded
  `sampling_l1` and `pooling_l1` retain their distinct meanings.

## Curves and uncertainty

Curves contain at most {maximum_points} evenly spaced points, including the first
and last episodes. The entire stored trajectory supplies cumulative regret and
clipping windows before downsampling. Means and standard errors are across whole
seeds, never across individual transitions or replayed actions. One-seed standard
errors are null. Source hashes, advertised budgets, and model settings are never
merged. Available seed counts are recorded for every metric; these are not paired
method comparisons or confidence bounds on simultaneous optimism.

{BONUS_NOTE}

UCBVI jobs without trajectory-row diagnostics are labeled `not_recorded`; missing
diagnostics are not represented as observed zero error. Plot bands show one SE,
not 95% confidence intervals. Plotting is descriptive and does not tune coefficients.
"""
    (output_directory / "reporting_notes.md").write_text(notes, encoding="utf-8")
    report = {
        "completed_jobs_read": len(summaries),
        "checkpoint_records": len(checkpoints),
        "learning_curve_records": len(curves),
        "maximum_points": maximum_points,
        "clipping_window": window,
        "planned_grid_completeness_checked": False,
        "source_fingerprints": sorted({r["source_sha256"] for r in summaries}),
        "evidence_scopes": sorted({r["evidence_scope"] for r in summaries}),
        "bonus_normalization_note": BONUS_NOTE,
        "input_files": inputs,
        "skipped_nonjob_json": skipped,
        "tables": list(tables),
        "plots": image_names,
    }
    (output_directory / "reporting_metadata.json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw-directory", required=True, type=Path)
    parser.add_argument("--output-directory", required=True, type=Path)
    parser.add_argument("--plots", action="store_true")
    parser.add_argument("--maximum-points", type=int, default=100)
    parser.add_argument("--clipping-window", type=int, default=1000)
    args = parser.parse_args()
    report = run_reporting(
        args.raw_directory, args.output_directory, plots=args.plots,
        maximum_points=args.maximum_points, window=args.clipping_window,
    )
    print(json.dumps({k: report[k] for k in (
        "completed_jobs_read", "checkpoint_records", "learning_curve_records", "evidence_scopes"
    )}, indent=2))


if __name__ == "__main__":
    main()
