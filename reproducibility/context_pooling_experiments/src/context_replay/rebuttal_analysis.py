"""Prospective, seed-level analysis for the rebuttal experiment suite.

Calibration minimizes mean final cumulative pseudo-regret separately for every
arm/tolerance variant. Exact ties favor the largest statistical coefficient.
This is a new prospective rule, not the original paper's late-window/5% rule.
Evaluation outcomes are never used to select coefficients.
"""

from __future__ import annotations

import csv
import hashlib
import itertools
import json
import math
import os
import statistics
import tempfile
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np

JOB_FIELDS = (
    "study", "split", "arm", "tier", "resolution", "episodes", "c_max", "horizon",
    "statistical_bonus_scale", "tolerance_mode", "confidence_p",
)
VARIANT_FIELDS = ("arm", "tolerance_mode")
CALIBRATION_FIELDS = tuple(
    field for field in JOB_FIELDS if field not in ("split", "statistical_bonus_scale")
)
METRIC_UNITS = {
    "cumulative_pseudo_regret": "sum of episode value gaps (reward units)",
    "mean_pseudo_regret_per_episode": "episode value gap (reward units per episode)",
    "mean_pseudo_regret_per_interaction": "episode value gaps divided by H times episodes",
    "late_mean_pseudo_regret_per_episode": "late-window episode value gap (reward units)",
    "late_mean_pseudo_regret_per_interaction": "late-window episode value gaps divided by H",
}
OUTCOME_UNITS = {
    "policy_value": "expected total reward per episode under the current policy",
    "optimal_value": "optimal expected total reward per episode",
    "expected_failure_probability": "probability of failure within an episode",
    "expected_squared_power": "expected sum of squared normalized power over an episode",
    "expected_live_steps": "expected number of live steps per episode",
}
for _outcome, _units in OUTCOME_UNITS.items():
    METRIC_UNITS[f"mean_{_outcome}"] = _units
    METRIC_UNITS[f"late_mean_{_outcome}"] = f"late-window mean: {_units}"
SELECTION_OBJECTIVE = "mean final cumulative pseudo-regret over calibration seeds only"
TIE_RULE = "largest statistical_bonus_scale among exact objective ties"


def _key(row: dict[str, Any], fields: tuple[str, ...]) -> tuple[Any, ...]:
    return tuple(row.get(field) for field in fields)


def _normalize_job(job: dict[str, Any]) -> dict[str, Any]:
    required = set(JOB_FIELDS) - {"confidence_p", "horizon", "tolerance_mode"}
    missing = (required | {"job_id", "seed"}) - job.keys()
    if missing:
        raise ValueError(f"job is missing fields: {sorted(missing)}")
    normalized = dict(job)
    normalized.setdefault("horizon", 20)
    normalized.setdefault("tolerance_mode", "original")
    normalized.setdefault("confidence_p", 0.05)
    if normalized["split"] not in {"calibration", "evaluation"}:
        raise ValueError("split must be calibration or evaluation")
    for field in ("episodes", "horizon"):
        if not isinstance(normalized[field], int) or normalized[field] < 1:
            raise ValueError(f"{field} must be a positive integer")
    if not isinstance(normalized["seed"], int):
        raise ValueError("seed must be an integer")
    scale = float(normalized["statistical_bonus_scale"])
    if not math.isfinite(scale) or scale < 0:
        raise ValueError("statistical_bonus_scale must be finite and nonnegative")
    normalized["statistical_bonus_scale"] = scale
    return normalized


def load_manifest(path: Path) -> list[dict[str, Any]]:
    """Read the runner's explicit expected grid; never infer it from results."""
    raw = json.loads(path.read_text(encoding="utf-8"))
    if isinstance(raw, dict):
        if raw.get("schema_version", 1) != 1:
            raise ValueError("unsupported manifest schema_version")
        raw = raw["jobs"]
    if not isinstance(raw, list) or not raw:
        raise ValueError("manifest must contain a nonempty jobs list")
    jobs = [_normalize_job(job) for job in raw]
    _validate_manifest(jobs)
    return jobs


def _validate_manifest(jobs: list[dict[str, Any]]) -> None:
    ids = [job["job_id"] for job in jobs]
    if len(ids) != len(set(ids)):
        raise ValueError("duplicate job_id in manifest")
    configurations = [_key(job, JOB_FIELDS + ("seed",)) for job in jobs]
    if len(configurations) != len(set(configurations)):
        raise ValueError("duplicate scientific job configuration in manifest")
    calibration: dict[tuple[Any, ...], list[dict[str, Any]]] = defaultdict(list)
    seed_splits: dict[tuple[Any, ...], dict[str, set[int]]] = defaultdict(
        lambda: {"calibration": set(), "evaluation": set()}
    )
    cohort = tuple(field for field in CALIBRATION_FIELDS if field not in VARIANT_FIELDS)
    for job in jobs:
        seed_splits[_key(job, cohort)][job["split"]].add(job["seed"])
        if job["split"] == "calibration":
            calibration[_key(job, CALIBRATION_FIELDS)].append(job)
    for split in seed_splits.values():
        if split["calibration"] & split["evaluation"]:
            raise ValueError("calibration and evaluation seeds must be disjoint")
    for group in calibration.values():
        seeds = {job["seed"] for job in group}
        scales = {job["statistical_bonus_scale"] for job in group}
        actual = {(job["seed"], job["statistical_bonus_scale"]) for job in group}
        if actual != set(itertools.product(seeds, scales)):
            raise ValueError("manifest contains an incomplete calibration seed-by-scale grid")


def _read_result(path: Path) -> tuple[dict[str, Any], dict[str, Any]]:
    raw = json.loads(path.read_text(encoding="utf-8"))
    return _normalize_job(raw["job"]), raw


def _validate_episodes(raw: dict[str, Any], job: dict[str, Any]) -> list[float]:
    episodes = raw.get("episodes", [])
    if len(episodes) != job["episodes"]:
        raise ValueError(f"completed job {job['job_id']} has an incomplete episode sequence")
    values = []
    cumulative = 0.0
    for index, episode in enumerate(episodes, 1):
        if episode["episode"] != index:
            raise ValueError(f"nonsequential episodes in {job['job_id']}")
        regret = float(episode["pseudo_regret"])
        if not math.isfinite(regret) or not -1e-9 <= regret <= job["horizon"] + 1e-9:
            raise ValueError(f"invalid pseudo-regret in {job['job_id']}")
        cumulative += regret
        reported = float(episode["cumulative_pseudo_regret"])
        if not math.isfinite(reported) or not math.isclose(
            cumulative, reported, rel_tol=1e-8, abs_tol=1e-8
        ):
            raise ValueError(f"inconsistent cumulative pseudo-regret in {job['job_id']}")
        values.append(regret)
    return values


def seed_metrics(
    raw: dict[str, Any], *, endpoints: tuple[int, ...] = (), late_window: int = 1000
) -> list[dict[str, Any]]:
    """Recompute metrics from the trajectory; a seed is the statistical unit."""
    if raw.get("status") != "completed":
        raise ValueError("only completed runs have seed metrics")
    if late_window < 1 or any(endpoint < 1 for endpoint in endpoints):
        raise ValueError("endpoints and late_window must be positive")
    job = _normalize_job(raw["job"])
    regrets = _validate_episodes(raw, job)
    outcomes = {}
    for field in OUTCOME_UNITS:
        present = [field in episode for episode in raw["episodes"]]
        if not any(present):
            continue
        if not all(present):
            raise ValueError(f"{field} must be evaluated on every episode, not sparse diagnostics")
        values = [float(episode[field]) for episode in raw["episodes"]]
        if not all(math.isfinite(value) for value in values):
            raise ValueError(f"nonfinite {field} in {job['job_id']}")
        outcomes[field] = values
    rows = []
    for endpoint in sorted({job["episodes"], *(k for k in endpoints if k <= len(regrets))}):
        window = min(late_window, endpoint)
        cumulative = math.fsum(regrets[:endpoint])
        late = math.fsum(regrets[endpoint - window: endpoint]) / window
        rows.append({
            **{field: job[field] for field in JOB_FIELDS},
            "job_id": job["job_id"], "seed": job["seed"],
            "endpoint_episode": endpoint, "late_window_episodes": window,
            "cumulative_pseudo_regret": cumulative,
            "mean_pseudo_regret_per_episode": cumulative / endpoint,
            "mean_pseudo_regret_per_interaction": cumulative / (endpoint * job["horizon"]),
            "late_mean_pseudo_regret_per_episode": late,
            "late_mean_pseudo_regret_per_interaction": late / job["horizon"],
        })
        for field, values in outcomes.items():
            rows[-1][f"mean_{field}"] = math.fsum(values[:endpoint]) / endpoint
            rows[-1][f"late_mean_{field}"] = (
                math.fsum(values[endpoint - window: endpoint]) / window
            )
    return rows


def _summary(values: list[float], bootstrap_samples: int, rng: np.random.Generator) -> dict:
    count = len(values)
    result = {"n_seeds": count, "mean": statistics.fmean(values)}
    if count < 2:
        return {**result, "standard_error": None, "ci95_low": None, "ci95_high": None}
    boot = np.asarray(values)[rng.integers(0, count, size=(bootstrap_samples, count))].mean(1)
    low, high = np.quantile(boot, (0.025, 0.975))
    return {
        **result, "standard_error": statistics.stdev(values) / math.sqrt(count),
        "ci95_low": float(low), "ci95_high": float(high),
    }


def group_metrics(
    rows: list[dict[str, Any]], *, bootstrap_samples: int = 5000, bootstrap_seed: int = 0
) -> list[dict[str, Any]]:
    """Mean/SE and pointwise percentile bootstrap intervals across whole seeds."""
    if bootstrap_samples < 100:
        raise ValueError("bootstrap_samples must be at least 100")
    fields = JOB_FIELDS + ("endpoint_episode", "late_window_episodes", "analysis_status")
    groups: dict[tuple[Any, ...], list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        groups[_key(row, fields)].append(row)
    rng = np.random.default_rng(bootstrap_seed)
    output = []
    for key in sorted(groups, key=repr):
        group = sorted(groups[key], key=lambda row: row["seed"])
        if len({row["seed"] for row in group}) != len(group):
            raise ValueError("duplicate seed in a summary group")
        for metric, units in METRIC_UNITS.items():
            if not any(metric in row for row in group):
                continue
            if not all(metric in row for row in group):
                raise ValueError(f"incomplete seed coverage for metric {metric}")
            output.append({
                **dict(zip(fields, key, strict=True)), "metric": metric, "units": units,
                **_summary([row[metric] for row in group], bootstrap_samples, rng),
            })
    return output


def select_calibration(
    final_rows: list[dict[str, Any]], expected_jobs: list[dict[str, Any]]
) -> list[dict[str, Any]]:
    """Select coefficients using a complete prospective calibration grid only."""
    _validate_manifest(expected_jobs)
    expected = {job["job_id"] for job in expected_jobs if job["split"] == "calibration"}
    available = {
        row["job_id"] for row in final_rows
        if row["split"] == "calibration" and row["endpoint_episode"] == row["episodes"]
    }
    if not expected <= available:
        raise ValueError("refusing coefficient selection from an incomplete calibration grid")
    groups: dict[tuple[Any, ...], dict[float, list[float]]] = defaultdict(
        lambda: defaultdict(list)
    )
    for row in final_rows:
        if row["job_id"] in expected and row["endpoint_episode"] == row["episodes"]:
            groups[_key(row, CALIBRATION_FIELDS)][row["statistical_bonus_scale"]].append(
                row["cumulative_pseudo_regret"]
            )
    selections = []
    for key in sorted(groups, key=repr):
        candidates = groups[key]
        best = min(candidates, key=lambda scale: (statistics.fmean(candidates[scale]), -scale))
        selections.append({
            **dict(zip(CALIBRATION_FIELDS, key, strict=True)),
            "selected_statistical_bonus_scale": best,
            "calibration_mean_cumulative_pseudo_regret": statistics.fmean(candidates[best]),
            "n_calibration_seeds": len(candidates[best]),
            "candidate_scales": json.dumps(sorted(candidates)),
            "selection_objective": SELECTION_OBJECTIVE, "tie_rule": TIE_RULE,
        })
    return selections


def selected_evaluation_rows(rows: list[dict], selections: list[dict]) -> list[dict]:
    selected = {
        _key(row, CALIBRATION_FIELDS): row["selected_statistical_bonus_scale"]
        for row in selections
    }
    return [
        row for row in rows if row["split"] == "evaluation"
        and selected.get(_key(row, CALIBRATION_FIELDS)) == row["statistical_bonus_scale"]
    ]


def paired_comparisons(
    rows: list[dict], *, calibrated: bool = False, exploratory: bool = False,
    bootstrap_samples: int = 5000, bootstrap_seed: int = 0,
) -> tuple[list[dict], list[dict]]:
    """Compare variants using matched seeds; differences always equal left minus right."""
    fields = tuple(field for field in JOB_FIELDS if field not in VARIANT_FIELDS)
    if calibrated:
        fields = tuple(field for field in fields if field != "statistical_bonus_scale")
    fields += ("endpoint_episode", "late_window_episodes", "analysis_status")
    groups: dict[tuple, dict[tuple, dict[int, dict]]] = defaultdict(lambda: defaultdict(dict))
    for row in rows:
        if row["split"] != "evaluation":
            continue
        variant = _key(row, VARIANT_FIELDS)
        group = groups[_key(row, fields)][variant]
        if row["seed"] in group:
            raise ValueError("duplicate seed/variant in paired comparison")
        group[row["seed"]] = row
    seed_differences, summaries = [], []
    rng = np.random.default_rng(bootstrap_seed)
    for key in sorted(groups, key=repr):
        variants = groups[key]
        for left, right in itertools.combinations(sorted(variants, key=repr), 2):
            lhs, rhs = variants[left], variants[right]
            missing_left, missing_right = set(rhs) - set(lhs), set(lhs) - set(rhs)
            if (missing_left or missing_right) and not exploratory:
                raise ValueError("paired comparison requires identical seed sets")
            seeds = sorted(set(lhs) & set(rhs))
            if not seeds:
                continue
            scales_left = {lhs[seed]["statistical_bonus_scale"] for seed in seeds}
            scales_right = {rhs[seed]["statistical_bonus_scale"] for seed in seeds}
            if len(scales_left) != 1 or len(scales_right) != 1:
                raise ValueError("coefficient must be fixed across evaluation seeds")
            common = {
                **dict(zip(fields, key, strict=True)),
                "comparison_mode": "calibrated" if calibrated else "matched_scale",
                "left_arm": left[0], "left_tolerance_mode": left[1],
                "right_arm": right[0], "right_tolerance_mode": right[1],
                "left_scale": next(iter(scales_left)), "right_scale": next(iter(scales_right)),
                "missing_left_seeds": json.dumps(sorted(missing_left)),
                "missing_right_seeds": json.dumps(sorted(missing_right)),
                "difference_direction": "left minus right; negative means lower in left variant",
            }
            for metric, units in METRIC_UNITS.items():
                matched_rows = [row for seed in seeds for row in (lhs[seed], rhs[seed])]
                if not any(metric in row for row in matched_rows):
                    continue
                if not all(metric in row for row in matched_rows):
                    raise ValueError(f"incomplete paired coverage for metric {metric}")
                differences = [lhs[seed][metric] - rhs[seed][metric] for seed in seeds]
                for seed, difference in zip(seeds, differences, strict=True):
                    seed_differences.append({
                        **common, "metric": metric, "units": units, "seed": seed,
                        "left_value": lhs[seed][metric], "right_value": rhs[seed][metric],
                        "difference": difference,
                    })
                summaries.append({
                    **common, "metric": metric, "units": units,
                    **_summary(differences, bootstrap_samples, rng),
                })
    return seed_differences, summaries


def _write_table(path: Path, rows: list[dict]) -> None:
    fields = list(dict.fromkeys(field for row in rows for field in row)) or ["no_rows"]
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary = tempfile.mkstemp(prefix=f".{path.name}.", dir=path.parent)
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=fields)
            writer.writeheader()
            writer.writerows(rows)
        os.replace(temporary, path)
    finally:
        Path(temporary).unlink(missing_ok=True)


def analyze_results(
    raw_paths: list[Path], output_directory: Path, *, expected_jobs: list[dict],
    endpoints: tuple[int, ...] = (1000, 5000, 10000), late_window: int = 1000,
    bootstrap_samples: int = 5000, bootstrap_seed: int = 0,
    exploratory: bool = False, plots: bool = False,
) -> dict[str, Path]:
    """Validate the planned grid, aggregate, and apply calibration-only selections.

    In exploratory mode, unfinished jobs are excluded and all outputs are marked
    exploratory. An incomplete calibration grid blocks selection altogether.
    A supposedly completed but malformed trajectory always raises an error.
    """
    expected_jobs = [_normalize_job(job) for job in expected_jobs]
    _validate_manifest(expected_jobs)
    expected = {job["job_id"]: job for job in expected_jobs}
    if not expected:
        raise ValueError("an explicit nonempty expected-job manifest is required")
    completed, incomplete, seen = {}, {}, set()
    for path in sorted(raw_paths):
        job, raw = _read_result(path)
        job_id = job["job_id"]
        if job_id not in expected:
            raise ValueError(f"unplanned result {job_id}; use its matching manifest")
        if job_id in seen:
            raise ValueError(f"duplicate result for {job_id}")
        seen.add(job_id)
        if _key(job, JOB_FIELDS + ("seed",)) != _key(expected[job_id], JOB_FIELDS + ("seed",)):
            raise ValueError(f"result does not match manifest for {job_id}")
        if raw.get("status") != "completed":
            incomplete[job_id] = raw.get("status", "missing_status")
            continue
        completed[job_id] = seed_metrics(raw, endpoints=endpoints, late_window=late_window)
    missing = sorted(expected.keys() - completed.keys())
    if missing and not exploratory:
        raise ValueError(f"incomplete planned grid: {len(missing)} missing/unfinished jobs")
    if not completed:
        raise ValueError("no completed results to analyze")
    status = "exploratory" if exploratory else "complete_planned_grid"
    rows = [
        {**row, "analysis_status": status}
        for job_id in sorted(completed) for row in completed[job_id]
    ]
    calibration_ids = {job["job_id"] for job in expected_jobs if job["split"] == "calibration"}
    missing_calibration = sorted(calibration_ids - completed.keys())
    selections = [] if missing_calibration else select_calibration(rows, expected_jobs)
    selected_rows = selected_evaluation_rows(rows, selections)
    kwargs = {"bootstrap_samples": bootstrap_samples, "bootstrap_seed": bootstrap_seed}
    raw_pairs, pair_summary = paired_comparisons(rows, exploratory=exploratory, **kwargs)
    calibrated_pairs, calibrated_summary = paired_comparisons(
        selected_rows, calibrated=True, exploratory=exploratory, **kwargs
    )
    tables = {
        "seed_metrics": rows, "group_metrics": group_metrics(rows, **kwargs),
        "paired_seed_differences": raw_pairs + calibrated_pairs,
        "paired_differences": pair_summary + calibrated_summary,
        "selected_scales": [{**row, "analysis_status": status} for row in selections],
        "selected_evaluation_seed_metrics": selected_rows,
        "selected_evaluation_metrics": group_metrics(selected_rows, **kwargs),
    }
    output_directory.mkdir(parents=True, exist_ok=True)
    paths = {}
    for name, table in tables.items():
        paths[name] = output_directory / f"{name}.csv"
        _write_table(paths[name], table)
    metadata = {
        "schema_version": 1, "analysis_status": status,
        "expected_jobs": len(expected), "completed_jobs": len(completed),
        "missing_or_unfinished_job_ids": missing, "unfinished_statuses": incomplete,
        "selection_status": (
            "blocked_incomplete_calibration" if missing_calibration else
            "complete_calibration_only" if calibration_ids else "no_calibration_jobs"
        ),
        "missing_calibration_job_ids": missing_calibration,
        "selection_objective": SELECTION_OBJECTIVE, "tie_rule": TIE_RULE,
        "selection_is_prospective_new_protocol": True,
        "original_paper_rule": "largest nonzero coefficient within 5% of best pooled late-window regret",
        "evaluation_used_for_selection": False,
        "statistical_unit": "independent learning seed; episodes are not independent replicates",
        "uncertainty": "sample SE and pointwise 95% percentile bootstrap of whole seeds",
        "paired_uncertainty": "bootstrap matched per-seed differences; not independent-arm SE",
        "selected_interval_scope": "conditional on the calibration-selected coefficient",
        "bootstrap_samples": bootstrap_samples, "bootstrap_seed": bootstrap_seed,
        "single_seed_uncertainty": "SE and confidence limits omitted when n < 2",
        "endpoints_requested": list(endpoints), "late_window_requested": late_window,
        "late_window_note": "actual window is min(requested window, endpoint); listed in every row",
        "metric_units": METRIC_UNITS, "display_scaling": "none; all numbers are raw",
        "outcome_coverage": "expected control outcomes require all episodes, never sparse diagnostics",
        "sensitivity_note": "all evaluation coefficients are descriptive; none are selected using evaluation",
    }
    paths["analysis_metadata"] = output_directory / "analysis_metadata.json"
    paths["analysis_metadata"].write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    if plots:
        paths.update(plot_sensitivity(tables["group_metrics"], output_directory))
    return paths


def plot_sensitivity(summary: list[dict], output_directory: Path) -> dict[str, Path]:
    """Plot held-out sensitivity at matched final endpoints without choosing winners."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fields = tuple(
        field for field in JOB_FIELDS
        if field not in (*VARIANT_FIELDS, "statistical_bonus_scale")
    )
    groups: dict[tuple, list[dict]] = defaultdict(list)
    for row in summary:
        if row["split"] == "evaluation" and row["endpoint_episode"] == row["episodes"]:
            groups[_key(row, fields)].append(row)
    paths = {}
    for key in sorted(groups, key=repr):
        rows = groups[key]
        fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
        for axis, metric, ylabel in zip(
            axes,
            ("cumulative_pseudo_regret", "late_mean_pseudo_regret_per_episode"),
            ("Cumulative pseudo-regret (raw reward units)", "Late mean pseudo-regret per episode"),
            strict=True,
        ):
            variants = sorted({_key(row, VARIANT_FIELDS) for row in rows}, key=repr)
            for variant in variants:
                selected = sorted(
                    (row for row in rows if row["metric"] == metric
                     and _key(row, VARIANT_FIELDS) == variant),
                    key=lambda row: row["statistical_bonus_scale"],
                )
                if not selected:
                    continue
                x = [row["statistical_bonus_scale"] for row in selected]
                y = [row["mean"] for row in selected]
                line, = axis.plot(x, y, marker="o", label=" / ".join(map(str, variant)))
                if all(row["ci95_low"] is not None for row in selected):
                    axis.fill_between(
                        x, [row["ci95_low"] for row in selected],
                        [row["ci95_high"] for row in selected], color=line.get_color(), alpha=0.13,
                    )
            axis.set_xscale("log" if all(row["statistical_bonus_scale"] > 0 for row in rows)
                            else "symlog", **({} if all(row["statistical_bonus_scale"] > 0
                                                       for row in rows) else {"linthresh": 0.001}))
            axis.set_xlabel("Statistical bonus coefficient")
            axis.set_ylabel(ylabel)
            axis.grid(alpha=0.2)
        exemplar = rows[0]
        fig.suptitle(
            f"{exemplar['study']} / {exemplar['tier']} / m={exemplar['resolution']} / "
            f"K={exemplar['episodes']} / late window={exemplar['late_window_episodes']}\n"
            f"{'SMOKE / INTEGRATION ONLY; ' if exemplar['episodes'] < 1000 else ''}"
            f"{exemplar['analysis_status']}; held-out sensitivity, no evaluation-based selection"
        )
        axes[0].legend(fontsize=7)
        fig.tight_layout()
        digest = hashlib.sha256(repr(key).encode()).hexdigest()[:10]
        name = f"sensitivity_{digest}"
        paths[name] = output_directory / f"{name}.png"
        fig.savefig(paths[name], dpi=160)
        plt.close(fig)
    return paths
