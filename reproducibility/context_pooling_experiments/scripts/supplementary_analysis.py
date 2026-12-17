"""Seed-level diagnostic uncertainty and repeated-reference verification."""

from __future__ import annotations

import csv
import hashlib
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results/rebuttal"
GROUP = ("study", "arm", "resolution", "statistical_bonus_scale", "tolerance_mode")
METRICS = (
    "late_clipping_fraction", "clipping_changed_argmax_fraction",
    "chosen_bonus_covers_error_fraction", "chosen_local_optimism_violated_fraction",
    "value_optimism_violated_fraction", "chosen_bonus_mean", "chosen_directional_error_mean",
    "chosen_span_fraction_of_horizon_mean", "chosen_successor_value_span_mean",
    "sampling_l1_mean", "pooling_l1_mean", "total_l1_mean",
)
DENOMINATORS = (
    "sampled_rows", "clipping_eligible_all_seen_rows", "chosen_seen_rows",
    "selected_pool_error_rows", "clipping_changed_argmax_denominator",
    "chosen_bonus_covers_error_denominator", "chosen_directional_error_n",
    "chosen_span_fraction_of_horizon_n", "late_clipping_denominator",
)


def write_csv(path, rows):
    fields = list(dict.fromkeys(k for row in rows for k in row))
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def main():
    metadata = json.loads((OUT / "analysis_full/analysis_metadata.json").read_text())
    assert metadata["analysis_status"] == "complete_planned_grid"
    assert metadata["expected_jobs"] == metadata["completed_jobs"] == 865
    target = OUT / "supplementary"
    target.mkdir(exist_ok=True)
    with (OUT / "diagnostics_full/diagnostics_by_job.csv").open() as stream:
        rows = [r for r in csv.DictReader(stream) if r["split"] == "evaluation"]
    groups = defaultdict(list)
    for row in rows:
        if row["diagnostic_scope"] == "sampled_checkpoint_rows_only":
            groups[tuple(row[field] for field in GROUP)].append(row)
    rng = np.random.default_rng(0)
    summaries, denominators = [], []
    for key, group in sorted(groups.items()):
        assert len(group) == 20
        assert {int(r["seed"]) for r in group} == set(range(201, 221))
        identity = dict(zip(GROUP, key, strict=True))
        for metric in METRICS:
            values = np.array([float(r[metric]) for r in group if r.get(metric) != ""])
            if not len(values):
                summaries.append({**identity, "metric": metric, "n_eligible_seeds": 0,
                                  "mean": None, "standard_error": None,
                                  "ci95_low": None, "ci95_high": None})
                continue
            boot = values[rng.integers(0, len(values), size=(5000, len(values)))].mean(1)
            low, high = np.quantile(boot, (0.025, 0.975))
            summaries.append({**identity, "metric": metric, "n_eligible_seeds": len(values),
                              "mean": float(values.mean()),
                              "standard_error": float(values.std(ddof=1) / np.sqrt(len(values)))
                              if len(values) > 1 else None,
                              "ci95_low": float(low) if len(values) > 1 else None,
                              "ci95_high": float(high) if len(values) > 1 else None})
        for field in DENOMINATORS:
            values = [int(r[field]) for r in group]
            denominators.append({**identity, "denominator": field, "n_seeds": len(values),
                                 "minimum_per_seed": min(values), "maximum_per_seed": max(values),
                                 "total_observations": sum(values),
                                 "independent_statistical_unit": "seed, not observations"})
    write_csv(target / "diagnostic_seed_summary.csv", summaries)
    write_csv(target / "diagnostic_denominators.csv", denominators)

    # Physical/statewise reference copies at different m must not become extra seeds.
    duplicate_groups = defaultdict(list)
    for path in sorted((OUT / "raw").glob("approximate_*.json")):
        raw = json.loads(path.read_text())
        job = raw["job"]
        if job["arm"] not in ("physical_table_replay", "statewise_replay"):
            continue
        digest = hashlib.sha256()
        for episode in raw["episodes"]:
            digest.update(episode["trajectory_digest"].encode())
            # Timing fluctuates; scientific episode outcomes must be identical.
            scientific = {k: v for k, v in episode.items() if k != "rollout_seconds"}
            digest.update(json.dumps(scientific, sort_keys=True, separators=(",", ":")).encode())
        duplicate_groups[job["arm"], job["seed"]].append(
            (job["resolution"], digest.hexdigest()))
    repeated = []
    assert len(duplicate_groups) == 40
    for (arm, seed), entries in sorted(duplicate_groups.items()):
        assert sorted(m for m, _ in entries) == [2, 8, 14]
        assert len({digest for _, digest in entries}) == 1
        repeated.append({"arm": arm, "seed": seed, "resolutions": "2,8,14",
                         "identical_scientific_episode_records": True,
                         "independent_seed_count": 1, "sha256": entries[0][1]})
    write_csv(target / "tier_l_repeated_reference_check.csv", repeated)
    worker_rows = []
    for path in sorted((OUT / "orchestration").glob("*_batches.jsonl")):
        for line in path.read_text().splitlines():
            batch = json.loads(line)
            worker_rows.append({"phase_log": path.name, "batch": batch["label"],
                                "workers": batch["workers"],
                                "new_completed_jobs": batch["new_completed_jobs"],
                                "wall_seconds": batch["wall_seconds"],
                                "completed_jobs_per_hour": batch["completed_jobs_per_hour"],
                                "is_worker_trial": "/trial" in batch["label"],
                                **{k: v for k, v in batch["memory"].items()
                                   if k != "pressure_reasons"},
                                "pressure_reasons": json.dumps(batch["memory"]["pressure_reasons"])})
    if worker_rows:
        write_csv(OUT / "orchestration/worker_throughput_memory.csv", worker_rows)
    (target / "statistical_notes.txt").write_text(
        "Diagnostic means and pointwise percentile bootstrap 95% intervals use whole-seed summaries "
        "(5,000 bootstrap draws, RNG seed 0). Undefined diagnostic fractions are excluded; "
        "n_eligible_seeds and per-seed eligibility denominators are explicit. Sampling rows are "
        "dependent and are not independent experimental replications. Results for each m are "
        "separate matched comparisons. The three physical/statewise copies of a seed are never "
        "pooled as three independent seeds. Diagnostic observations cover sampled checkpoints "
        "throughout training; late clipping uses episodes 9001–10000, stages 1–10, including "
        "unseen and absorbing rows (10,000 executed decisions per seed). Sampled diagnostics "
        "also include absorbing rows. Signed directional-error means can cancel positive and "
        "negative errors; they are not mean absolute errors. A value-optimism check is "
        "diagnostic evidence, not a proof of simultaneous optimism.\n")
    print("Wrote seed-level diagnostic intervals and verified 40 repeated-reference groups.")


if __name__ == "__main__":
    main()
