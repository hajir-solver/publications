"""Record prospective coefficient selections before the remaining evaluation runs."""

import csv
import json
import sys
from datetime import UTC, datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from context_replay.rebuttal import load_suite, source_fingerprint, validate_complete
from context_replay.rebuttal_analysis import group_metrics, seed_metrics, select_calibration


def write_csv(path, rows):
    fields = list(dict.fromkeys(k for row in rows for k in row))
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def main():
    root = ROOT / "results/rebuttal"
    target = root / "analysis_calibration"
    _, jobs = load_suite(ROOT / "configs/rebuttal_full.yaml")
    calibration = [j for j in jobs if j.split == "calibration"]
    assert len(calibration) == 125
    fingerprint = source_fingerprint()
    assert fingerprint == "aa35b261e4fc3225278f6d21a760a7dae2d84b93959de78cb2295db2bf7e43d0"
    rows, files = [], []
    for job in calibration:
        path = root / "raw" / f"{job.job_id}.json"
        assert validate_complete(path, job, fingerprint), path
        rows.extend(seed_metrics(json.loads(path.read_text()), endpoints=(10000,), late_window=1000))
        files.append(str(path.relative_to(ROOT)))
    selections = select_calibration(rows, [j.to_dict() for j in jobs])
    assert len(selections) == 6
    target.mkdir(exist_ok=True)
    old = target / "selected_scales.csv"
    if old.exists():
        previous = {r["arm"]: float(r["selected_statistical_bonus_scale"])
                    for r in csv.DictReader(old.open())}
        assert previous == {r["arm"]: r["selected_statistical_bonus_scale"] for r in selections}
        print("Existing calibration selections agree; preserved.")
        return
    write_csv(target / "selected_scales.csv", selections)
    write_csv(target / "calibration_seed_metrics.csv", rows)
    write_csv(target / "calibration_group_metrics.csv", group_metrics(rows))
    (target / "calibration_metadata.json").write_text(json.dumps({
        "recorded_utc": datetime.now(UTC).isoformat(), "completed_calibration_jobs": 125,
        "evaluation_files_read": 0, "calibration_seeds": list(range(101, 106)),
        "objective": "mean final cumulative pseudo-regret at K=10000, separately by arm",
        "tie_rule": "largest coefficient among exact objective ties",
        "source_sha256": fingerprint, "input_files": files,
    }, indent=2) + "\n")
    for row in selections:
        print(row["arm"], "selected", row["selected_statistical_bonus_scale"],
              "calibration mean", row["calibration_mean_cumulative_pseudo_regret"])


if __name__ == "__main__":
    main()
