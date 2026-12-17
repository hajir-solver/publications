"""Basic aggregation and plotting for Milestone 6 smoke results."""

from __future__ import annotations

import csv
import json
import os
import tempfile
from pathlib import Path
from typing import Any


def aggregate_smoke(raw_path: Path, output_path: Path) -> list[dict[str, Any]]:
    """Convert one completed smoke result into a tidy episode table."""
    with raw_path.open(encoding="utf-8") as handle:
        raw = json.load(handle)
    if raw.get("status") != "completed" or raw.get("metadata", {}).get(
        "validation", {}
    ).get("status") != "passed":
        raise ValueError("only completed, validated results may be aggregated")

    rows = []
    resolved = raw["resolved"]
    for arm in raw["arms"]:
        for episode in arm["episodes"]:
            rows.append(
                {
                    "experiment": resolved["name"],
                    "tier": resolved["tier"],
                    "c_max": resolved["c_max"],
                    "resolution": resolved["resolution"],
                    "episodes": resolved["episodes"],
                    "seed": resolved["seed"],
                    "arm": arm["arm"],
                    "episode": episode["episode"],
                    "pseudo_regret": episode["pseudo_regret"],
                    "cumulative_pseudo_regret": episode["cumulative_pseudo_regret"],
                    "failure_entered": episode["failure_entered"],
                    "total_power": episode["total_power"],
                    "realized_return": episode["realized_return"],
                    "refreshed_rows": episode["learner_work"]["refreshed_rows"],
                    "evaluation_rows": episode["evaluation_work"]["value_rows"],
                    "runtime_seconds": episode["runtime_seconds"]["total"],
                }
            )
    _write_csv_atomic(rows, output_path)
    return rows


def plot_smoke(processed_path: Path, output_path: Path) -> None:
    """Plot one-seed cumulative pseudo-regret without running learning."""
    import matplotlib.pyplot as plt

    with processed_path.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    if not rows:
        raise ValueError("processed smoke table is empty")

    figure, axis = plt.subplots(figsize=(7.2, 4.5))
    arms = list(dict.fromkeys(row["arm"] for row in rows))
    for arm in arms:
        selected = [row for row in rows if row["arm"] == arm]
        axis.plot(
            [int(row["episode"]) for row in selected],
            [float(row["cumulative_pseudo_regret"]) for row in selected],
            label=arm,
        )
    axis.set_xlabel("Episode")
    axis.set_ylabel("Cumulative exact pseudo-regret")
    axis.set_title("Milestone 6 smoke diagnostic (one seed)")
    axis.legend(fontsize="small")
    axis.grid(alpha=0.25)
    figure.tight_layout()

    output_path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary_name = tempfile.mkstemp(
        prefix=f".{output_path.name}.",
        suffix=".tmp",
        dir=output_path.parent,
    )
    os.close(descriptor)
    temporary = Path(temporary_name)
    try:
        figure.savefig(temporary, format="png", dpi=150)
        os.replace(temporary, output_path)
    finally:
        plt.close(figure)
        temporary.unlink(missing_ok=True)


def _write_csv_atomic(rows: list[dict[str, Any]], destination: Path) -> None:
    if not rows:
        raise ValueError("cannot write an empty aggregate")
    destination.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary_name = tempfile.mkstemp(
        prefix=f".{destination.name}.",
        suffix=".tmp",
        dir=destination.parent,
    )
    temporary = Path(temporary_name)
    try:
        with os.fdopen(descriptor, "w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, destination)
    except BaseException:
        temporary.unlink(missing_ok=True)
        raise
