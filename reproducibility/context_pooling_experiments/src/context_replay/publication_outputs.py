"""Generate the figure, table, and checks reported in the paper."""

from __future__ import annotations

import json
import os
import tempfile
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from context_replay.laws import Tier
from context_replay.pools import PoolingMode, build_pool_layout

ARM_LABELS = {
    "nonlinear_context_replay": "Nonlinear context + replay",
    "context_no_replay": "Nonlinear context, no replay",
    "physical_table_replay": "Physical-state pooling + replay",
    "statewise_replay": "Statewise + replay",
}
ARM_ORDER = (
    "nonlinear_context_replay",
    "context_no_replay",
    "physical_table_replay",
    "statewise_replay",
)
COLORS = {
    "nonlinear_context_replay": "tab:blue",
    "context_no_replay": "tab:orange",
    "physical_table_replay": "tab:green",
    "statewise_replay": "tab:red",
}


def create_publication_outputs(
    processed_directory: Path,
    figure_directory: Path,
    work_pilot_path: Path,
) -> dict[str, Path]:
    """Create the final paper-facing artifacts from completed runs."""
    exact_final = pd.read_csv(
        processed_directory / "calibrated_exact_v1_final_cumulative.csv"
    )
    exact_late = pd.read_csv(
        processed_directory / "calibrated_exact_v1_final_1000.csv"
    )
    bonus = pd.read_csv(processed_directory / "bonus_diagnostic_v1.csv")
    tier_l = pd.read_csv(
        processed_directory / "calibrated_tier_l_gate_v1_final_1000.csv"
    )

    output_directory = processed_directory / "paper"
    outputs = {
        "figure_png": figure_directory / "paper_figure1.png",
        "figure_pdf": figure_directory / "paper_figure1.pdf",
        "table1_csv": output_directory / "paper_table1.csv",
        "table1_tex": output_directory / "paper_table1.tex",
        "tier_l_csv": output_directory / "paper_tier_l.csv",
        "bonus_csv": output_directory / "paper_bonus_calibration.csv",
        "work_csv": output_directory / "paper_work_summary.csv",
    }

    table1 = _main_table(exact_final, exact_late)
    tier_l_table = _tier_l_table(tier_l)
    bonus_table = _bonus_table(bonus)
    work_table = _work_table(work_pilot_path)

    _write_csv_atomic(table1, outputs["table1_csv"])
    _write_text_atomic(outputs["table1_tex"], _table1_latex(table1))
    _write_csv_atomic(tier_l_table, outputs["tier_l_csv"])
    _write_csv_atomic(bonus_table, outputs["bonus_csv"])
    _write_csv_atomic(work_table, outputs["work_csv"])
    _plot_paper_figure(
        table1,
        tier_l_table,
        outputs["figure_png"],
        outputs["figure_pdf"],
    )
    return outputs


def _main_table(final: pd.DataFrame, late: pd.DataFrame) -> pd.DataFrame:
    merged = final[["arm", "mean", "standard_error"]].merge(
        late[["arm", "mean", "standard_error"]],
        on="arm",
        suffixes=("_cumulative", "_last_1000"),
        validate="one_to_one",
    )
    pool_counts = {
        "nonlinear_context_replay": build_pool_layout(
            PoolingMode.CONTEXT_REPLAY, 20, Tier.EXACT, 4
        ).pools_per_stage,
        "context_no_replay": build_pool_layout(
            PoolingMode.CONTEXT_NO_REPLAY, 20, Tier.EXACT, 4
        ).pools_per_stage,
        "physical_table_replay": build_pool_layout(
            PoolingMode.PHYSICAL_REPLAY, 20, Tier.EXACT, 4
        ).pools_per_stage,
        "statewise_replay": build_pool_layout(
            PoolingMode.STATEWISE_REPLAY, 20, Tier.EXACT, 4
        ).pools_per_stage,
    }
    merged["pools_per_stage"] = merged["arm"].map(pool_counts)
    merged["arm_order"] = pd.Categorical(merged["arm"], ARM_ORDER, ordered=True)
    merged = merged.sort_values("arm_order").drop(columns="arm_order")
    merged["label"] = merged["arm"].map(ARM_LABELS)
    return merged[
        [
            "arm",
            "label",
            "pools_per_stage",
            "mean_cumulative",
            "standard_error_cumulative",
            "mean_last_1000",
            "standard_error_last_1000",
        ]
    ].reset_index(drop=True)


def _tier_l_table(tier_l: pd.DataFrame) -> pd.DataFrame:
    table = tier_l[["resolution", "arm", "mean", "standard_error"]].copy()
    context_counts = {
        resolution: build_pool_layout(
            PoolingMode.CONTEXT_REPLAY,
            20,
            Tier.SMOOTH,
            resolution,
        ).pools_per_stage
        for resolution in (2, 8, 14)
    }
    table["occupied_contexts_per_stage"] = table["resolution"].map(context_counts)
    table["label"] = table["arm"].map(ARM_LABELS)
    return table.rename(
        columns={
            "resolution": "m",
            "mean": "mean_last_1000",
            "standard_error": "standard_error_last_1000",
        }
    )[
        [
            "m",
            "occupied_contexts_per_stage",
            "arm",
            "label",
            "mean_last_1000",
            "standard_error_last_1000",
        ]
    ]


def _bonus_table(bonus: pd.DataFrame) -> pd.DataFrame:
    table = bonus.copy()
    table["label"] = table["arm"].map(ARM_LABELS)
    table["status"] = table["statistical_bonus_scale"].map(
        {
            1.0: "theory-certified default",
            0.25: "diagnostic",
            0.1: "calibrated experimental value",
        }
    )
    return table[
        [
            "arm",
            "label",
            "statistical_bonus_scale",
            "status",
            "mean_final_1000_pseudo_regret",
            "standard_error",
            "mean_late_early_stage_all_actions_clipped_fraction",
        ]
    ]


def _work_table(path: Path) -> pd.DataFrame:
    with path.open(encoding="utf-8") as stream:
        result = json.load(stream)
    if result.get("status") != "completed":
        raise ValueError("work pilot is not complete")
    if result["resolved"]["arms"] != ["nonlinear_context_replay"]:
        raise ValueError("work pilot must contain only nonlinear context replay")
    episodes = result["arms"][0]["episodes"]
    refreshed = np.asarray(
        [episode["learner_work"]["refreshed_rows"] for episode in episodes],
        dtype=float,
    )
    return pd.DataFrame(
        [
            {
                "arm": "nonlinear_context_replay",
                "episodes": len(episodes),
                "mean_refreshed_rows_per_episode": float(refreshed.mean()),
                "median_refreshed_rows_per_episode": float(np.median(refreshed)),
                "maximum_refreshed_rows": int(refreshed.max()),
                "full_fresh_rows": 20 * 12601,
            }
        ]
    )


def _plot_paper_figure(
    table1: pd.DataFrame,
    tier_l: pd.DataFrame,
    png: Path,
    pdf: Path,
) -> None:
    figure, axes = plt.subplots(1, 3, figsize=(11.8, 3.55))
    labels = table1["label"].tolist()
    y = np.arange(len(labels))
    colors = [COLORS[arm] for arm in table1["arm"]]

    axes[0].barh(
        y,
        table1["mean_cumulative"],
        xerr=table1["standard_error_cumulative"],
        color=colors,
        alpha=0.95,
        capsize=2.5,
    )
    axes[0].set_yticks(y, labels, fontsize=7.5)
    axes[0].invert_yaxis()
    axes[0].set_xlabel("Exact pseudo-regret")
    axes[0].set_title("(a) Final cumulative pseudo-regret", fontsize=9)
    axes[0].grid(axis="x", alpha=0.2)
    for index, value in enumerate(table1["mean_cumulative"]):
        axes[0].text(value + 80, index, f"{value:,.0f}", va="center", fontsize=7)

    axes[1].barh(
        y,
        table1["mean_last_1000"],
        xerr=table1["standard_error_last_1000"],
        color=colors,
        alpha=0.95,
        capsize=2.5,
    )
    axes[1].set_yticks(y, [""] * len(y))
    axes[1].invert_yaxis()
    axes[1].set_xlabel("Exact pseudo-regret per episode")
    axes[1].set_title("(b) Mean pseudo-regret, final 1,000 episodes", fontsize=9)
    axes[1].grid(axis="x", alpha=0.2)
    for index, value in enumerate(table1["mean_last_1000"]):
        axes[1].text(value + 0.012, index, f"{value:.3f}", va="center", fontsize=7)

    tier_order = (
        "nonlinear_context_replay",
        "physical_table_replay",
        "statewise_replay",
    )
    for arm in tier_order:
        group = tier_l[tier_l["arm"] == arm].sort_values("m")
        axes[2].errorbar(
            group["m"],
            group["mean_last_1000"],
            yerr=group["standard_error_last_1000"],
            color=COLORS[arm],
            marker="o",
            linewidth=1.6,
            capsize=2.5,
            label=ARM_LABELS[arm],
        )
    axes[2].set_xticks([2, 8, 14])
    axes[2].set_xlabel("Context resolution $m$")
    axes[2].set_ylabel("Final-1,000 mean pseudo-regret")
    axes[2].set_title("(c) Approximate-context refinement", fontsize=9)
    axes[2].grid(alpha=0.2)
    axes[2].legend(frameon=False, fontsize=6.7, loc="upper right")
    upper = axes[2].secondary_xaxis("top")
    upper.set_xticks([2, 8, 14], ["5", "49", "139"])
    upper.set_xlabel("Occupied contexts per stage", fontsize=7.5)
    upper.tick_params(labelsize=7)

    figure.tight_layout(w_pad=1.0)
    _save_figure_pair(figure, png, pdf)


def _table1_latex(frame: pd.DataFrame) -> str:
    lines = [
        r"\begin{tabular}{@{}lrrr@{}}",
        r"\toprule",
        r"Arm & Pools & Cum. & Last 1k ($\times 10^{-4}$) \\",
        r"\midrule",
    ]
    short_labels = {
        "nonlinear_context_replay": "Nonlinear context + replay",
        "context_no_replay": "Nonlinear context, no replay",
        "physical_table_replay": "Physical state + replay",
        "statewise_replay": "Statewise + replay",
    }
    for row in frame.itertuples(index=False):
        cumulative = f"${row.mean_cumulative:.0f}\\pm{row.standard_error_cumulative:.0f}$"
        late_mean = round(row.mean_last_1000 * 10_000)
        late_se = round(row.standard_error_last_1000 * 10_000)
        late = f"${late_mean}\\pm{late_se}$"
        line = (
            f"{short_labels[row.arm]} & {row.pools_per_stage} & "
            f"{cumulative} & {late} "
        )
        lines.append(line + r"\\")
    lines.extend([r"\bottomrule", r"\end{tabular}", ""])
    return "\n".join(lines)


def _write_csv_atomic(frame: pd.DataFrame, destination: Path) -> None:
    _write_text_atomic(destination, frame.to_csv(index=False))


def _save_figure_pair(figure: object, png: Path, pdf: Path) -> None:
    png.parent.mkdir(parents=True, exist_ok=True)
    for destination, file_format, dpi in (
        (pdf, "pdf", 300),
        (png, "png", 600),
    ):
        descriptor, temporary_name = tempfile.mkstemp(
            prefix=f".{destination.name}.",
            suffix=".tmp",
            dir=destination.parent,
        )
        os.close(descriptor)
        temporary = Path(temporary_name)
        try:
            figure.savefig(  # type: ignore[attr-defined]
                temporary,
                format=file_format,
                dpi=dpi,
                bbox_inches="tight",
            )
            os.replace(temporary, destination)
        finally:
            temporary.unlink(missing_ok=True)
    plt.close(figure)


def _write_text_atomic(destination: Path, content: str) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary_name = tempfile.mkstemp(
        prefix=f".{destination.name}.",
        suffix=".tmp",
        dir=destination.parent,
    )
    temporary = Path(temporary_name)
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8") as stream:
            stream.write(content)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, destination)
    except BaseException:
        temporary.unlink(missing_ok=True)
        raise
