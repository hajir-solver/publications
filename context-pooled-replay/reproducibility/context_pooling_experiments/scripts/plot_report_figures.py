"""Compact static scientific figures from validated report and diagnostic tables."""

import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results/rebuttal"


def rows(path):
    with path.open() as stream:
        return list(csv.DictReader(stream))


def main():
    target = OUT / "report_tables"
    approximate = rows(target / "tier_l_comparison.csv")
    fig, axes = plt.subplots(1, 2, figsize=(11, 5.1), constrained_layout=True)
    variants = [
        ("nonlinear_context_replay", "original", "Context replay: original tolerance"),
        ("nonlinear_context_replay", "cell_center", "Context replay: tighter certified tolerance"),
        ("physical_table_replay", "original", "Physical-state pooling"),
        ("statewise_replay", "original", "Statewise replay"),
    ]
    for arm, tolerance, label in variants:
        group = sorted([r for r in approximate if r["arm"] == arm and r["tolerance"] == tolerance],
                       key=lambda r: int(r["resolution"]))
        assert len(group) == 3 and all(int(r["n_seeds"]) == 20 for r in group)
        x = [int(r["resolution"]) for r in group]
        for ax, metric in zip(axes, ("cumulative_regret", "final_1000_regret_per_episode"), strict=True):
            y = [float(r[f"{metric}_mean"]) for r in group]
            line, = ax.plot(x, y, "o-", label=label)
            ax.fill_between(x, [float(r[f"{metric}_ci95_low"]) for r in group],
                            [float(r[f"{metric}_ci95_high"]) for r in group],
                            alpha=.15, color=line.get_color())
            ax.set_xticks((2, 8, 14))
            ax.set_xlabel("Context resolution m")
            ax.grid(alpha=.2)
    axes[0].set_ylabel("Cumulative pseudo-regret (raw reward units)")
    axes[1].set_ylabel("Final-1,000 mean pseudo-regret per episode")
    fig.legend(*axes[0].get_legend_handles_labels(), fontsize=8,
               loc="outside lower center", ncol=2)
    fig.suptitle("Tier L: fixed coefficient 0.1, 20 paired seeds, K=10,000\n"
                 "Pointwise 95% seed-bootstrap intervals; reference copies across m are not independent", fontsize=11)
    fig.savefig(target / "tier_l_comparison.png", dpi=180)
    fig.savefig(target / "tier_l_comparison.pdf")
    plt.close(fig)

    diagnostics = rows(OUT / "supplementary/diagnostic_seed_summary.csv")
    selected = {r["arm"]: float(r["selected_statistical_bonus_scale"])
                for r in rows(OUT / "analysis_full/selected_scales.csv")}
    arms = ["nonlinear_context_replay", "context_no_replay", "physical_table_replay",
            "statewise_replay", "state_action_no_replay"]
    labels = ["Context\nreplay", "Context\nno replay", "Physical\npooling",
              "Statewise\nreplay", "State-action\nno replay"]
    metrics = [
        ("late_clipping_fraction", "All-action clipping fraction\n(episodes 9001–10000, stages 1–10)"),
        ("clipping_changed_argmax_fraction", "Clipping changes greedy action\n(only fully observed rows)"),
        ("chosen_span_fraction_of_horizon_mean", "Continuation span / remaining horizon"),
        ("chosen_bonus_mean", "Chosen-action mean bonus\n(observed pools only)"),
        ("chosen_directional_error_mean", "Mean signed Bellman error\n(observed pools only)"),
        ("chosen_bonus_covers_error_fraction", "Bonus ≥ signed directional error\n(observed pools only)"),
    ]
    fig, axes = plt.subplots(2, 3, figsize=(14, 8), constrained_layout=True)
    for ax, (metric, title) in zip(axes.flat, metrics, strict=True):
        for offset, mode, color in ((-.18, "coefficient 1", "#687787"),
                                    (.18, "separately calibrated", "#087f8c")):
            for i, arm in enumerate(arms):
                coefficient = 1.0 if mode == "coefficient 1" else selected[arm]
                matches = [r for r in diagnostics if r["study"] == "exact" and r["arm"] == arm
                           and float(r["statistical_bonus_scale"]) == coefficient and r["metric"] == metric]
                assert len(matches) == 1
                r = matches[0]
                if not r["mean"]:
                    ax.text(i + offset, .02, "n/a", rotation=90, ha="center", va="bottom",
                            fontsize=7, transform=ax.get_xaxis_transform(), color=color)
                    continue
                mean = float(r["mean"])
                low, high = float(r["ci95_low"]), float(r["ci95_high"])
                ax.bar(i + offset, mean, width=.34, color=color,
                       label=mode if i == 0 else None)
                ax.errorbar(i + offset, mean, yerr=[[max(0, mean-low)], [max(0, high-mean)]],
                            fmt="none", ecolor="#202020", capsize=2, linewidth=.8)
        ax.axhline(0, linewidth=.6, color="#606060")
        ax.set_xticks(np.arange(len(arms)), labels, fontsize=8)
        ax.set_title(title, fontsize=10)
        ax.grid(axis="y", alpha=.15)
        if "fraction" in metric:
            ax.set_ylim(-.03, 1.07)
    axes[0, 0].legend(fontsize=8)
    fig.suptitle("Exact-context diagnostics: mean and 95% intervals across 20 independent seeds\n"
                 "Sampled checkpoints except late clipping; absorbing rows included; undefined observations excluded", fontsize=12)
    fig.savefig(target / "diagnostic_comparison.png", dpi=180)
    fig.savefig(target / "diagnostic_comparison.pdf")
    plt.close(fig)
    print("Wrote Tier-L and diagnostic comparison figures.")


if __name__ == "__main__":
    main()
