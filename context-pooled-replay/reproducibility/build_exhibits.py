"""Build Table 1 rows and appendix Tables and Figures S.1–S.5 from saved results.

Run 'python build_exhibits.py context_pooling_experiments rebuilt' for just
these displays. To check the records and rebuild Figure 1 as well, use
'python reproduce.py rebuilt'. Neither command trains a learner.
"""

import argparse
import json
from pathlib import Path
from statistics import fmean

import matplotlib as mpl
import numpy as np
import pandas as pd
from matplotlib.figure import Figure
from matplotlib.ticker import NullLocator

ENDPOINT = 10_000
EXACT_RESOLUTION = 4
APPROX_RESOLUTIONS = (2, 8, 14)
APPROX_SCALE = 0.1
ALLOWANCES = {"original": 1.15, "cell_center": 0.575}
INTERNAL_SCALES = (0.03, 0.1, 0.25, 1.0)
UCBVI_SCALES = (1e-4, 1e-3, 1e-2, 0.1, 1.0)
CHECKPOINTS = (100, 1_000, ENDPOINT)
TIMING_SCALES = (1.0, 0.1)
CALIBRATION_SEEDS = set(range(101, 106))
EVALUATION_SEEDS = set(range(201, 221))
CUMULATIVE = "cumulative_pseudo_regret"
LATE = "late_mean_pseudo_regret_per_episode"
SCALE = "statistical_bonus_scale"

CONTEXT = "nonlinear_context_replay"
PHYSICAL = "physical_table_replay"
STATEWISE = "statewise_replay"
METHODS = {
    CONTEXT: "Context + replay",
    "context_no_replay": "Context, no replay",
    PHYSICAL: "Physical + replay",
    STATEWISE: "Statewise + replay",
    "state_action_no_replay": "State-action, no replay",
    "ucbvi_ch": "UCBVI-CH",
}
PLANNERS = {
    "ambient_fresh": "Full sweep",
    "component_fresh": "Restricted sweep",
    "lazy": "Lazy refresh",
}


def require(condition, message):
    if not condition:
        raise ValueError(message)


class Study:
    """Read the saved analysis once and select the records for each exhibit."""

    def __init__(self, root: Path):
        results = root / "results" / "rebuttal"

        def read(name):
            return pd.read_csv(results / f"{name}.csv", float_precision="round_trip")

        def final(name):
            data = read(f"analysis_full/{name}")
            return data[data.endpoint_episode == ENDPOINT]

        jobs = final("seed_metrics")
        require(len(jobs) == jobs.job_id.nunique() == 865, "Expected 865 distinct final records")
        self.evaluation = jobs[jobs.split == "evaluation"]
        self.calibration = jobs[jobs.split == "calibration"]
        self.groups = final("group_metrics").query("split == 'evaluation'")
        self.paired = final("paired_differences")
        selected = read("analysis_full/selected_scales").set_index("arm", verify_integrity=True)
        self.choices = selected.selected_statistical_bonus_scale.to_dict()
        require(set(self.choices) == set(METHODS), "Incomplete set of calibrated methods")
        self.diagnostics = read("supplementary/diagnostic_seed_summary")
        self.curves = read("diagnostics_full/learningcurves_by_seed").query(
            "split == 'evaluation' and study == 'exact'"
        )
        self.timings = read("runtime/timing_summary")
        self.memory = read("runtime/timing_seed_medians")
        audit = json.loads((results / "environment_audit.json").read_text(encoding="utf-8"))
        self.grids = {grid["resolution"]: grid for grid in audit["tier_l_tolerances"]}
        require(set(self.grids) == set(APPROX_RESOLUTIONS), "Unexpected Tier L resolutions")

    def sample(self, arm, scale=None, resolution=EXACT_RESOLUTION, mode="original"):
        """Return one final measurement per evaluation seed, in seed order."""
        exact = resolution == EXACT_RESOLUTION
        if scale is None:
            scale = self.choices[arm] if exact else APPROX_SCALE
        data = self.evaluation
        rows = data[
            (data.study == ("exact" if exact else "approximate"))
            & (data.arm == arm)
            & (data[SCALE] == scale)
            & (data.resolution == resolution)
            & (data.tolerance_mode == mode)
        ]
        require(
            sorted(rows.seed) == sorted(EVALUATION_SEEDS),
            f"Invalid evaluation seed set for {arm}, c={scale}, m={resolution}, {mode}",
        )
        return rows.sort_values("seed")

    def contrast(self, arm, metric=CUMULATIVE, resolution=EXACT_RESOLUTION, mode="original"):
        """Other method minus context replay, with the saved paired bootstrap interval.

        In S.2 this reports the excess regret of each calibrated method. In
        S.3 and Figure S.4 it reports the saving relative to physical pooling
        at c=0.1. The saved pair can be in either order.
        """
        comparison = "calibrated" if resolution == EXACT_RESOLUTION else "matched_scale"
        data = self.paired
        pairs = data[
            (data.metric == metric)
            & (data.resolution == resolution)
            & (data.comparison_mode == comparison)
        ]
        forward = (
            (pairs.left_arm == arm)
            & (pairs.left_tolerance_mode == "original")
            & (pairs.right_arm == CONTEXT)
            & (pairs.right_tolerance_mode == mode)
        )
        reverse = (
            (pairs.right_arm == arm)
            & (pairs.right_tolerance_mode == "original")
            & (pairs.left_arm == CONTEXT)
            & (pairs.left_tolerance_mode == mode)
        )
        rows = pairs[forward | reverse]
        label = f"{arm} vs context replay, m={resolution}, {mode}, {metric}"
        require(len(rows) == 1, f"Expected one contrast for {label}, got {len(rows)}")
        pair = rows.iloc[0]
        require(pair.n_seeds == len(EVALUATION_SEEDS), f"Missing pairs for {label}")
        mean, low, high = pair["mean"], pair.ci95_low, pair.ci95_high
        if pair.left_arm == CONTEXT:
            mean, low, high = -mean, -high, -low

        other = self.sample(arm, resolution=resolution)
        context = self.sample(CONTEXT, resolution=resolution, mode=mode)
        expected = other[metric].mean() - context[metric].mean()
        require(abs(mean - expected) < 1e-8 and low <= high, f"Inconsistent contrast for {label}")
        return mean, low, high

    def timing(self, planner, coefficient):
        data = self.timings
        rows = data[(data.coefficient == coefficient) & (data.method == planner)].sort_values(
            "checkpoint"
        )
        require(
            tuple(rows.checkpoint) == CHECKPOINTS and (rows.n_seeds == 5).all(),
            f"Incomplete timings for {planner}, c={coefficient}",
        )
        return rows


# LaTeX tables. Table 1 uses standard errors. Paired intervals in S.2
# and S.3 are computed on differences before resampling the seeds.
def decimal(value, digits=1):
    require(np.isfinite(value), "Cannot typeset a nonfinite number")
    return f"{value:,.{digits}f}".replace("-", r"$-$")


def interval(low, high, digits=1):
    return f"[{decimal(low, digits)}, {decimal(high, digits)}]"


def coefficient(value):
    powers = {1e-4: r"$10^{-4}$", 1e-3: r"$10^{-3}$", 1e-2: r"$10^{-2}$"}
    return powers.get(value, f"{value:g}")


def latex_row(cells):
    return " & ".join(cells) + r" \\"


def write_table(path, columns, header, rows, group_headers=()):
    """Accept cell lists for data and literal LaTeX for rules and section labels."""
    lines = [
        r"\begin{tabular*}{\linewidth}{@{\extracolsep{\fill}}" + columns + r"@{}}",
        r"\toprule",
        *group_headers,
        header + r" \\",
        r"\midrule",
    ]
    for row in rows:
        if isinstance(row, str):
            lines.append(row)
        else:
            width = len(row) + int(r"\multicolumn{2}" in row[0])
            require(width == len(columns), f"Wrong column count in {path.name}: {row}")
            lines.append(latex_row(row))
    lines.extend([r"\bottomrule", r"\end{tabular*}"])
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def calibration_table(study, directory):
    """S.1. Recompute each choice on calibration seeds only."""
    rows = []
    calibration = study.calibration
    for arm, name in METHODS.items():
        grouped = calibration[calibration.arm == arm].groupby(SCALE)
        scores = grouped[CUMULATIVE].agg(fmean)
        scales = UCBVI_SCALES if arm == "ucbvi_ch" else INTERNAL_SCALES
        require(tuple(scores.index) == scales, f"Wrong coefficient grid for {arm}")
        for scale, group in grouped:
            require(
                sorted(group.seed) == sorted(CALIBRATION_SEEDS),
                f"Invalid calibration seeds for {arm}, {scale}",
            )
        # An exact tie in mean cumulative regret favors the larger coefficient.
        best = min(scales, key=lambda c: (scores[c], -c))
        require(best == study.choices[arm], f"Calibration choice mismatch for {arm}")
        if arm == "ucbvi_ch":
            rows.extend(
                [
                    r"\midrule",
                    r"Method & $10^{-4}$ & $10^{-3}$ & $10^{-2}$ & $0.1$ & $1$ & Selected $c$ \\",
                    r"\midrule",
                ]
            )
        else:
            name = r"\multicolumn{2}{@{}l}{" + name + "}"
        values = [
            r"\textbf{" + decimal(v) + "}" if c == best else decimal(v) for c, v in scores.items()
        ]
        rows.append([name, *values, coefficient(best)])
    header = r"\multicolumn{2}{@{}l}{Method} & $0.03$ & $0.1$ & $0.25$ & $1$ & Selected $c$"
    write_table(directory / "s1.tex", "lrrrrrr", header, rows)


def exact_tables(study, directory):
    """Table 1 and S.2. Use the same held-out data in the main and appendix tables."""
    main_rows = []
    rows = []
    for arm, name in METHODS.items():
        calibrated = study.sample(arm)
        unscaled = study.sample(arm, scale=1.0)
        cells = [name, coefficient(study.choices[arm])]
        for metric, digits in [(CUMULATIVE, 0), (LATE, 4)]:
            values = calibrated[metric]
            cells.append(
                decimal(values.mean(), digits) + r" $\pm$ " + decimal(values.sem(), digits)
            )
        main_rows.append(latex_row(cells))

        excess = ["---", "---"]
        if arm != CONTEXT:
            mean, low, high = study.contrast(arm)
            excess = [decimal(mean), interval(low, high)]
        rows.append(
            [
                name,
                decimal(calibrated[CUMULATIVE].mean()),
                decimal(calibrated[LATE].mean(), 4),
                *excess,
                decimal(unscaled[CUMULATIVE].mean()),
                decimal(unscaled[LATE].mean(), 4),
            ]
        )
    (directory / "main_rows.tex").write_text("\n".join(main_rows) + "\n", encoding="utf-8")
    group_headers = [
        r"\multicolumn{1}{l}{} & \multicolumn{4}{c}{Separate calibration} & "
        r"\multicolumn{2}{c}{$c=1$} \\",
        r"\cmidrule(lr){2-5}\cmidrule(l){6-7}",
    ]
    header = r"Method & Cum. & Late & Excess & Paired 95\% interval & Cum. & Late"
    write_table(directory / "s2.tex", "lrrrrrr", header, rows, group_headers)


def approximate_table(study, directory):
    """S.3. Measured radii and diameters are checks on the two analytic allowances."""
    rows = []
    for m in APPROX_RESOLUTIONS:
        grid = study.grids[m]
        radius = max(cell["reference_max_l1_radius"] for cell in grid["contexts"])
        diameter = max(cell["max_l1_diameter"] for cell in grid["contexts"])
        require(radius <= ALLOWANCES["cell_center"] / m, f"Center bound violated at m={m}")
        require(diameter <= ALLOWANCES["original"] / m, f"Diameter bound violated at m={m}")
        if rows:
            rows.append(r"\addlinespace[3pt]")
        grid_cells = [
            str(m),
            str(grid["contexts_per_stage"]),
            decimal(radius, 4),
            decimal(diameter, 4),
        ]
        for mode, factor in ALLOWANCES.items():
            sample = study.sample(CONTEXT, resolution=m, mode=mode)
            gain, low, high = study.contrast(PHYSICAL, LATE, m, mode)
            rows.append(
                [
                    *grid_cells,
                    decimal(factor / m, 6),
                    decimal(sample[CUMULATIVE].mean()),
                    decimal(sample[LATE].mean(), 4),
                    decimal(gain, 4),
                    interval(low, high, 4),
                ]
            )
            grid_cells = [""] * 4
    header = (
        r"$m$ & Pools & Radius & Diam. & $\varepsilon_h$ & Cum. & Late & Gain & "
        r"Paired 95\% interval"
    )
    write_table(directory / "s3.tex", "rrrrrrrrr", header, rows)


def outcomes_table(study, directory):
    """S.4. Exact expected outcomes in the final 1,000 episodes."""
    metrics = (
        "late_mean_policy_value",
        "late_mean_expected_failure_probability",
        "late_mean_expected_squared_power",
        "late_mean_expected_live_steps",
    )

    def outcomes(label, sample):
        return [label, *(decimal(sample[key].mean(), 4) for key in metrics)]

    rows = [r"\multicolumn{5}{@{}l}{\emph{Tier E, calibrated}} \\"]
    for arm, name in METHODS.items():
        rows.append(outcomes(name, study.sample(arm)))
    rows.extend([r"\midrule", r"\multicolumn{5}{@{}l}{\emph{Tier L, $m=14$, $c=0.1$}} \\"])
    for arm, label, mode in [
        (CONTEXT, "Context, diameter", "original"),
        (CONTEXT, "Context, center", "cell_center"),
        (PHYSICAL, METHODS[PHYSICAL], "original"),
        (STATEWISE, METHODS[STATEWISE], "original"),
    ]:
        rows.append(outcomes(label, study.sample(arm, resolution=14, mode=mode)))
    header = "Method & Expected return & Failure probability & Squared power & Live decisions"
    write_table(directory / "s4.tex", "lrrrr", header, rows)


def timing_table(study, directory):
    """S.5. Convert seconds to milliseconds after aggregating the timing trials."""
    rows = []
    for planner, label in PLANNERS.items():
        data = study.memory
        final = data[(data.checkpoint == ENDPOINT) & (data.method == planner)]
        counts = final.evaluated_rows
        sizes = final.retained_value_array_payload_bytes
        require(
            len(final) == 10 and counts.nunique(dropna=False) == sizes.nunique(dropna=False) == 1,
            f"Inconsistent final work or array sizes for {planner}",
        )
        row = [label, decimal(counts.iloc[0], 0), decimal(sizes.iloc[0], 0)]
        for scale in TIMING_SCALES:
            summary = study.timing(planner, scale).iloc[-1]
            row.extend(
                [
                    decimal(summary["mean"] * 1000, 3),
                    interval(summary.ci95_low * 1000, summary.ci95_high * 1000, 3),
                ]
            )
        rows.append(row)
    header = r"Planner & Rows & Array bytes & $c=1$ & 95\% interval & $c=0.1$ & 95\% interval"
    write_table(directory / "s5.tex", "lrrrrrr", header, rows)


# The figure dimensions and margins below are in points at the paper's print size.
BLUE, ORANGE, GREEN, GREY = "#00568C", "#B1450B", "#006945", "#50535C"
INK, RULE = "#162631", "#D7DFE4"
ARM_STYLES = {
    CONTEXT: (BLUE, "o", "-"),
    "context_no_replay": (ORANGE, "s", "--"),
    PHYSICAL: (GREEN, "^", "-."),
    STATEWISE: (GREY, "D", ":"),
}
PLANNER_STYLES = {
    "ambient_fresh": (GREY, "D", "--"),
    "component_fresh": (GREEN, "s", "-."),
    "lazy": (BLUE, "o", "-"),
}
PLOT_STYLE = {
    "pdf.fonttype": 42,
    "font.family": "sans-serif",
    "font.sans-serif": ["Liberation Sans", "Arial", "DejaVu Sans"],
    "font.size": 8.5,
    "axes.labelsize": 9,
    "text.color": INK,
    "axes.labelcolor": INK,
    "axes.edgecolor": INK,
    "axes.linewidth": 0.6,
    "xtick.color": INK,
    "ytick.color": INK,
    "xtick.labelsize": 8.2,
    "ytick.labelsize": 8.2,
    "legend.fontsize": 8.1,
    "lines.linewidth": 1.45,
    "lines.markersize": 4,
    "legend.frameon": False,
    "legend.handlelength": 1.9,
    "legend.handletextpad": 0.5,
    "mathtext.fontset": "dejavusans",
    "axes.spines.right": False,
    "axes.spines.top": False,
}


def style_axes(ax):
    ax.set_axisbelow(True)
    ax.grid(axis="y", color=RULE, linewidth=0.55)
    ax.tick_params(which="major", width=0.6, length=2.6, pad=2)


def single_panel(left=31, top=26):
    width, height = 232, 156
    fig = Figure(figsize=(width / 72, height / 72), facecolor="white")
    ax = fig.add_axes(
        [left / width, 26 / height, (width - left - 9) / width, (height - 26 - top) / height]
    )
    style_axes(ax)
    return fig, ax


def legend(fig, handles, columns=2, size=8.1):
    fig.legend(
        handles=handles,
        ncol=columns,
        loc="upper center",
        bbox_to_anchor=(0.53, 1.007),
        columnspacing=1.25,
        fontsize=size,
        labelspacing=0.35,
        borderaxespad=0,
        handlelength=1.85,
    )


def scale_axis(ax):
    ax.set_xscale("log")
    ax.set_xlim(0.024, 1.23)
    ax.set_xticks(INTERNAL_SCALES, [f"{c:g}" for c in INTERNAL_SCALES])
    ax.xaxis.set_minor_locator(NullLocator())
    ax.set_xlabel(r"Statistical multiplier $c$", labelpad=1)


def plot_interval(ax, x, low, high):
    """Draw the archived percentile endpoints, which need not be symmetric."""
    require(np.isfinite([low, high]).all() and np.all(low <= high), "Invalid interval")
    ax.vlines(x, low, high, colors=INK, lw=0.9, zorder=6)
    ax.plot(
        np.repeat(x, 2),
        np.column_stack([low, high]).ravel(),
        marker="_",
        ls="none",
        color=INK,
        ms=4.5,
        mew=0.65,
        zorder=7,
    )


def learning_curves(study):
    """Figure S.1. Pointwise means and one standard error on the calibrated runs."""
    fig, ax = single_panel()
    handles = []
    for arm, (color, marker, style) in ARM_STYLES.items():
        data = study.curves
        points = data[(data.arm == arm) & (data[SCALE] == study.choices[arm])]
        grouped = points.groupby("episode")[CUMULATIVE]
        require(
            len(grouped) == 100
            and set(points.seed) == EVALUATION_SEEDS
            and (grouped.size() == len(EVALUATION_SEEDS)).all()
            and not points.duplicated(["episode", "seed"]).any(),
            f"Expected 100 checkpoints per evaluation seed for {arm}",
        )
        endpoint = points[points.episode == ENDPOINT].sort_values("seed")
        np.testing.assert_allclose(
            endpoint[CUMULATIVE], study.sample(arm)[CUMULATIVE], err_msg=f"Curve endpoint for {arm}"
        )
        means = grouped.mean()
        x = means.index.to_numpy() / 1000
        y = means.to_numpy() / 1000
        se = grouped.sem().to_numpy() / 1000
        ax.fill_between(x, y - se, y + se, color=color, alpha=0.23, lw=0)
        (line,) = ax.plot(
            x,
            y,
            marker=marker,
            markevery=[12, 32, 52, 72, 92],
            color=color,
            ls=style,
            label=METHODS[arm],
            ms=3.3,
        )
        handles.append(line)
    ax.set(xlim=(0, 10.24), ylim=(0, 12.4), xticks=range(0, 11, 2), yticks=range(0, 13, 3))
    ax.set_ylabel("Cumulative regret (thousands)", labelpad=2)
    ax.set_xlabel("Episodes (thousands)", labelpad=2)
    legend(fig, handles)
    return fig


def sensitivity_line(ax, data, arm, metric, label, style, factor=1):
    rows = data[(data.arm == arm) & (data.study == "exact") & (data.metric == metric)].sort_values(
        SCALE
    )
    require(tuple(rows[SCALE]) == INTERNAL_SCALES, f"Incomplete bonus grid for {label}")
    x = rows[SCALE].to_numpy()
    color, marker, linestyle = style
    (line,) = ax.plot(
        x, factor * rows["mean"], ls=linestyle, marker=marker, color=color, label=label, ms=4.4
    )
    plot_interval(ax, x, factor * rows.ci95_low, factor * rows.ci95_high)
    return line


def bonus_sensitivity(study):
    """Figure S.2. Late pseudo-regret for the four common exploration scales."""
    fig, ax = single_panel()
    handles = [
        sensitivity_line(ax, study.groups, arm, LATE, METHODS[arm], style)
        for arm, style in ARM_STYLES.items()
    ]
    scale_axis(ax)
    ax.set(ylim=(-0.04, 1.34), yticks=[0, 0.3, 0.6, 0.9, 1.2])
    ax.set_ylabel("Late regret per episode", labelpad=2)
    legend(fig, handles)
    return fig


def clipping_diagnostics(study):
    """Figure S.3. Convert the stored mean fractions and their endpoints to percent."""
    fig, ax = single_panel(top=27)
    series = [
        ("late_clipping_fraction", "All actions at ceiling", (BLUE, "o", "-")),
        ("clipping_changed_argmax_fraction", "Action changed", (ORANGE, "s", "--")),
        ("chosen_span_fraction_of_horizon_mean", "Relative span", (GREEN, "^", "-.")),
    ]
    ceiling, changed, span = [
        sensitivity_line(ax, study.diagnostics, CONTEXT, metric, label, style, factor=100)
        for metric, label, style in series
    ]
    scale_axis(ax)
    ax.set(ylim=(-1.1, 32), yticks=range(0, 31, 5))
    ax.set_ylabel("Mean across seeds (%)", labelpad=2)
    legend(fig, [ceiling, span, changed])
    return fig


def tolerance_comparison(study):
    """Figure S.4. Positive values favor approximate context pooling."""
    fig, ax = single_panel(left=38, top=19)
    handles = []
    positions = np.arange(len(APPROX_RESOLUTIONS))
    for mode, offset, color, label in [
        ("original", -0.18, ORANGE, "Diameter allowance"),
        ("cell_center", 0.18, BLUE, "Center allowance"),
    ]:
        x = positions + offset
        contrasts = [study.contrast(PHYSICAL, CUMULATIVE, m, mode) for m in APPROX_RESOLUTIONS]
        gain, low, high = np.array(contrasts).T / 1000
        bars = ax.bar(
            x,
            gain,
            width=0.335,
            color=color,
            edgecolor=color,
            lw=0.4,
            label=label,
            hatch="///" if mode == "original" else None,
        )
        if mode == "original":
            for bar in bars:
                bar.set_facecolor("#FBEADF")
        plot_interval(ax, x, low, high)
        handles.append(bars)
    ax.axhline(0, c=INK, lw=0.8)
    ticks = [f"{m} ({study.grids[m]['contexts_per_stage']})" for m in APPROX_RESOLUTIONS]
    ax.set_xticks(positions, ticks)
    ax.set(ylim=(-3.1, 2.3), yticks=[-3, -2, -1, 0, 1, 2])
    ax.set_ylabel("Regret saved (thousands)", labelpad=2)
    ax.set_xlabel("Resolution (pools per stage)", labelpad=2)
    legend(fig, handles)
    return fig


def planning_times(study):
    """Figure S.5. Display the means of the five within-seed medians."""
    fig = Figure(figsize=(490 / 72, 135 / 72))
    handles = []
    positions = np.arange(len(CHECKPOINTS))
    for panel, scale in enumerate(TIMING_SCALES):
        ax = fig.add_axes([(38 + 244 * panel) / 490, 26 / 135, 196 / 490, 81 / 135])
        style_axes(ax)
        for planner, (color, marker, style) in PLANNER_STYLES.items():
            rows = study.timing(planner, scale)
            (line,) = ax.plot(
                positions,
                rows["mean"].to_numpy() * 1000,
                ls=style,
                marker=marker,
                color=color,
                label=PLANNERS[planner],
                ms=4,
            )
            plot_interval(ax, positions, 1000 * rows.ci95_low, 1000 * rows.ci95_high)
            if panel == 0:
                handles.append(line)
        ax.set_yscale("log")
        ax.set_ylim(0.62, 34)
        ticks = [1, 2, 5, 10, 20]
        ax.set_yticks(ticks, [str(t) for t in ticks])
        ax.yaxis.set_minor_locator(NullLocator())
        ax.set_xticks(positions, [f"{k:,}" for k in CHECKPOINTS])
        ax.set_xlim(-0.09, 2.09)
        ax.set_ylabel("Time (ms, log scale)", labelpad=2)
        ax.set_xlabel("Training episodes", labelpad=2)
        ax.set_title(f"$c={scale:g}$", fontsize=9, pad=3)
    legend(fig, handles, columns=3, size=8.5)
    return fig


def build(study_root: Path, output: Path):
    """Read the compact experiment archive and write a separate set of exhibits."""
    tables, figures = output / "tables", output / "figures"
    for target in (tables, figures):
        if target.resolve().is_relative_to(study_root.resolve()):
            raise ValueError("Choose an output directory outside the original experiment tree.")
    study = Study(study_root)
    tables.mkdir(exist_ok=True, parents=True)
    figures.mkdir(exist_ok=True, parents=True)
    calibration_table(study, tables)
    exact_tables(study, tables)
    approximate_table(study, tables)
    outcomes_table(study, tables)
    timing_table(study, tables)

    plots = [
        learning_curves,
        bonus_sensitivity,
        clipping_diagnostics,
        tolerance_comparison,
        planning_times,
    ]
    with mpl.rc_context(PLOT_STYLE):
        for number, plot in enumerate(plots, start=1):
            figure = plot(study)
            # Remove timestamps so reruns in the same environment can be compared byte for byte.
            figure.savefig(
                figures / f"s{number}.pdf", metadata={"CreationDate": None, "ModDate": None}
            )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("study", type=Path, help="Directory containing the study's results folder")
    parser.add_argument("output", type=Path, help="Write tables/ and figures/ under this directory")
    args = parser.parse_args()
    try:
        build(args.study, args.output)
    except (OSError, ValueError, KeyError, AssertionError) as exc:
        parser.error(str(exc))
    print("Built Table 1 rows, Tables S.1–S.5 and Figures S.1–S.5.")


if __name__ == "__main__":
    main()
