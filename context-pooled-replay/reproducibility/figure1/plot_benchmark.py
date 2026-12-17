"""Regenerate Figure 1 from the verified evaluation summaries.

By default the script reads the supplied CSV and writes benchmark_results.pdf
beside this script. Use --input and --output to choose paths. Each row
contains one mean and the endpoint values of its pointwise 95% percentile
bootstrap interval (5,000 resamples of 20 evaluation seeds). At each m the
physical and statewise reference series reuse the same 20 seeds.
"""

import argparse
import csv
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle
from matplotlib.ticker import NullLocator, StrMethodFormatter

ROOT = Path(__file__).resolve().parent


def draw(rows, output):
    """Use the supplied percentile endpoints directly, including zero-width intervals."""
    # Dimensions in PDF points at the final two-column size.
    W, H = 504, 209
    ink, axis, rule = "#15191D", "#33393D", "#D6DDE1"
    blue, orange, green, grey = "#00568C", "#B1450B", "#006945", "#50535C"
    mpl.rcParams.update(
        {
            "pdf.fonttype": 42,
            "font.family": "sans-serif",
            "font.sans-serif": ["Liberation Sans", "Arial", "DejaVu Sans"],
            "font.size": 9.5,
            "axes.labelsize": 10,
            "text.color": ink,
            "axes.labelcolor": ink,
            "axes.edgecolor": axis,
            "axes.linewidth": 0.75,
            "xtick.color": axis,
            "ytick.color": axis,
            "xtick.labelsize": 9.5,
            "ytick.labelsize": 9.5,
            "mathtext.fontset": "custom",
            "mathtext.rm": "sans",
            "mathtext.it": "sans:italic",
            "mathtext.bf": "sans:bold",
            "mathtext.cal": "sans",
            "mathtext.sf": "sans",
            "mathtext.tt": "monospace",
            "mathtext.bfit": "sans:italic:bold",
        }
    )
    fig = plt.figure(figsize=(W / 72, H / 72), facecolor="white")

    def panel(left, right):
        ax = fig.add_axes([left / W, 31 / H, (right - left) / W, (H - 85) / H])
        ax.spines[["right", "top"]].set_visible(False)
        ax.set_axisbelow(True)
        ax.grid(axis="y", color=rule, linewidth=0.6)
        ax.tick_params(which="major", width=0.7, length=2.8, pad=3)
        return ax

    a, b = panel(51, 243), panel(298, 495)

    def heading(x, label):
        fig.text(
            x / W,
            (H - 8.5) / H,
            label,
            fontsize=11.1,
            ha="center",
            va="center",
            weight="bold",
        )

    heading(126, "(a)  Bonus sensitivity in Tier E")
    heading(383, "(b)  Context refinement in Tier L")
    a.set_xscale("log")
    a.set_xlim(0.025, 1.23)
    a.set_xticks([0.03, 0.1, 0.25, 1.0], ["0.03", "0.1", "0.25", "1"])
    a.xaxis.set_minor_locator(NullLocator())
    a.set_ylim(0, 13400)
    a.set_yticks([0, 3000, 6000, 9000, 12000])
    a.yaxis.set_major_formatter(StrMethodFormatter("{x:,.0f}"))
    a.set_xlabel(r"Statistical multiplier $c$", labelpad=3.5)
    a.set_ylabel("Cumulative pseudo-regret", labelpad=4)
    b.set_xlim(1.25, 14.9)
    b.set_ylim(0.25, 1.0)
    b.set_yticks([0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0])
    b.yaxis.set_major_formatter(StrMethodFormatter("{x:.1f}"))
    counts = {
        int(r["m"]): int(r["contexts"])
        for r in rows
        if r["tier"] == "L" and r["series"] == "original"
    }
    b.set_xticks(sorted(counts), [f"{m} ({counts[m]})" for m in sorted(counts)])
    b.set_xlabel(r"Resolution $m$ (occupied contexts per stage)", labelpad=3.5)
    b.set_ylabel("Late pseudo-regret per episode", labelpad=4)

    def trace(ax, tier, series, label, color, marker, style, size, filled, level):
        key = "c" if tier == "E" else "m"
        points = sorted(
            [r for r in rows if r["tier"] == tier and r["series"] == series],
            key=lambda r: float(r[key]),
        )
        if len(points) != (4 if tier == "E" else 3):
            raise ValueError(f"Incomplete Figure 1 series {tier}, {series}")
        x, y, low, high = np.array(
            [[float(r[k]) for k in (key, "mean", "ci95_low", "ci95_high")] for r in points]
        ).T
        kwargs = dict(
            color=color,
            lw=1.55,
            linestyle=style,
            marker=marker,
            markersize=size,
            markerfacecolor=color if filled else "white",
            markeredgecolor=color,
            markeredgewidth=1.1,
            solid_capstyle="round",
        )
        ax.plot(x, y, zorder=level, **kwargs)
        # Use the archived endpoints directly, including zero-width intervals.
        ax.vlines(x, low, high, color=color, linewidth=0.85, zorder=level + 0.1)
        for endpoint in (low, high):
            ax.plot(
                x,
                endpoint,
                ls="none",
                marker="_",
                markersize=2.9,
                markeredgewidth=0.65,
                color=color,
                zorder=level + 0.1,
            )
        return Line2D([], [], label=label, **kwargs)

    dash = (0, (4, 2.3))
    dot = (0, (1.15, 1.85))
    long = (0, (6, 1.7, 1.5, 1.7))

    def references(ax, tier):
        physical = trace(
            ax,
            tier,
            "physical_table_replay",
            "Physical + replay",
            green,
            "s",
            long,
            5.5,
            False,
            3,
        )
        state = trace(
            ax,
            tier,
            "statewise_replay",
            "Statewise + replay",
            grey,
            "D",
            dot,
            4.6,
            True,
            2,
        )
        return physical, state

    pa, sa = references(a, "E")
    ca = trace(
        a,
        "E",
        "nonlinear_context_replay",
        "Context + replay",
        blue,
        "o",
        "-",
        4.9,
        True,
        5,
    )
    na = trace(
        a,
        "E",
        "context_no_replay",
        "Context, no replay",
        orange,
        "^",
        dash,
        5.4,
        False,
        4,
    )
    pb, sb = references(b, "L")
    ob = trace(
        b,
        "L",
        "original",
        r"Context, $\varepsilon=1.15/m$",
        blue,
        "o",
        dash,
        6.9,
        False,
        4,
    )
    tb = trace(
        b,
        "L",
        "cell_center",
        r"Context, $\varepsilon=0.575/m$",
        blue,
        "o",
        "-",
        4.0,
        True,
        5,
    )

    def legend(x, handles):
        fig.legend(
            handles=handles,
            loc="center",
            bbox_to_anchor=(x / W, (H - 31) / H),
            bbox_transform=fig.transFigure,
            ncol=2,
            fontsize=9.3,
            frameon=False,
            borderaxespad=0,
            borderpad=0,
            labelspacing=0.36,
            handlelength=2.1,
            handletextpad=0.57,
            columnspacing=1.25,
        )

    legend(126, [ca, na, pa, sa])
    legend(383, [ob, tb, pb, sb])
    # Label all four estimates directly since they nearly coincide at c = 1.
    x0 = 223
    fig.add_artist(
        Rectangle(
            ((x0 - 21) / W, 35 / H),
            43 / W,
            55 / H,
            transform=fig.transFigure,
            facecolor="white",
            edgecolor="none",
            zorder=1.5,
        )
    )
    fig.text(x0 / W, (84) / H, r"$c = 1$", ha="center", va="center", fontsize=9.5)
    for j, (handle, series) in enumerate(
        [
            (ca, "nonlinear_context_replay"),
            (na, "context_no_replay"),
            (pa, "physical_table_replay"),
            (sa, "statewise_replay"),
        ]
    ):
        y0 = 72 - 10.3 * j
        value = next(
            float(r["mean"])
            for r in rows
            if r["tier"] == "E" and r["series"] == series and float(r["c"]) == 1
        )
        fig.add_artist(
            Line2D(
                [(x0 - 16) / W],
                [y0 / H],
                transform=fig.transFigure,
                color=handle.get_color(),
                marker=handle.get_marker(),
                markersize=4.5,
                markerfacecolor=handle.get_markerfacecolor(),
                markeredgewidth=1,
            )
        )
        fig.text(
            (x0 + 17) / W,
            y0 / H,
            f"{value:,.0f}",
            ha="right",
            va="center",
            fontsize=9.3,
        )
    fig.savefig(
        output,
        metadata={
            "CreationDate": None,
            "Title": "Exploration bonus and approximate-context refinement in context-pooled replay",
        },
    )
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--input",
        type=Path,
        default=ROOT / "benchmark_results.csv",
        help="CSV of 28 estimates and intervals",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=ROOT / "benchmark_results.pdf",
        help="new Figure 1 PDF",
    )
    args = parser.parse_args()
    if args.output.exists() or args.output.is_symlink() or args.output.suffix.lower() != ".pdf":
        parser.error("choose a new .pdf filename")
    with args.input.open(encoding="utf-8", newline="") as source:
        rows = list(csv.DictReader(source))
    if len(rows) != 28:
        parser.error("expected 28 estimates")
    args.output.parent.mkdir(exist_ok=True, parents=True)
    mpl.use("Agg")
    with mpl.rc_context():
        draw(rows, args.output)


if __name__ == "__main__":
    main()
