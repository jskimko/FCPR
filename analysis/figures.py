#!/usr/bin/env python3
"""Plot the figures. Labels are typeset with LaTeX (libertine, newtxmath).

  figures.py <data> <derived>   writes <derived>/figures/*.pdf

Micro and MatMul times are in tau, Llama times in CTE's dispatch per token.
"""

import csv
import os
import sys

import accuracy
import inputs
import matplotlib
import matplotlib.pyplot as plt
import matplotlib.ticker
import numpy as np
import results
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

COL_W = 3.33  # inches

INK = "#1a1a1a"
LABEL_GRAY = "#555555"  # secondary text and lines
DARK = "#262626"
TERRACOTTA, ROSE, VIOLET, AMBER = "#E48452", "#CA5A78", "#8D6EC8", "#E0A548"  # lines
TERRACOTTA_FILL, ROSE_FILL, BLUE_FILL, VIOLET_FILL, AMBER_FILL = (
    "#E49872",
    "#CA7384",
    "#7DAEDD",
    "#987FC5",
    "#E3B572",
)  # areas
STONE, MIST = "#707070", "#E4E4E4"
FILL = {TERRACOTTA: TERRACOTTA_FILL, ROSE: ROSE_FILL, VIOLET: VIOLET_FILL, AMBER: AMBER_FILL}

# (line style, marker, filled, color) per path
PATH = {
    "RTE": ("-", "s", True, DARK),
    "CTE": ("-", "o", False, DARK),
    "CTE-T": ("--", "o", True, DARK),
    "CPR": ("-.", "^", False, TERRACOTTA),
    "CPR-G": ("-", "^", True, AMBER),
    "CPR-M1": ("-", "o", True, VIOLET),
    # span multicast: CPR-M8 at a fixed width, CPR-Mw at the design's width
    "CPR-M8": ("--", "s", False, ROSE),
    "CPR-Mw": ("-.", "D", False, ROSE),
}

PM_KB, DM_KB = 16, 64


def mem_marks(ax):
    """Subtle vertical marks at one program memory and one data memory per core, with legend handles."""
    handles = []
    for label, x, ls in (("Program memory", PM_KB, (0, (1, 1.5))), ("Data memory", DM_KB, (0, (4, 1.5)))):
        ax.axvline(x, color=STONE, linewidth=0.5, linestyle=ls, zorder=0)
        handles.append(Line2D([0], [0], color=STONE, linewidth=0.5, linestyle=ls, label=label))
    return handles


plt.rcParams.update(
    {
        "text.usetex": True,
        "font.family": "serif",
        "text.latex.preamble": r"\usepackage[tt=false]{libertine}\usepackage[libertine]{newtxmath}",
        "font.size": 7,
        "axes.labelsize": 7,
        "axes.titlesize": 7,
        "xtick.labelsize": 6.5,
        "ytick.labelsize": 6.5,
        "legend.fontsize": 6.5,
        "axes.linewidth": 0.5,
        "axes.edgecolor": INK,
        "axes.labelcolor": INK,
        "text.color": INK,
        "axes.grid": False,
        "xtick.direction": "in",
        "ytick.direction": "in",
        "xtick.top": True,
        "ytick.right": True,
        "xtick.major.size": 2.5,
        "ytick.major.size": 2.5,
        "xtick.major.width": 0.5,
        "ytick.major.width": 0.5,
        "xtick.minor.size": 1.3,
        "ytick.minor.size": 1.3,
        "xtick.minor.width": 0.4,
        "ytick.minor.width": 0.4,
        "xtick.color": INK,
        "ytick.color": INK,
        "lines.linewidth": 0.8,
        "lines.markersize": 3,
        "lines.markeredgewidth": 0.6,
        "legend.frameon": False,
        "legend.handlelength": 2.6,
        "hatch.linewidth": 0.4,
        "pdf.fonttype": 42,
        "savefig.bbox": "tight",
        "savefig.pad_inches": 0.02,
    }
)


def save(fig, name):
    fig.savefig(f"{inputs.DERIVED}/figures/{name}", metadata={"CreationDate": None})


def errbar(ax, x, r, **kw):
    ax.errorbar(
        x,
        r["median"],
        yerr=[[r["median"] - r["ci_lo"]], [r["ci_hi"] - r["median"]]],
        capsize=1.2,
        elinewidth=0.45,
        capthick=0.45,
        ecolor=INK,
        **kw,
    )


def series(ax, xs, rs, label, style, ci=True):
    """One line with its medians' 95% CIs; label None leaves it out of the legend."""
    ls, marker, filled, color = style
    ax.plot(
        xs,
        [r["median"] for r in rs],
        color=color,
        linestyle=ls,
        marker=marker,
        markerfacecolor=color if filled else "white",
        label=label,
        zorder=3,
    )
    if ci:
        for x, r in zip(xs, rs, strict=True):
            errbar(ax, x, r, fmt="none", zorder=2)


def ci_key(ax, x, y, **errorbar):
    """A key for the error bars at axes coordinates (x, y)."""
    ax.errorbar([x], [y], ecolor=INK, transform=ax.transAxes, clip_on=False, **errorbar)
    ax.text(x + 0.035, y, "95\\% CI", transform=ax.transAxes, va="center", ha="left", fontsize=6.5)


def panel(ax, letter):
    """The panel letter, above the top left corner."""
    ax.text(0.0, 1.02, f"({letter})", transform=ax.transAxes, ha="left", va="bottom")


def scaled(row, unit):
    """{median, ci_lo, ci_hi} of a summary row, divided by unit (us)."""
    return {k: x / unit for k, x in zip(("median", "ci_lo", "ci_hi"), row, strict=True)}


def measured(exp, unit):
    """{name: {median, ci_lo, ci_hi}} of an experiment, divided by unit (us)."""
    return {n: scaled(row, unit) for n, row in inputs.summary(exp).items()}


def fig_ladder():
    """Basic CPR to CPR-M1 one step at a time, and the out-of-band paths: measured dispatch time (run-only part in
    white), and below it the model's reconfiguration time by term."""
    tau = results.tau()
    levels = {exp: measured(exp, tau) for exp in ("micro/ladder", "micro/full-array")}
    steps = sum(exp == "micro/ladder" for _, exp, _, _ in results.MODEL_ARMS)
    segments = [
        ("load", "Reset and loads", DARK),
        ("cmd", "CP commands", STONE),
        ("round_trip", "Round trips", AMBER_FILL),
        ("stream", "Streams", BLUE_FILL),
        ("delta", "In-band cost", ROSE_FILL),
        ("phi", "Whole-array cost", VIOLET_FILL),
    ]
    fig, (ax, share_ax) = plt.subplots(
        2, 1, figsize=(COL_W, 2.45), sharex=True, gridspec_kw={"height_ratios": [1.7, 0.85], "hspace": 0.14}
    )
    ymax = 3.1
    xs, labels = [], []
    for i, (label, exp, arm, run) in enumerate(results.MODEL_ARMS):
        x = i if i < steps else steps + 0.5 + 1.35 * (i - steps)
        row = levels[exp][arm]
        bar_height = min(row["median"], ymax * 0.97)
        ax.bar(x, bar_height, width=0.72, color=MIST, edgecolor=INK, linewidth=0.4, zorder=2)
        ax.bar(x, levels[exp][run]["median"], width=0.72, color="white", edgecolor=INK, linewidth=0.4, zorder=2.2)
        if row["median"] >= ymax:
            # axis break for an off-scale bar
            break_y, break_gap = bar_height * 0.82, 0.081
            ax.bar(x, break_gap, bottom=break_y, width=0.9, color="white", edgecolor="none", zorder=2.5)
            for stroke_y in (break_y, break_y + break_gap):
                ax.plot(
                    [x - 0.45, x + 0.45], [stroke_y - 0.037, stroke_y + 0.037], color=INK, linewidth=0.5, zorder=2.6
                )
        ax.annotate(
            f"{row['median']:.2f}",
            (x, bar_height),
            textcoords="offset points",
            xytext=(0, 2),
            ha="center",
            va="bottom",
            fontsize=6,
        )
        terms = results.model_terms()[label]
        total, bottom = sum(max(v, 0) for v in terms.values()), 0
        for term, _, color in segments:
            segment = 100 * max(terms[term], 0) / total
            share_ax.bar(
                x, segment, bottom=bottom, width=0.72, color=color, edgecolor="white", linewidth=0.35, zorder=2
            )
            bottom += segment
        xs.append(x)
        labels.append(label.removeprefix("CPR-"))
    ax.set_ylim(0, ymax * 1.1)
    ax.set_yticks([0.5, 1, 1.5, 2, 2.5, 3])
    ax.set_ylabel("Dispatch time ($\\tau$)")
    ax.tick_params(axis="x", which="both", top=False, bottom=False)
    share_ax.set_ylim(0, 100)
    share_ax.set_yticks([0, 50, 100], ["0", "50", "100"])
    share_ax.set_ylabel("Model share (\\%)")
    share_ax.set_xticks(xs, labels, fontsize=6.5)
    share_ax.tick_params(axis="x", which="both", top=False, bottom=False)
    # matplotlib fills legend columns first; reorder so it reads by rows
    legend_items = [Patch(facecolor="white", edgecolor=INK, linewidth=0.4, label="Run-only dispatch")] + [
        Patch(facecolor=color, edgecolor="none", label=name) for _, name, color in segments
    ]
    handles = [legend_items[i] for i in (0, 4, 1, 5, 2, 6, 3)]
    share_ax.legend(
        handles=handles,
        loc="upper center",
        bbox_to_anchor=(0.5, -0.3),
        ncol=4,
        fontsize=6,
        handlelength=1.2,
        columnspacing=0.7,
        handletextpad=0.35,
    )
    save(fig, "fig-5.pdf")
    plt.close(fig)


def pad_series(name):
    """A row's levels over every padding of micro/payload and micro/payload-fine."""
    rows = results.payload_rows(name)
    return [kb for kb, _ in rows], [scaled(row, results.tau()) for _, row in rows]


def pad_axes(ax):
    ax.set_xlim(-1, 66)
    ax.set_xticks([0, 16, 32, 48, 64], ["0", "16", "32", "48", "64"])
    ax.set_xlabel("PAD (KB per core)")


def fig_payload():
    """(a) Dispatch time against padding: RTE, basic CPR, CTE, CPR-M1."""
    paths = [("RTE", "rte"), ("CPR", "cpr"), ("CTE", "cte"), ("CPR-M1", "cpr-m1")]
    fig, ax = plt.subplots(figsize=(COL_W, 1.45))
    for label, arm in paths:
        series(ax, *pad_series(arm), label, PATH[label], ci=False)
    handles, _ = ax.get_legend_handles_labels()
    pad_axes(ax)
    panel(ax, "a")
    ax.legend(handles=handles + mem_marks(ax), loc="upper left", ncol=3, columnspacing=1.0, fontsize=6)
    ax.set_ylim(-0.1, 12)
    ax.set_yticks(range(0, 13, 2))
    ax.set_ylabel("Dispatch time ($\\tau$)")
    save(fig, "fig-6a.pdf")
    plt.close(fig)


def fig_multicast():
    """(b) Reconfiguration time of CPR-G, CPR-M1 and CPR-M8, on Micro against padding and on MatMul against
    columns."""
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(COL_W, 1.4), gridspec_kw={"width_ratios": [1.5, 1], "wspace": 0.32})
    for label, arm in (("CPR-G", "cpr-g"), ("CPR-M1", "cpr-m1"), ("CPR-M8", "cpr-m8")):
        series(ax, *pad_series(f"R_{arm}"), label, PATH[label], ci=False)
    pad_axes(ax)
    mem_marks(ax)
    ax.set_ylim(0.09, 0.42)
    ax.set_yticks([0.10, 0.15, 0.20, 0.25, 0.30, 0.35, 0.40])
    ax.set_ylabel("Reconfiguration time ($\\tau$)")
    ax.legend(loc="upper left")
    panel(ax, "b")
    ax.set_title("Micro", fontsize=7, pad=3)
    matmul = measured("matmul/columns", results.tau())
    columns = [1, 2, 4, 6, 8]
    series(bx, columns, [matmul[f"R_cpr-g_C{c}"] for c in columns], None, PATH["CPR-G"], ci=False)
    series(bx, columns, [matmul[f"R_cpr-m1_C{c}"] for c in columns], None, PATH["CPR-M1"], ci=False)
    spans = columns[1:]
    series(bx, spans, [matmul[f"R_cpr-m{c}_C{c}"] for c in spans], "CPR-M$w$", PATH["CPR-Mw"], ci=False)
    bx.legend(loc="upper left")
    bx.set_xticks(columns, [str(c) for c in columns])
    bx.set_xlim(0.5, 8.5)
    bx.set_ylim(0.015, 0.16)
    bx.set_yticks([0.02, 0.04, 0.06, 0.08, 0.10, 0.12, 0.14, 0.16])
    bx.set_xlabel("Columns")
    bx.set_title("MatMul", fontsize=7, pad=3)
    save(fig, "fig-6b.pdf")
    plt.close(fig)


def fig_columns():
    """(a) The existing paths and CPR-M1 against the columns reconfigured (micro/columns)."""
    d = measured("micro/columns", results.tau())
    columns = list(range(1, 9))
    paths = [("RTE", "rte"), ("CPR", "cpr"), ("CTE", "cte"), ("CPR-M1", "cpr-m1")]
    fig, ax = plt.subplots(figsize=(COL_W, 1.4))
    for label, arm in paths:
        shown = label + (" (ours)" if label == "CPR-M1" else "")
        series(ax, columns, [d[f"{arm}_C{c}"] for c in columns], shown, PATH[label])
    ax.legend(loc="upper left", ncol=2, columnspacing=1.0)
    ax.set_xticks(columns, [str(c) for c in columns])
    ax.xaxis.set_minor_locator(matplotlib.ticker.NullLocator())
    ticks = [0.2, 0.5, 1, 2, 5]
    ax.set_yscale("log")
    ax.set_yticks(ticks, [f"{t:g}" for t in ticks])
    ax.yaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    ax.set_ylim(0.14, 25)
    ax.set_xlabel("Columns reconfigured")
    ax.set_ylabel("Dispatch time (normalized)")
    panel(ax, "a")
    save(fig, "fig-1a.pdf")
    plt.close(fig)


def fig_llama():
    """(b) Dispatch time per Llama 3.2 1B decode token: RTE, CTE (IRON's default), basic CPR and CPR-M1."""
    d = measured("llama/paths", results.llama_token())
    paths = [("RTE", "rte"), ("CTE", "cte"), ("CPR", "cpr"), ("CPR-M1", "cpr-m1")]
    fig, ax = plt.subplots(figsize=(COL_W, 1.2))
    for i, (label, arm) in enumerate(paths):
        row = d[arm]
        color = STONE if PATH[label][3] == DARK else FILL[PATH[label][3]]
        ax.barh(i, row["median"], height=0.55, color=color, edgecolor=INK, linewidth=0.4)
        ax.errorbar(
            row["median"],
            i,
            xerr=[[row["median"] - row["ci_lo"]], [row["ci_hi"] - row["median"]]],
            fmt="none",
            ecolor=INK,
            elinewidth=0.6,
            capsize=2.4,
            capthick=0.6,
            zorder=3,
        )
        ax.text(row["ci_hi"] + 0.035, i, f"{row['median']:.2f}", va="center", fontsize=6.5)
    ax.set_yticks(range(len(paths)), [label + (" (ours)" if label == "CPR-M1" else "") for label, _ in paths])
    top, bottom = len(paths) - 1 + 0.6, -0.6
    ax.set_ylim(top, bottom)  # inverted
    ax.tick_params(axis="y", which="both", length=0)
    ax.set_xlim(0, 3.4)
    ax.set_xlabel("Dispatch time (normalized)")
    ci_key(
        ax,
        0.84,
        (top - 0.5) / (top - bottom),
        xerr=[[0.025], [0.025]],
        fmt="none",
        elinewidth=0.6,
        capsize=2.4,
        capthick=0.6,
    )
    panel(ax, "b")
    save(fig, "fig-1b.pdf")
    plt.close(fig)


def fig_model():
    """Prediction error against measured reconfiguration time, with the +-10% band. Error bars span the error over the
    measured interval."""
    tau = results.tau()
    marker_size = 2.1
    with open(f"{inputs.DERIVED}/model/accuracy.csv") as f:
        rows = list(csv.DictReader(f))
    fig, ax = plt.subplots(figsize=(COL_W, 1.9))
    lo, hi = 0.015, 12.4
    ax.axhspan(-10, 10, color="#F2F2F2", zorder=0, linewidth=0)
    ax.axhline(0, color=INK, linewidth=0.5, zorder=1)
    # the resolution (results.resolution) as a relative error
    xs = np.geomspace(lo, hi, 200)
    resolution = results.resolution() / tau
    for sign in (1, -1):
        ax.plot(xs, sign * 100 * resolution / xs, color=LABEL_GRAY, linewidth=0.5, linestyle=(0, (3, 1.5)), zorder=1)
    label_x = 0.0745
    ax.text(
        label_x,
        100 * resolution / label_x + 1,
        f"$\\pm${resolution:.3f}$\\tau$",
        fontsize=6,
        color=LABEL_GRAY,
        ha="left",
        va="bottom",
    )
    results.check_families(accuracy.path_and_config(r["name"])[0] for r in rows)
    for label, paths in results.FAMILIES.items():
        style = PATH.get(label, PATH["CPR-M1"])
        family_rows = [r for r in rows if accuracy.path_and_config(r["name"])[0] in paths]
        _, marker, filled, color = style
        measured_tau = [float(r["measured_us"]) / tau for r in family_rows]
        predicted_tau = [float(r["model_us"]) / tau for r in family_rows]
        error_pct = [100 * (p / m - 1) for p, m in zip(predicted_tau, measured_tau, strict=True)]
        error_lo = [
            e - 100 * (p / (float(r["hi"]) / tau) - 1)
            for e, p, r in zip(error_pct, predicted_tau, family_rows, strict=True)
        ]
        error_hi = [
            100 * (p / (float(r["lo"]) / tau) - 1) - e
            for e, p, r in zip(error_pct, predicted_tau, family_rows, strict=True)
        ]
        ax.errorbar(
            measured_tau,
            error_pct,
            yerr=[error_lo, error_hi],
            fmt=marker,
            markersize=marker_size,
            markerfacecolor=color if filled else "white",
            markeredgecolor=color,
            markeredgewidth=0.45,
            ecolor=color,
            elinewidth=0.4,
            capsize=0,
            label=label,
            zorder=3,
        )
    ax.set_xlim(lo, hi)
    ticks = [0.03, 0.1, 0.3, 1, 3, 10]
    ax.set_xscale("log")
    ax.set_xticks(ticks, [f"{t:g}" for t in ticks])
    ax.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    ax.set_ylim(-40, 40)
    ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:+.0f}" if v else "0"))
    ax.set_xlabel("Reconfiguration time ($\\tau$)")
    ax.set_ylabel("Prediction error (\\%)")
    ax.legend(loc="upper right", ncol=2, columnspacing=1.0)
    # legend key: an x on an uncapped bar
    ci_key(
        ax,
        0.80,
        0.14,
        yerr=[[0.035], [0.035]],
        fmt="x",
        markersize=marker_size,
        markeredgecolor=INK,
        markeredgewidth=0.6,
        elinewidth=0.4,
        capsize=0,
        capthick=0.4,
    )
    save(fig, "fig-7.pdf")
    plt.close(fig)


def main():
    data, derived = sys.argv[1:]
    inputs.set_folders(data, derived)
    matplotlib.use("Agg")
    os.makedirs(f"{derived}/figures", exist_ok=True)
    fig_columns()
    fig_llama()
    fig_ladder()
    fig_payload()
    fig_multicast()
    fig_model()


if __name__ == "__main__":
    main()
