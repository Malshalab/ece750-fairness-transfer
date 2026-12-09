"""Phase 5: figures, sized for one column of a 4-page paper (3.4 in wide).

  heatmap_delta_eo_baseline.png  source x target matrix of delta_eo, baseline
  scatter_shifts.png             delta_dp / delta_eo vs each shift measure, baseline
  correlations.png               rho with 95% state-bootstrap CI, grouped by fix

Each figure is also saved as a .pdf (vector) for LaTeX.
Usage:  python -m src.figures     (after src.run_transfer, src.shift, src.analyze)
"""

import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.lines import Line2D
from matplotlib.ticker import FormatStrFormatter, MaxNLocator

import config
from src.models import MODEL_NAMES

COL_WIDTH = 3.4  # inches, one column of a two-column paper

plt.rcParams.update({
    "font.size": 7, "axes.titlesize": 7, "axes.labelsize": 7,
    "xtick.labelsize": 6, "ytick.labelsize": 6, "legend.fontsize": 6,
    "axes.edgecolor": "#52514e", "axes.linewidth": 0.6,
    "xtick.color": "#52514e", "ytick.color": "#52514e",
    "xtick.major.width": 0.6, "ytick.major.width": 0.6,
    "axes.spines.top": False, "axes.spines.right": False,
    "savefig.dpi": 300, "savefig.bbox": "tight", "savefig.pad_inches": 0.02,
})

INK = "#0b0b0b"
MUTED = "#52514e"
GRID = "#d9d8d4"

# Measures shown in the figures: the spec's three, plus the post-hoc one.
# Colours were checked with a colour-blindness validator (all pairs pass).
# The post-hoc measure is neutral grey with an open marker so it is visibly
# not part of the original design; every measure also has its own marker shape
# so the figures still work in greyscale.
MEASURES = {
    "cov_shift":              dict(label="Covariate (AUC)",          color="#2a78d6", marker="o", filled=True),
    "base_rate_shift":        dict(label="Base rate |Δ|",            color="#eb6834", marker="s", filled=True),
    "yx_shift":               dict(label="Y|X",                      color="#1baf7a", marker="^", filled=True),
    "signed_base_rate_shift": dict(label="Base rate, signed (post-hoc)", color=MUTED, marker="D", filled=False),
}
GAP_LABEL = {"delta_dp": "Δ DP gap", "delta_eo": "Δ EO gap"}
MODEL_LABEL = {"baseline": "Baseline", "reweigh": "Reweigh",
               "expgrad": "ExpGrad", "threshold": "Threshold"}

# Diverging map: blue (gap shrank) - grey midpoint - red (gap grew).
DIVERGING = LinearSegmentedColormap.from_list(
    "blue_grey_red", ["#1c5cab", "#86b6ef", "#f0efec", "#ec8a7f", "#b83232"])


def signed(x):
    """+0.36 / −0.01 with a true minus sign."""
    return f"{x:+.2f}".replace("-", "−")


def load(name):
    return pd.read_csv(os.path.join(config.results_dir(), name))


def save(fig, name):
    os.makedirs(config.figures_dir(), exist_ok=True)
    base = os.path.join(config.figures_dir(), name)
    fig.savefig(base + ".png")
    fig.savefig(base + ".pdf")
    plt.close(fig)
    print("Wrote", base + ".png")


def heatmap_delta_eo_baseline():
    d = load("deltas.csv")
    d = d[d.model == "baseline"]
    states = config.STATES
    m = d.pivot(index="source", columns="target", values="delta_eo").reindex(index=states, columns=states)
    lim = np.nanmax(np.abs(m.to_numpy()))

    fig, ax = plt.subplots(figsize=(COL_WIDTH, COL_WIDTH * 0.86))
    ax.set_facecolor("white")
    im = ax.imshow(m.to_numpy(), cmap=DIVERGING, vmin=-lim, vmax=lim)
    # Diagonal (source == target) has no delta: draw a light hatch there.
    for i in range(len(states)):
        ax.add_patch(plt.Rectangle((i - 0.5, i - 0.5), 1, 1, facecolor="white",
                                   edgecolor=GRID, hatch="////", linewidth=0))
    ax.set_xticks(range(len(states)), states, rotation=90)
    ax.set_yticks(range(len(states)), states)
    ax.set_xlabel("Target state (deployed)")
    ax.set_ylabel("Source state (trained)")
    ax.tick_params(length=0)
    for spine in ax.spines.values():
        spine.set_visible(False)
    cb = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.03)
    cb.set_label("Δ EO gap (target − source)")
    cb.outline.set_visible(False)
    cb.ax.tick_params(length=2)
    save(fig, "heatmap_delta_eo_baseline")


def scatter_shifts():
    d = load("deltas.csv").merge(load("shift.csv"), on=["source", "target"])
    d = d[d.model == "baseline"]
    corr = load("correlations.csv")
    corr = corr[corr.model == "baseline"].set_index(["gap", "shift"])

    shifts = list(MEASURES)
    gaps = ["delta_dp", "delta_eo"]
    fig, axes = plt.subplots(len(gaps), len(shifts), figsize=(COL_WIDTH, 2.35),
                             sharey="row", sharex="col")
    for r, gap in enumerate(gaps):
        for c, shift in enumerate(shifts):
            ax = axes[r, c]
            spec = MEASURES[shift]
            ax.axhline(0, color=GRID, linewidth=0.6, zorder=0)
            ax.scatter(d[shift], d[gap], s=4, marker=spec["marker"], linewidths=0.4,
                       facecolors=spec["color"] if spec["filled"] else "none",
                       edgecolors=spec["color"], alpha=0.7)
            row = corr.loc[(gap, shift)]
            star = "*" if row.ci_excludes_0 else ""
            ax.text(0.04, 0.96, f"ρ = {signed(row.rho)}{star}", transform=ax.transAxes,
                    ha="left", va="top", fontsize=6, color=INK, zorder=5,
                    bbox=dict(facecolor="white", edgecolor="none", alpha=0.85, pad=0.6))
            ax.tick_params(length=2, pad=1)
            ax.xaxis.set_major_locator(MaxNLocator(nbins=3))
            ax.xaxis.set_major_formatter(FormatStrFormatter("%.2f"))
            if r == 0:
                ax.set_title(spec["label"].replace(" (post-hoc)", "\n(post-hoc)"), fontsize=6, pad=3)
            if c == 0:
                ax.set_ylabel(GAP_LABEL[gap])
    fig.supxlabel("Shift between source and target (baseline model)", fontsize=7, y=0.0)
    fig.text(0.99, -0.04, "* 95% state-bootstrap CI excludes 0", ha="right", fontsize=5.5, color=MUTED)
    fig.tight_layout(pad=0.3, w_pad=0.4, h_pad=0.6)
    save(fig, "scatter_shifts")


def correlations_plot():
    corr = load("correlations.csv")
    corr = corr[corr["shift"].isin(MEASURES)]
    shifts = list(MEASURES)
    gaps = ["delta_dp", "delta_eo"]
    offsets = np.linspace(-0.27, 0.27, len(shifts))

    fig, axes = plt.subplots(len(gaps), 1, figsize=(COL_WIDTH, 3.6), sharex=True)
    for ax, gap in zip(axes, gaps):
        ax.axhline(0, color=MUTED, linewidth=0.6, zorder=0)
        ax.axhline(0.5, color=MUTED, linewidth=0.8, linestyle="--", zorder=0)
        ax.grid(axis="y", color=GRID, linewidth=0.4)
        ax.set_axisbelow(True)
        for k, shift in enumerate(shifts):
            spec = MEASURES[shift]
            sub = corr[(corr.gap == gap) & (corr["shift"] == shift)].set_index("model").loc[MODEL_NAMES]
            x = np.arange(len(MODEL_NAMES)) + offsets[k]
            err = [sub.rho - sub.ci_low, sub.ci_high - sub.rho]
            ax.errorbar(x, sub.rho, yerr=err, fmt="none", ecolor=spec["color"],
                        elinewidth=0.9, capsize=1.5, capthick=0.7)
            ax.scatter(x, sub.rho, s=14, marker=spec["marker"], zorder=3, linewidths=0.8,
                       facecolors=spec["color"] if spec["filled"] else "white",
                       edgecolors=spec["color"],
                       label=spec["label"])
        ax.set_ylabel(f"Spearman ρ with {GAP_LABEL[gap]}")
        ax.set_ylim(-0.6, 1.0)
        ax.set_yticks([-0.5, 0, 0.5, 1.0])
        ax.tick_params(length=2)
    axes[-1].set_xticks(range(len(MODEL_NAMES)), [MODEL_LABEL[m] for m in MODEL_NAMES])
    axes[-1].set_xlim(-0.5, len(MODEL_NAMES) - 0.5)
    handles, labels = axes[0].get_legend_handles_labels()
    handles.append(Line2D([], [], color=MUTED, linewidth=0.8, linestyle="--"))
    labels.append("ρ = 0.5 (predictive threshold)")
    fig.legend(handles, labels, loc="upper center", ncol=2, frameon=False,
               bbox_to_anchor=(0.5, 1.0), handletextpad=0.3, columnspacing=1.0)
    fig.tight_layout(pad=0.3, h_pad=0.8, rect=(0, 0, 1, 0.88))  # top 12% for the legend
    save(fig, "correlations")


if __name__ == "__main__":
    heatmap_delta_eo_baseline()
    scatter_shifts()
    correlations_plot()
