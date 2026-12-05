"""Figures of the notebook, drawn from saved result tables."""
import numpy as np
import pandas as pd

from .evaluation import pr_curve
from .speed import SELECTORS, stage_table

PROPOSED, REFERENCE, INK, MUTED = "#257de0", "#8c8c8c", "#191919", "#666666"


def plot_sampling_gains(gains, precision, names, frames, path=None):
    """Stage 10: recall and precision change from uniform random with 95% bootstrap intervals.

    gains has study.paired_recall_gain rows indexed by method; precision has
    columns change, low, high from study.paired_precision_change.
    """
    import matplotlib.pyplot as plt

    colors = [REFERENCE if m in ("full", "hybrid") else PROPOSED for m in gains.index]
    y = np.arange(len(gains))
    with plt.rc_context({"axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": MUTED,
                         "axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": MUTED, "font.size": 10}):
        fig, (left, right) = plt.subplots(1, 2, figsize=(12, 6), sharey=True)
        for ax, value, low, high, label in (
                (left, gains.recall_gain, gains.ci_low, gains.ci_high, "Recall change"),
                (right, precision.change, precision.low, precision.high, "Precision change")):
            ax.errorbar(value * 100, y, xerr=[(value - low) * 100, (high - value) * 100], fmt="none",
                        ecolor=colors, elinewidth=2, capsize=0)
            ax.scatter(value * 100, y, c=colors, s=40, zorder=3)
            ax.axvline(0, color=MUTED, linewidth=1)
            ax.set_xlabel(f"{label} vs uniform random (percentage points)")
            ax.grid(axis="x", color="#e6e6e6", linewidth=0.8)
            ax.set_axisbelow(True)
        left.set_yticks(y, [names.get(m, m) for m in gains.index])
        fig.suptitle(f"Cars and pedestrians on {frames} expanded mini_val frames, "
                     "95% bootstrap intervals over frames", x=0.02, ha="left", color=INK)
        handles = [plt.Line2D([], [], marker="o", linestyle="", color=color, label=label) for color, label in
                   ((PROPOSED, "Temporal and spatial rules"), (REFERENCE, "Full input and existing hybrid"))]
        fig.legend(handles=handles, loc="lower center", ncol=2, frameon=False)
        fig.tight_layout(rect=(0, 0.05, 1, 0.97))
    if path is not None:
        fig.savefig(path, dpi=150)
    return fig


def plot_pr_curves(pred, truth, configs, labels=("car", "pedestrian"), path=None):
    """Stage 11: precision-recall at 2 m for the seed-42 (or deterministic) input of each configuration."""
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, len(labels), figsize=(11, 4.2), sharey=True)
    for ax, label in zip(np.atleast_1d(axes), labels):
        npos = len(truth[(truth.method == "full") & (truth.label == label)])
        for config in configs:
            sel = pred[(pred.config == config) & (pred.seed.isin([-1, 42])) & (pred.label == label)]
            curve = pr_curve(sel, npos)
            curve = curve[curve.precision > 0]
            ax.plot(curve.recall, curve.precision, label=config,
                    linestyle="--" if config.startswith("oracle") else "-")
        ax.set(title=f"{label.capitalize()}, 2 m matching", xlabel="Recall", xlim=(0, 1), ylim=(0, 1.02))
        ax.grid(alpha=0.3)
    np.atleast_1d(axes)[0].set_ylabel("Precision")
    np.atleast_1d(axes)[-1].legend(loc="lower left", fontsize=8, frameon=False)
    fig.tight_layout()
    if path is not None:
        fig.savefig(path, dpi=150)
    return fig


def plot_latency(frames, path=None):
    """Stage 12: per-stage latency of each pipeline and selector time against cloud size."""
    import matplotlib.pyplot as plt

    table = stage_table(frames)
    colors = {"selector ms": "#257de0", "pack ms": "#9db8d9", "detector ms": "#3a3a3a"}
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(11, 3.6), gridspec_kw=dict(width_ratios=[1.4, 1]))
    left = np.zeros(len(table))
    y = np.arange(len(table))[::-1]
    for column, color in colors.items():
        ax.barh(y, table[column], left=left, color=color, label=column.replace(" ms", ""), height=0.6)
        left += table[column].to_numpy()
    ax.scatter(table["end-to-end median ms"], y, color="#d1495b", zorder=3, s=18, label="measured end to end")
    ax.set_yticks(y, table.index)
    ax.set_xlabel("ms per frame (median over frames)")
    ax.legend(frameon=False, fontsize=8, loc="lower right")
    ax.spines[["top", "right"]].set_visible(False)

    df = pd.DataFrame(frames)
    for name in SELECTORS:
        bx.scatter(df["points"] / 1e3, df[f"{name}_ms"], s=10, label=SELECTORS[name])
    bx.set_yscale("log")
    bx.set_xlabel("points in merged cloud (thousands)")
    bx.set_ylabel("selector ms (log scale)")
    bx.legend(frameon=False, fontsize=8)
    bx.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    if path is not None:
        fig.savefig(path, dpi=150)
    return fig
