"""Notebook-side checks and tables for the faster T+V 0.25 m selector (stage 12).

verify_saved_selections replays the selector on the real mini_val clouds and
compares index checksums with the stage 11 run. summarize and plot_latency
read the files written by latency.py in the detector environment.
"""
import hashlib
from time import perf_counter

import numpy as np
import pandas as pd

from .contracts import read_json, write_json
from .fast_sampling import TorchSelector, select_points_fast
from .latency import CONFIG, SEED, index_digest
from .sampling import select_points

# Display names and the order used in tables and figures.
SELECTORS = {"reference": "NumPy reference", "fast_cpu": "NumPy fast", "cuda": "CUDA (PyTorch)"}
PIPELINES = {"full": "Full LiDAR", **SELECTORS}


def verify_saved_selections(data, reference, clouds, repeats=3):
    """Every selector must reproduce the saved T+V 0.25 m indices on the 81 official mini_val frames.

    The clouds and their timestamps are written to clouds for the latency benchmark.
    """
    saved = read_json(reference)["frames"]
    device = TorchSelector("cpu")
    rows, frames = [], {}
    for token, expected in saved.items():
        frame = data.frame(token, allow_short=True)
        points = frame.points
        np.save(clouds / f"{token}.npy", points)
        frames[token] = dict(path=str(frame.path), timestamp=frame.scans[0]["timestamp"])
        before = hashlib.sha256(points.tobytes()).hexdigest()
        row = dict(token=token, points=len(points), points_match_saved=len(points) == expected["points"])
        for name, fn in (("reference", select_points), ("fast_cpu", select_points_fast), ("torch_cpu", device)):
            times = []
            for _ in range(repeats):
                start = perf_counter()
                idx = fn(points, CONFIG, SEED)
                times.append((perf_counter() - start) * 1e3)
            row[f"{name}_ms"] = float(np.median(times))
            row[f"{name}_matches_saved"] = index_digest(idx) == expected["selection"]
        if hashlib.sha256(points.tobytes()).hexdigest() != before:
            raise ValueError("A selector modified the input cloud")
        rows.append(row)
    write_json(clouds / "frames.json", frames)
    return pd.DataFrame(rows)


def summarize(frames):
    """Median and 95th percentile over every timed repeat of every frame."""
    pooled = {}
    for row in frames:
        for name, values in row["samples_ms"].items():
            pooled.setdefault(name, []).extend(values)
    table = pd.DataFrame({name: dict(median_ms=np.median(v), p95_ms=np.percentile(v, 95), samples=len(v))
                          for name, v in pooled.items()}).T
    return table


def stage_table(frames):
    """Per-pipeline medians: selection, packing and detector, measured separately and end to end."""
    df = pd.DataFrame(frames)
    rows = []
    for name, label in PIPELINES.items():
        selector = 0.0 if name == "full" else df[f"{name}_ms"].median()
        pack = df["pack_full_ms" if name == "full" else "pack_selected_ms"].median()
        detector = df["detector_full_ms" if name == "full" else "detector_selected_ms"].median()
        pipeline = np.concatenate([r["samples_ms"][f"pipeline_{name}"] for r in frames])
        rows.append({"input": label, "selector ms": selector, "pack ms": pack, "detector ms": detector,
                     "selector + detector ms": selector + detector,
                     "end-to-end median ms": np.median(pipeline), "end-to-end p95 ms": np.percentile(pipeline, 95)})
    return pd.DataFrame(rows).set_index("input")


def plot_latency(frames, path=None):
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
