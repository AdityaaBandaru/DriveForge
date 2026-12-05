"""Read the saved experiment records in results/ and check that they are intact.

results/README.md describes every folder. Nothing here recomputes a detector
output; the notebook uses these helpers so that the reported tables come
from the saved files rather than from numbers typed into the text.
"""
from pathlib import Path

import pandas as pd

from .contracts import CLASSES, read_json, sha256

RESULTS = Path(__file__).resolve().parents[1] / "results"


def verify_checksums(root=RESULTS, manifest="SHA256SUMS"):
    """Compare every file listed in root/SHA256SUMS with its recorded hash; returns the failures."""
    root = Path(root)
    failures = []
    for line in (root / manifest).read_text().splitlines():
        expected, name = line.split(maxsplit=1)
        path = root / name
        if not path.is_file():
            failures.append(dict(file=name, problem="missing"))
        elif sha256(path) != expected:
            failures.append(dict(file=name, problem="hash differs"))
    return pd.DataFrame(failures, columns=["file", "problem"])


def official_table(folder=RESULTS / "official_mini_val"):
    """Official devkit mAP, NDS and the ten per-class APs (mean over the four distance thresholds)."""
    rows = {}
    for summary in sorted(Path(folder, "devkit").glob("*/metrics_summary.json")):
        record = read_json(summary)
        rows[summary.parent.name] = {"mAP": record["mean_ap"], "NDS": record["nd_score"],
                                     **{f"AP {c}": record["mean_dist_aps"][c] for c in CLASSES}}
    table = pd.DataFrame(rows).T
    table.index = [name.split("__s")[0] for name in table.index]
    return table


def latency_frames(folder=RESULTS / "stage12_latency"):
    return read_json(Path(folder) / "latency_frames.json")
