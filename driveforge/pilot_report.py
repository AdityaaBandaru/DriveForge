"""Re-score the saved LiDAR boxes without a GPU or a nuScenes download."""
import argparse
import csv
from pathlib import Path

import numpy as np

from .contracts import CLASSES, budget, read_json
from .metrics import global_predictions, pilot_metrics

METHODS = ("full", "random", "learned", "hybrid")
FOCUS = ("car", "pedestrian")


def save_csv(path, rows):
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def tally(items):
    tp, fp, fn = (sum(x[key] for x in items) for key in ("tp", "fp", "fn"))
    return dict(gt=tp + fn, tp=tp, fp=fp, fn=fn, precision=tp / (tp + fp) if tp + fp else None,
                recall=tp / (tp + fn) if tp + fn else None)


def score_run(out):
    sel = read_json(out / "selection.json")
    detector = read_json(out / "detector.json")
    ground_truth = read_json(out / "ground_truth.json")
    tokens = sel["tokens"]
    if (len(tokens) != 5 or len(set(tokens)) != 5 or list(METHODS) != sel["methods"]
            or set(tokens) != set(ground_truth) or set(tokens) != set(sel["frames"])
            or detector["classes"] != list(CLASSES)):
        raise ValueError("Expected five paired frames and the recorded CenterPoint label order")
    rows, classes, summaries = [], [], []
    for method in METHODS:
        folder = out / "predictions" / method
        if {p.stem for p in folder.glob("*.npz")} != set(tokens):
            raise ValueError(f"Incomplete predictions for {method}")
        method_rows = []
        for token in tokens:
            f = sel["frames"][token]
            with np.load(out / "selection" / f"{token}.npz") as pick:
                idx = pick[method]
                n = f["points"]
                k = n if method == "full" else budget(n)
                if (idx.shape != (k,) or idx.dtype.kind not in "iu"
                        or np.any(idx[1:] <= idx[:-1]) or np.any((idx < 0) | (idx >= n))):
                    raise ValueError(f"Invalid selection: {token}, {method}")
            with np.load(folder / f"{token}.npz") as a:
                pred = global_predictions(token, a["boxes"], a["scores"], a["labels"],
                                          np.array(f["global_from_lidar"]), np.array(f["ego_from_lidar"]))
                times = a["seconds"]
                packed = int(a["post_range"])
                if (not 0 < packed <= k or times.shape != (detector["timed_repeats"],)
                        or not np.isfinite(times).all() or np.any(times <= 0)):
                    raise ValueError(f"Invalid detector record: {token}, {method}")
                base = dict(sample_token=token, scene=f["scene"], method=method, original=n,
                            retained=k, post_range=packed, raw_boxes=len(a["scores"]),
                            selector_s=f["selection_seconds"][method], detector_median_s=float(np.median(times)))
            counts = pilot_metrics({token: pred}, {token: ground_truth[token]})["per_class"]
            for label in CLASSES:
                classes.append(dict(sample_token=token, method=method, label=label, **tally([counts[label]])))
            for scope, labels in (("cars_and_pedestrians", FOCUS), ("all_10_classes", CLASSES)):
                method_rows.append(dict(scope=scope, **base, **tally([counts[x] for x in labels])))
        rows.extend(method_rows)
        for scope in ("cars_and_pedestrians", "all_10_classes"):
            group = [r for r in method_rows if r["scope"] == scope]
            summaries.append(dict(scope=scope, method=method, frames=len(group), **tally(group),
                                  mean_selector_s=float(np.mean([r["selector_s"] for r in group])),
                                  mean_frame_detector_median_s=float(np.mean([r["detector_median_s"] for r in group]))))
    for scope in ("cars_and_pedestrians", "all_10_classes"):
        if len({r["gt"] for r in summaries if r["scope"] == scope}) != 1:
            raise ValueError("Ground truth differs across paired methods")
    by_class = [dict(method=m, label=c, **tally([r for r in classes if r["method"] == m and r["label"] == c]))
                for m in METHODS for c in CLASSES]
    save_csv(out / "per_frame.csv", rows)
    save_csv(out / "per_frame_class.csv", classes)
    save_csv(out / "per_class.csv", by_class)
    save_csv(out / "summary.csv", summaries)
    return summaries


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    for row in score_run(parser.parse_args().run):
        print(row)
