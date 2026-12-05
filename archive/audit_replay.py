"""ARCHIVED, not part of the package. Replay of the archived Full25 detections.

This was driveforge/audit.py up to bundle 8fa9ca19. run() and main() read
reference/<token>/{025,100}.npz, archived CenterPoint outputs that were never
shipped with the bundle, so this path could not run. check_training and
verify_frame, which the notebook uses, now live in driveforge/audit.py.
Kept for provenance; imports refer to the package as it was.
"""
import argparse

import numpy as np
import torch

from .contracts import (CLASSES, REFERENCE, TRAIN, budget, random_indices, read_json,
                        select_rows, sha256, write_json)
from .data import Mini, keyframe_labels, pose
from .metrics import global_predictions, ground_truth, pilot_metrics
from .train import load_selector

def check_training(data, record):
    tokens = record["sample_tokens"]
    if not tokens or len(set(tokens)) != len(tokens) or any(data.scene(t) not in TRAIN for t in tokens):
        raise ValueError("Selector checkpoint includes unknown, duplicate or non-training frames")

def verify_frame(frame, data, meta):
    rows = meta["results"]
    if frame.scene != meta["scene"] or tuple(meta["classes"]) != CLASSES:
        raise ValueError("Full25 scene/classes mismatch")
    if len(frame.scans) != len(meta["sweeps"]) or len(frame.scans) != 10:
        raise ValueError("Sweep count differs from Full25")
    for scan, expected in zip(frame.scans, meta["sweeps"]):
        lag = np.float32((frame.scans[0]["timestamp"] - scan["timestamp"]) / 1e6)
        if (scan["token"] != expected["token"] or scan["filename"] != expected["filename"] or
                lag != np.float32(expected["time_lag_s"]) or
                sha256(data.root / scan["filename"]) != expected["sha256"]):
            raise ValueError(f"Sweep identity/content mismatch: {scan['filename']}")
    for frac, idx in [(1., np.arange(len(frame.points))), (0.25, random_indices(len(frame.points)))]:
        ref = next(r for r in rows if r["retention"] == frac)
        a = select_rows(frame.points, idx)
        inside = ((a[:,:3] > [-54,-54,-5]) & (a[:,:3] < [54,54,3])).all(axis=1)
        if (len(frame.points), len(a), int(inside.sum())) != (
                ref["input_points"], ref["retained_points"], ref["model_input_points"]):
            raise ValueError("Merged, retained or post-range counts differ from Full25")

def proxy_counts(labels, idx):
    idx = idx[idx < len(labels)]
    return dict(keyframe_fg=int(labels.sum()), retained_keyframe=int(len(idx)),
                retained_keyframe_fg=int(labels[idx].sum()))

def run(data, selector_path=None):
    trained = None
    if selector_path is not None:
        trained, record = load_selector(selector_path, "cpu")
        check_training(data, record)
    metadata = read_json(REFERENCE / "full25.json")
    preds = {method:{} for method in ("025","100")}
    gt, rows = {}, []
    for t, meta in metadata.items():
        frame = data.frame(t)
        verify_frame(frame, data, meta)
        ego = pose(data.get("calibrated_sensor", frame.scans[0]["calibrated_sensor_token"]))
        gt[t] = ground_truth(data, t)
        for method in preds:
            with np.load(REFERENCE / t / f"{method}.npz", allow_pickle=False) as a:
                preds[method][t] = global_predictions(t, a["boxes"], a["scores"], a["labels"],
                                                       frame.lidar_global, ego)
        labels = keyframe_labels(data, frame, purpose="evaluation")
        row = dict(sample_token=t, scene=frame.scene, merged=len(frame.points), k=budget(len(frame.points)),
                   random42=proxy_counts(labels, random_indices(len(frame.points))))
        if trained is not None:
            idx = trained.select(frame.points)
            select_rows(frame.points, idx, count=row["k"])
            row["learned"] = proxy_counts(labels, idx)
        rows.append(row)
    return dict(verified_scans=sum(len(m["sweeps"]) for m in metadata.values()), samples=rows,
                selector_sha256=sha256(selector_path) if selector_path else None,
                archived_detector_pilot={k:pilot_metrics(v, gt) for k,v in preds.items()})

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", required=True)
    p.add_argument("--selector")
    p.add_argument("--out", required=True)
    a = p.parse_args()
    torch.set_num_threads(2)
    report = run(Mini(a.data), a.selector)
    write_json(a.out, report)
    for r in report["samples"]:
        print(r)
    for k, v in report["archived_detector_pilot"].items():
        print("Archived detections", k, v["overall"])

if __name__ == "__main__":
    main()
