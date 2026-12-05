"""Checks that the real nuScenes-mini scans and a selector checkpoint match the Full25 record."""
import numpy as np

from .contracts import CLASSES, TRAIN, random_indices, select_rows, sha256


def check_training(data, record):
    """A selector checkpoint may only have seen distinct mini_train frames."""
    tokens = record["sample_tokens"]
    if not tokens or len(set(tokens)) != len(tokens) or any(data.scene(t) not in TRAIN for t in tokens):
        raise ValueError("Selector checkpoint includes unknown, duplicate or non-training frames")


def verify_frame(frame, data, meta):
    """Sweep identities, SHA-256 of every source file and the full/25% row counts must equal Full25."""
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
        inside = ((a[:, :3] > [-54, -54, -5]) & (a[:, :3] < [54, 54, 3])).all(axis=1)
        if (len(frame.points), len(a), int(inside.sum())) != (
                ref["input_points"], ref["retained_points"], ref["model_input_points"]):
            raise ValueError("Merged, retained or post-range counts differ from Full25")
