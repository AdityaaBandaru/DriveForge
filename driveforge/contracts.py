"""Fixed conventions shared by every DriveForge experiment.

These were recovered from the original Full25 manifests and must not change
without invalidating the saved results:

* a merged cloud is a C-contiguous float32 array of shape [N, 5] with columns
  x, y, z, intensity, time_lag (seconds since the current sweep);
* the reduced input keeps exactly budget(N) = round(0.25 N) rows;
* selected rows are given as sorted, unique row indices into the merged cloud;
* the pinned CenterPoint source commit, checkpoint hash and class order.
"""
from pathlib import Path
import hashlib
import json
import os
import random
import tempfile

import numpy as np

CLASSES = ("car", "truck", "construction_vehicle", "bus", "trailer", "barrier",
           "motorcycle", "bicycle", "pedestrian", "traffic_cone")

# Official nuScenes-mini split. Note that six of the eight mini_train scenes are
# in the full train split the public CenterPoint checkpoint was trained on;
# headroom.HELD_OUT lists the four scenes it never saw.
TRAIN = ("scene-0061", "scene-0553", "scene-0655", "scene-0757", "scene-0796",
         "scene-1077", "scene-1094", "scene-1100")
VAL = ("scene-0103", "scene-0916")

# Pinned MMDetection3D commit and CenterPoint checkpoint (SHA-256).
COMMIT = "fe25f7a51d36e3702f961e198894580d83c4387b"
CKPT_HASH = "04cb3a3b959ddaf00edbfc1b7cebde2b16c7821358d6b8ef6ca59d144d19d268"
DETECTOR_CONFIG = "configs/centerpoint/centerpoint_voxel0075_second_secfpn_head-circlenms_8xb4-cyclic-20e_nus-3d.py"

REFERENCE = Path(__file__).resolve().parents[1] / "reference"


def read_json(path):
    return json.loads(Path(path).read_text())


def write_json(path, obj):
    """Write JSON atomically, so an interrupted run never leaves a half-written file."""
    path = Path(path)
    path.parent.mkdir(exist_ok=True, parents=True)
    with tempfile.NamedTemporaryFile("w", dir=path.parent, delete=False) as f:
        json.dump(obj, f, indent=2, allow_nan=False)
        f.write("\n")
    os.replace(f.name, path)


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def seed_all(seed):
    """Seed Python, NumPy and PyTorch and make PyTorch deterministic (used for selector training)."""
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    import torch
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False


def check_cloud(points):
    if not isinstance(points, np.ndarray) or points.ndim != 2 or points.shape[1] != 5:
        raise ValueError("Expected a NumPy [N,5] cloud")
    if points.dtype != np.float32 or not np.isfinite(points).all():
        raise ValueError("Expected finite float32 rows")


def budget(n):
    """Rows kept from an N-row cloud: round(0.25 N) with Python's round-half-to-even, as in Full25."""
    return round(n * 0.25)


def random_indices(n, seed=42):
    """The uniform random baseline: budget(n) rows without replacement, sorted."""
    return np.sort(np.random.default_rng(seed).choice(n, size=budget(n), replace=False))


def ranked_indices(scores):
    """The budget(n) highest-scoring rows, sorted by row index."""
    scores = np.asarray(scores)
    if scores.ndim != 1 or not np.isfinite(scores).all():
        raise ValueError("One finite score per original row is required")
    # Stable descending sort: the smaller original index wins ties at the cutoff.
    return np.sort(np.argsort(-scores, kind="stable")[:budget(len(scores))])


def select_rows(points, indices, count=None):
    """Validate a selection and return points[indices] as a contiguous copy.

    The indices must be one-dimensional integers, strictly increasing and in
    bounds; with count, there must be exactly that many.
    """
    check_cloud(points)
    idx = np.asarray(indices)
    if idx.ndim != 1 or idx.dtype.kind not in "iu":
        raise ValueError("Expected one-dimensional integer row indices")
    if count is not None and len(idx) != count:
        raise ValueError("Wrong number of retained rows")
    if len(idx) and (idx[0] < 0 or idx[-1] >= len(points) or np.any(idx[1:] <= idx[:-1])):
        raise ValueError("Row indices must be unique, increasing and in bounds")
    return np.ascontiguousarray(points[idx])
