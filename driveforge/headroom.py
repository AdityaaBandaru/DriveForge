"""Detector-aligned sampling and headroom study.

Experiments A to D at the fixed 25% budget:
A  keyframe-first + voxel coverage at 0.5, 0.25, 0.15 m and on CenterPoint's
   own 0.075 x 0.075 x 0.2 m grid, plus a direct detector-voxel coverage
   objective (one point per occupied in-range detector voxel first);
B  the most recent complete sweeps, filled at random from the next sweep;
C  a ground-truth oracle that keeps rows inside annotated boxes widened by
   1 m first and fills the rest with the T+V 0.5 m order (diagnostic only);
D  an audit of what CenterPoint's hard voxelization keeps from each cloud.
"""
from dataclasses import replace

import numpy as np
import pandas as pd

from .contracts import read_json
from .evaluation import RANGE_BANDS, THRESHOLDS, ap_table, frame_tables, range_band
from .metrics import global_predictions
from .sampling import SamplerConfig
from .study import FOCUS, split_key
from .voxels import DETECTOR, hard_voxelize, voxel_centers

# nuScenes-mini scenes by the official detection split the checkpoint was trained on
# (checked against nuscenes.utils.splits in the notebook).
DETECTOR_TRAIN = ("scene-0061", "scene-0655", "scene-0757", "scene-1077", "scene-1094", "scene-1100")
HELD_OUT = ("scene-0103", "scene-0553", "scene-0796", "scene-0916")
REFERENCE_SCENES = ("scene-0103", "scene-0916")
SEEDS = (42, 43, 44)

DET_ORIGIN = DETECTOR.range[:3]
T_V = SamplerConfig("T+V 0.5m", keyframe_first=True, voxel_m=0.5)
CONFIGS = (
    SamplerConfig("uniform"),
    T_V,
    SamplerConfig("T+V 0.25m", keyframe_first=True, voxel_m=0.25, voxel_origin=DET_ORIGIN),
    SamplerConfig("T+V 0.15m", keyframe_first=True, voxel_m=0.15, voxel_origin=DET_ORIGIN),
    SamplerConfig("T+V detector grid", keyframe_first=True, voxel_m=DETECTOR.voxel, voxel_origin=DET_ORIGIN),
    SamplerConfig("detector-voxel coverage", keyframe_first=True, voxel_m=DETECTOR.voxel,
                  voxel_origin=DET_ORIGIN, coverage_first=True, keyframe_reps=True,
                  detector_range=DETECTOR.range),
    SamplerConfig("recent sweeps", recent_sweeps=True),
    SamplerConfig("oracle GT+1m", keyframe_first=True, voxel_m=0.5, oracle=True),
)


def ego_xy(meta):
    global_from_ego = np.array(meta["global_from_lidar"]) @ np.linalg.inv(np.array(meta["ego_from_lidar"]))
    return global_from_ego[:2, 3]


def detection_tables(out, methods=None, classes=FOCUS):
    """Prediction and ground-truth rows for every method and frame of a run."""
    sel = read_json(out / "selection.json")
    truth = read_json(out / "ground_truth.json")
    preds, gts = [], []
    for token in sel["tokens"]:
        meta = sel["frames"][token]
        for method in methods or sel["methods"]:
            with np.load(out / "predictions" / method / f"{token}.npz") as a:
                found = global_predictions(token, a["boxes"], a["scores"], a["labels"],
                                           np.array(meta["global_from_lidar"]), np.array(meta["ego_from_lidar"]))
                detector_s = float(np.median(a["seconds"]))
            p, g = frame_tables(token, found, truth[token], ego_xy(meta), classes=classes)
            config, seed = split_key(method)
            seed = -1 if seed is None else seed
            for df in (p, g):
                df.insert(0, "method", method)
                df.insert(1, "config", config)
                df.insert(2, "seed", seed)
                df.insert(4, "scene", meta["scene"])
            preds.append(p)
            gts.append(g.assign(selection_s=meta["selection_seconds"][method], detector_s=detector_s))
    return pd.concat(preds, ignore_index=True), pd.concat(gts, ignore_index=True)


def seed_mean_ap(pred, truth, by=("label",), thresholds=THRESHOLDS):
    """AP per seed for each configuration, then the mean and spread over seeds."""
    keys = ["config", "seed", *by]
    runs = ap_table(pred, truth, keys, thresholds)
    return (runs.groupby(["config", *by, "threshold"], sort=False)["ap"]
            .agg(ap="mean", ap_sd="std", seeds="size").reset_index())


def fixed_threshold(pred, truth, score=0.30, threshold=2.0):
    """Counts at one score threshold and match distance, pooled over frames, averaged over seeds."""
    col = f"tp_{threshold:g}"
    kept = pred[pred.score >= score]
    hit = truth[f"score_{threshold:g}"] >= score
    runs = pd.DataFrame(dict(
        tp=kept.groupby(["config", "seed"], sort=False)[col].sum(),
        fp=(~kept[col]).groupby([kept.config, kept.seed], sort=False).sum(),
        gt=truth.groupby(["config", "seed"], sort=False).size(),
        matched=hit.groupby([truth.config, truth.seed], sort=False).sum())).fillna(0)
    runs["fn"] = runs["gt"] - runs["matched"]
    runs["precision"] = runs["tp"] / (runs["tp"] + runs["fp"])
    runs["recall"] = runs["matched"] / runs["gt"]
    return runs.groupby(level="config", sort=False).mean()


def recall_by_band(truth, score=0.30, threshold=2.0):
    hit = truth[f"score_{threshold:g}"] >= score
    table = (hit.groupby([truth.config, truth.seed, truth.label, truth.band], sort=False).mean()
             .groupby(level=["config", "label", "band"], sort=False).mean().unstack("band"))
    return table[[b[2] for b in RANGE_BANDS]]


def fp_breakdown(pred, score=0.30):
    kept = pred[(pred.score >= score) & (pred.fp_type != "")]
    per_seed = kept.groupby(["config", "seed", "fp_type"], sort=False).size().unstack(fill_value=0)
    return per_seed.groupby(level="config", sort=False).mean()


def voxel_audit(out, clouds, methods=None, grid=DETECTOR):
    """What the detector's hard voxelization keeps from every selection, compared with Full."""
    sel = read_json(out / "selection.json")
    frame_rows, object_rows = [], []
    for token in sel["tokens"]:
        cloud = np.load(clouds / f"{token}.npy")
        owner = np.load(out / "objects" / f"{token}.npy")
        with np.load(out / "selection" / f"{token}.npz") as picks:
            picks = {m: picks[m] for m in (methods or sel["methods"])}
        full = hard_voxelize(cloud, grid)
        full_band = range_band(np.linalg.norm(voxel_centers(full.ids, grid)[:, :2], axis=1))
        # Every voxel of the full cloud, before the cap, for an uncapped reference.
        uncapped = hard_voxelize(cloud, replace(grid, max_voxels=10**9))
        objects = object_voxels(uncapped, owner)
        for method, idx in picks.items():
            points = cloud[idx]
            vox = hard_voxelize(points, grid)
            shared, in_full, in_method = np.intersect1d(full.ids, vox.ids, return_indices=True)
            lost = np.ones(len(full.ids), dtype=bool)
            lost[in_full] = False
            delta = np.abs(full.means[in_full] - vox.means[in_method])
            row = dict(method=method, token=token, scene=sel["frames"][token]["scene"],
                       rows=len(points), in_range=vox.in_range, occupied=vox.occupied, voxels=len(vox.ids),
                       voxel_cap_points=vox.voxel_cap_points, point_cap_points=vox.point_cap_points,
                       full_voxels=len(full.ids), shared_voxels=len(shared),
                       coverage=len(shared) / len(full.ids),
                       coverage_uncapped=np.isin(uncapped.ids, vox.ids).mean())
            for _, _, band in RANGE_BANDS:
                in_band = full_band == band
                row[f"coverage_{band}"] = 1 - lost[in_band].mean() if in_band.any() else np.nan
            for j, name in enumerate(("x", "y", "z", "intensity", "time_lag")):
                row[f"mean_abs_delta_{name}"] = float(delta[:, j].mean()) if len(delta) else np.nan
            frame_rows.append(row)
            kept_obj = object_voxels(vox, owner[idx])
            for gt, full_ids in objects.items():
                object_rows.append(dict(method=method, token=token, gt=gt, full_object_voxels=len(full_ids),
                                        object_voxels=len(kept_obj.get(gt, ())),
                                        object_coverage=np.isin(full_ids, kept_obj.get(gt, [])).mean()
                                        if len(full_ids) else np.nan))
    return pd.DataFrame(frame_rows), pd.DataFrame(object_rows)


def object_voxels(vox, owner):
    """Detector voxels that survive the caps and hold a point of each car or pedestrian box."""
    alive = (vox.row_voxel >= 0) & (owner >= 0)
    return {int(g): np.unique(vox.row_voxel[alive & (owner == g)]) for g in np.unique(owner[alive])}


def method_split(frame_table):
    keys = [split_key(m) for m in frame_table["method"]]
    return frame_table.assign(config=[k[0] for k in keys], seed=[-1 if k[1] is None else k[1] for k in keys])
