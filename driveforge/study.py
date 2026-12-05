"""Temporal and spatial sampling study: row selection, detector runs and scoring.

Runs use the same folder layout as the pilot (selection.json, selection/*.npz,
ground_truth.json, predictions/<method>/*.npz), so pilot_detector processes
them unchanged and every count comes from metrics.pilot_metrics.
"""
from pathlib import Path
import hashlib
from time import perf_counter
import subprocess

import numpy as np
import pandas as pd

from .config import sampler_configs
from .contracts import CLASSES, VAL, budget, ranked_indices, read_json, select_rows, write_json
from .data import box_labels, in_annotation_box, pose
from .hybrid import band_quotas, hybrid_select
from .metrics import global_predictions, ground_truth, pilot_metrics
from .sampling import SamplerConfig, keyframe_mask, select_points

FOCUS = ("car", "pedestrian")
BANDS = ("0-20m", "20-40m", "40m+")
SEEDS = (42, 43, 44, 45, 46)   # pilot frames; the expanded set used 42-44

SINGLE_COMPONENT = sampler_configs("single_component")


def method_key(config_name, seed):
    return f"{config_name}__s{seed}"


def split_key(key):
    name, _, seed = key.partition("__s")
    return name, (int(seed) if seed else None)


def ablation_configs(temporal, voxel):
    """All combinations of the chosen temporal, voxel and distance components."""
    configs = []
    for use_t in (False, True):
        for use_v in (False, True):
            for use_d in (False, True):
                parts = [p for p, on in (("T", use_t), ("V", use_v), ("D", use_d)) if on]
                configs.append(SamplerConfig(
                    "+".join(parts) if parts else "uniform",
                    keyframe_first=use_t and temporal.keyframe_first,
                    time_decay=temporal.time_decay if use_t else 0.0,
                    voxel_m=voxel.voxel_m if use_v else None,
                    distance_bands=use_d))
    return configs


def frame_tokens(data, scenes, exclude=()):
    """Keyframes in scenes with ten real sweeps, in scene and time order."""
    return [t for t in data.tokens(scenes) if t not in exclude and len(data.scans(t)) == 10]


def global_xyz(frame):
    return frame.points[:, :3] @ frame.lidar_global[:3, :3].T + frame.lidar_global[:3, 3]


def foreground_mask(data, frame, margin=1.0):
    """Oracle priority: rows inside any annotated detection box widened by margin on every side."""
    return box_labels(global_xyz(frame), data.detection_annotations(frame.token), margin)


def object_index(frame, truth, labels=FOCUS):
    """Index of the ground-truth record whose box holds each row, or -1."""
    xyz = global_xyz(frame)
    owner = np.full(len(xyz), -1, dtype=np.int32)
    for j, g in enumerate(truth):
        if g["label"] in labels:
            owner[in_annotation_box(xyz, g) & (owner < 0)] = j
    return owner


def prepare_selection(data, tokens, configs, out, clouds, seeds=SEEDS, scenes=VAL, learned_model=None,
                      oracle_margin=1.0, objects=False, allow_short=False):
    """Save the merged clouds, every selection and the matching ground truth.

    Only configurations flagged as oracle receive the ground-truth mask. With
    objects=True, objects/<token>.npy maps every row to its car or pedestrian box.
    """
    out, clouds = Path(out), Path(clouds)
    (out / "selection").mkdir(parents=True, exist_ok=True)
    clouds.mkdir(parents=True, exist_ok=True)
    methods = ["full"] + [method_key(c.name, s) for c in configs for s in seeds]
    if learned_model is not None:
        methods += ["learned", "hybrid"]
    frames, truth = {}, {}
    for token in tokens:
        frame = data.frame(token, allow_short=allow_short)
        points = frame.points
        # Confirm the loader's layout instead of assuming the first key_count rows.
        if not np.array_equal(np.flatnonzero(keyframe_mask(points)), np.arange(frame.key_count)):
            raise ValueError(f"Current-sweep rows of {token} are not the zero-lag prefix")
        np.save(clouds / f"{token}.npy", points)
        k = budget(len(points))
        picks, seconds = {"full": np.arange(len(points), dtype=np.int32)}, {"full": 0.0}
        foreground = (foreground_mask(data, frame, oracle_margin) if any(c.oracle for c in configs)
                      else None)
        for config in configs:
            for seed in seeds:
                start = perf_counter()
                idx = select_points(points, config, seed, priority=foreground if config.oracle else None)
                seconds[method_key(config.name, seed)] = perf_counter() - start
                select_rows(points, idx, k)
                picks[method_key(config.name, seed)] = idx.astype(np.int32)
        if learned_model is not None:
            # Same timing convention as the pilot: both learned methods include scoring.
            start = perf_counter()
            logits = learned_model.score(points)
            scoring = perf_counter() - start
            for name, pick in (("learned", lambda: ranked_indices(logits)),
                               ("hybrid", lambda: hybrid_select(points, logits))):
                start = perf_counter()
                idx = pick()
                seconds[name] = perf_counter() - start + scoring
                select_rows(points, idx, k)
                picks[name] = idx.astype(np.int32)
        np.savez_compressed(out / "selection" / f"{token}.npz", **picks)
        scan = frame.scans[0]
        calib = data.get("calibrated_sensor", scan["calibrated_sensor_token"])
        frames[token] = dict(scene=frame.scene, path=str(frame.path), timestamp=scan["timestamp"],
                             points=len(points), keyframe_points=frame.key_count,
                             global_from_lidar=frame.lidar_global.tolist(), ego_from_lidar=pose(calib).tolist(),
                             selection_seconds=seconds,
                             foreground_points=None if foreground is None else int(foreground.sum()),
                             # Index checksums let a rerun prove it selected the same rows.
                             selection_sha256={m: hashlib.sha256(i.tobytes()).hexdigest() for m, i in picks.items()})
        truth[token] = [{**g, "xy": g["xy"].tolist()} for g in ground_truth(data, token, scenes=scenes, boxes=True)]
        if objects:
            (out / "objects").mkdir(exist_ok=True)
            np.save(out / "objects" / f"{token}.npy", object_index(frame, truth[token]))
    write_json(out / "selection.json", dict(
        tokens=list(tokens), methods=methods, seeds=list(seeds), retention=0.25,
        budget_rule="round(N * 0.25), Python half-to-even", scenes=list(scenes),
        oracle_margin_m=oracle_margin, configs=[vars(c) for c in configs], frames=frames))
    write_json(out / "ground_truth.json", truth)
    return methods


def run_detector(det_python, project, base, out, clouds, repeats=3):
    """Run frozen CenterPoint in its own environment; progress goes to detector.log."""
    with open(Path(out) / "detector.log", "w") as log:
        subprocess.run([str(det_python), "-u", "-m", "driveforge.pilot_detector", "--base", str(base),
                        "--out", str(out), "--clouds", str(clouds), "--repeats", str(repeats)],
                       cwd=project, check=True, stdout=log, stderr=subprocess.STDOUT)


def _counts(result):
    o = result["overall"]
    return o["tp"], o["fp"], o["fn"]


def score_run(out, clouds, methods=None):
    """One row per method and frame, scored with the pilot matcher."""
    out, clouds = Path(out), Path(clouds)
    sel = read_json(out / "selection.json")
    truth = read_json(out / "ground_truth.json")
    if read_json(out / "detector.json")["classes"] != list(CLASSES):
        raise ValueError("Detector class order differs from the scoring labels")
    rows = []
    for token in sel["tokens"]:
        meta = sel["frames"][token]
        cloud = np.load(clouds / f"{token}.npy", mmap_mode="r")
        bands, _ = band_quotas(np.asarray(cloud[:, :2]))
        gt_all = {token: truth[token]}
        gt_focus = {token: [g for g in truth[token] if g["label"] in FOCUS]}
        with np.load(out / "selection" / f"{token}.npz") as picks:
            for method in methods or sel["methods"]:
                idx = picks[method]
                with np.load(out / "predictions" / method / f"{token}.npz") as a:
                    pred = global_predictions(token, a["boxes"], a["scores"], a["labels"],
                                              np.array(meta["global_from_lidar"]), np.array(meta["ego_from_lidar"]))
                    detector_s = float(np.median(a["seconds"]))
                every = pilot_metrics({token: pred}, gt_all)
                focus = pilot_metrics({token: [p for p in pred if p["detection_name"] in FOCUS]}, gt_focus)
                tp, fp, fn = _counts(focus)
                # Same-class matching means the two-class score must equal the per-class sum.
                if tp != sum(every["per_class"][c]["tp"] for c in FOCUS):
                    raise ValueError(f"Inconsistent class scoring for {method}, {token}")
                config, seed = split_key(method)
                row = dict(method=method, config=config, seed=seed, token=token, scene=meta["scene"],
                           points=meta["points"], retained=len(idx), tp=tp, fp=fp, fn=fn,
                           selection_s=meta["selection_seconds"][method], detector_s=detector_s)
                for c in FOCUS:
                    row[f"{c}_tp"] = every["per_class"][c]["tp"]
                    row[f"{c}_gt"] = every["per_class"][c]["tp"] + every["per_class"][c]["fn"]
                kept = np.bincount(bands[idx], minlength=3)
                for b, band in enumerate(BANDS):
                    row[f"gt_{band}"] = focus["gt_distance"][band]["total"]
                    row[f"tp_{band}"] = focus["gt_distance"][band]["matched"]
                    row[f"kept_{band}"] = int(kept[b])
                rows.append(row)
    frame_rows = pd.DataFrame(rows)
    frame_rows["end_to_end_s"] = frame_rows["selection_s"] + frame_rows["detector_s"]
    return frame_rows


def per_seed(frame_rows):
    """Pool frames for each configuration and seed, as the pilot table does."""
    sums = [c for c in frame_rows if c.endswith(("_tp", "_gt")) or c.startswith(("tp_", "gt_", "kept_"))]
    runs = (frame_rows.fillna({"seed": -1})
            .groupby(["config", "seed"], sort=False)
            .agg(frames=("token", "nunique"), tp=("tp", "sum"), fp=("fp", "sum"), fn=("fn", "sum"),
                 selection_s=("selection_s", "mean"), detector_s=("detector_s", "mean"),
                 end_to_end_s=("end_to_end_s", "mean"), **{c: (c, "sum") for c in sums})
            .reset_index())
    runs["gt"] = runs.tp + runs.fn
    runs["precision"] = runs.tp / (runs.tp + runs.fp)
    runs["recall"] = runs.tp / (runs.tp + runs.fn)
    for band in BANDS:
        runs[f"recall_{band}"] = runs[f"tp_{band}"] / runs[f"gt_{band}"].where(runs[f"gt_{band}"] > 0)
    return runs


def summarize(frame_rows):
    """Mean and seed standard deviation for each configuration."""
    runs = per_seed(frame_rows)
    metrics = ["tp", "fp", "fn", "precision", "recall", "car_tp", "pedestrian_tp",
               *[f"recall_{b}" for b in BANDS], *[f"kept_{b}" for b in BANDS],
               "selection_s", "detector_s", "end_to_end_s"]
    grouped = runs.groupby("config", sort=False)
    table = grouped[metrics].mean()
    spread = grouped[["tp", "precision", "recall"]].std(ddof=1).add_suffix("_sd")
    table = table.join(spread)
    table.insert(0, "seeds", grouped.size())
    table.insert(1, "gt", grouped["gt"].first())
    return table


def paired_recall_gain(frame_rows, method, reference="uniform", draws=10000, seed=0):
    """Per-frame recall difference averaged over seeds, with a frame bootstrap interval."""
    per_frame = (frame_rows[frame_rows.config.isin([method, reference])]
                 .groupby(["config", "token"])[["tp", "fn"]].mean())
    a, b = per_frame.loc[method], per_frame.loc[reference]
    gt = (b.tp + b.fn).to_numpy()
    diff_tp = (a.tp - b.tp).to_numpy()
    rng = np.random.default_rng(seed)
    sample = rng.integers(0, len(gt), size=(draws, len(gt)))
    boot = diff_tp[sample].sum(axis=1) / gt[sample].sum(axis=1)
    return dict(method=method, frames=len(gt), recall_gain=diff_tp.sum() / gt.sum(),
                ci_low=np.quantile(boot, 0.025), ci_high=np.quantile(boot, 0.975),
                frames_better=int((diff_tp > 0).sum()), frames_worse=int((diff_tp < 0).sum()))


def paired_precision_change(frame_rows, method, reference="uniform", draws=10000, seed=0):
    """Pooled precision difference with the same frame bootstrap as paired_recall_gain.

    Returns (difference, ci_low, ci_high).
    """
    per_frame = (frame_rows[frame_rows.config.isin([method, reference])]
                 .groupby(["config", "token"])[["tp", "fp"]].mean())
    a, b = per_frame.loc[method], per_frame.loc[reference]
    sample = np.random.default_rng(seed).integers(0, len(a), size=(draws, len(a)))

    def pooled(f, idx):
        tp, fp = f.tp.to_numpy()[idx], f.fp.to_numpy()[idx]
        return tp.sum(-1) / (tp + fp).sum(-1)

    everything = np.arange(len(a))
    boot = pooled(a, sample) - pooled(b, sample)
    return (pooled(a, everything) - pooled(b, everything), *np.quantile(boot, [0.025, 0.975]))
