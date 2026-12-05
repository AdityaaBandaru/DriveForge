"""Read CenterPoint's real preprocessing settings and check the NumPy voxel replica against mmcv.

Run only with the pinned CenterPoint interpreter.
"""
import argparse
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

from .contracts import read_json, write_json
from .detector import CenterPoint
from .voxels import VoxelGrid, hard_voxelize


def preprocessing(model):
    """Settings of the voxel layer that runs at test time, plus the config entries around it."""
    cfg = model.cfg
    pre = model.data_preprocessor
    layer = pre.voxel_layer
    caps = list(layer.max_voxels) if isinstance(layer.max_voxels, (list, tuple)) else [layer.max_voxels] * 2
    train_set = cfg.train_dataloader.dataset
    while "dataset" in train_set:  # CBGSDataset wraps the NuScenes dataset
        train_set = train_set.dataset
    return dict(voxel_type=getattr(pre, "voxel_type", cfg.model.data_preprocessor.get("voxel_type", "hard")),
                voxel_size=[float(v) for v in layer.voxel_size],
                point_cloud_range=[float(v) for v in layer.point_cloud_range],
                max_num_points=int(layer.max_num_points), max_voxels=[int(v) for v in caps],
                runtime_max_voxels=int(caps[0 if layer.training else 1]),
                voxel_encoder=dict(cfg.model.pts_voxel_encoder), test_pipeline=[dict(s) for s in cfg.test_pipeline],
                train_ann_file=train_set.ann_file, val_ann_file=cfg.val_dataloader.dataset.ann_file)


def compare(detector, frame, points, grid):
    """Voxelize the packed input with the model's own layer and with the replica."""
    batch, _ = detector.pack(frame, points)
    seen = batch["inputs"]["points"][0].to(detector.device)
    voxels, coors, counts = detector.model.data_preprocessor.voxel_layer(seen)
    real_means = (voxels[:, :, :5].sum(1) / counts.clamp(min=1)[:, None]).cpu().numpy()
    coors = coors.cpu().numpy()  # (z, y, x)
    nx, ny, nz = grid.shape
    real_ids = (coors[:, 2] * ny + coors[:, 1]) * nz + coors[:, 0]
    replica = hard_voxelize(np.ascontiguousarray(points), grid)
    same_order = len(real_ids) == len(replica.ids) and bool(np.array_equal(real_ids, replica.ids))
    same_set = bool(np.array_equal(np.sort(real_ids), np.sort(replica.ids)))
    order = np.argsort(real_ids)
    match = np.searchsorted(np.sort(real_ids), replica.ids)
    ok = same_set and len(real_ids) > 0
    return dict(rows=len(points), rows_after_pipeline=int(len(seen)), replica_in_range=replica.in_range,
                voxels=int(len(real_ids)), replica_voxels=int(len(replica.ids)), same_voxel_set=same_set,
                same_creation_order=same_order,
                same_counts=bool(ok and np.array_equal(counts.cpu().numpy()[order][match], replica.counts)),
                max_mean_difference=float(np.abs(real_means[order][match] - replica.means).max()) if ok else None)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("base", "out", "clouds"):
        parser.add_argument("--" + name, required=True, type=Path)
    parser.add_argument("--frames", type=int, default=3)
    args = parser.parse_args()
    detector = CenterPoint(args.base / "mmdetection3d", args.base / "centerpoint.pth", device="cuda:0")
    settings = preprocessing(detector.model)
    grid = VoxelGrid(voxel=tuple(settings["voxel_size"]), range=tuple(settings["point_cloud_range"]),
                     max_points=settings["max_num_points"], max_voxels=settings["runtime_max_voxels"])
    selection = read_json(args.out / "selection.json")
    checks = []
    for token in selection["tokens"][:: max(len(selection["tokens"]) // args.frames, 1)][: args.frames]:
        meta = selection["frames"][token]
        frame = SimpleNamespace(token=token, path=Path(meta["path"]), scans=[{"timestamp": meta["timestamp"]}])
        cloud = np.load(args.clouds / f"{token}.npy")
        with np.load(args.out / "selection" / f"{token}.npz") as picks:
            for method in ("full", *[m for m in picks.files if m.endswith("__s42")]):
                checks.append(dict(token=token, method=method, **compare(detector, frame, cloud[picks[method]], grid)))
    write_json(args.out / "detector_preprocessing.json",
               dict(settings=settings, replica_grid=vars(grid), checks=checks))
    matching = sum(c["same_creation_order"] and c["same_counts"] for c in checks)
    print(f"{matching}/{len(checks)} inputs match the replica")


if __name__ == "__main__":
    with torch.inference_mode():
        main()
