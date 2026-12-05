"""NumPy replica of CenterPoint's hard voxelization at test time.

The pinned config feeds points through PointsRangeFilter and then mmcv's hard
voxelization (voxel 0.075 x 0.075 x 0.2 m, at most 10 points per voxel and
120,000 voxels). Hard voxelization is first come, first served in row order,
so the row order of a cloud decides which voxels and points survive the caps.
detector_audit.py compares this replica with the model's own voxel layer.
"""
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class VoxelGrid:
    voxel: tuple = (0.075, 0.075, 0.2)
    range: tuple = (-54.0, -54.0, -5.0, 54.0, 54.0, 3.0)
    max_points: int = 10
    max_voxels: int = 120000

    @property
    def shape(self):
        lo, hi = np.array(self.range[:3]), np.array(self.range[3:])
        return tuple(int(s) for s in np.round((hi - lo) / np.array(self.voxel)))

    @property
    def origin(self):
        return self.range[:3]


DETECTOR = VoxelGrid()


def in_range(points, grid=DETECTOR):
    # mmdet3d's PointsRangeFilter keeps points strictly inside the range.
    lo, hi = np.float32(grid.range[:3]), np.float32(grid.range[3:])
    xyz = points[:, :3]
    return ((xyz > lo) & (xyz < hi)).all(axis=1)


def voxel_ids(xyz, voxel, origin=(0.0, 0.0, 0.0), shape=None):
    """One integer per point; with a shape, points outside the grid get -1."""
    # float32 arithmetic, as in mmcv, so boundary points land in the same voxel.
    cells = np.floor((xyz.astype(np.float32) - np.float32(origin)) / np.float32(voxel)).astype(np.int64)
    if shape is None:
        cells -= cells.min(axis=0) if len(cells) else 0
        span = cells.max(axis=0) + 1 if len(cells) else np.ones(3, np.int64)
        valid = np.ones(len(cells), dtype=bool)
    else:
        span = np.asarray(shape, dtype=np.int64)
        valid = ((cells >= 0) & (cells < span)).all(axis=1)
    ids = (cells[:, 0] * span[1] + cells[:, 1]) * span[2] + cells[:, 2]
    return np.where(valid, ids, -1)


@dataclass
class Voxelized:
    ids: np.ndarray        # kept voxel ids in the order the detector creates them
    counts: np.ndarray     # points per kept voxel after the point cap
    means: np.ndarray      # mean of the five features per kept voxel (HardSimpleVFE)
    in_range: int          # rows that pass the range filter
    occupied: int          # distinct voxels before the voxel cap
    voxel_cap_points: int  # rows lost because their voxel came after the cap
    point_cap_points: int  # rows lost to the per-voxel point limit
    row_voxel: np.ndarray  # per input row, its voxel id if that voxel survives the cap, else -1


def hard_voxelize(points, grid=DETECTOR):
    n = len(points)
    rows = np.flatnonzero(in_range(points, grid))
    ids = voxel_ids(points[rows, :3], grid.voxel, grid.origin, grid.shape)
    rows, ids = rows[ids >= 0], ids[ids >= 0]
    points = points[rows]
    unique, first, inverse = np.unique(ids, return_index=True, return_inverse=True)
    # Voxels are numbered by the row that first reaches them.
    creation = np.empty(len(unique), dtype=np.int64)
    creation[np.argsort(first, kind="stable")] = np.arange(len(unique))
    order = np.argsort(inverse, kind="stable")
    starts = np.r_[0, np.cumsum(np.bincount(inverse, minlength=len(unique)))[:-1]]
    slot = np.empty(len(ids), dtype=np.int64)
    slot[order] = np.arange(len(ids)) - starts[inverse[order]]
    voxel_kept = creation[inverse] < grid.max_voxels
    kept = voxel_kept & (slot < grid.max_points)
    rank = creation[inverse[kept]]
    count = np.bincount(rank, minlength=min(len(unique), grid.max_voxels))
    sums = np.stack([np.bincount(rank, weights=points[kept, j].astype(np.float64), minlength=len(count))
                     for j in range(points.shape[1])], axis=1)
    kept_ids = np.empty(len(count), dtype=np.int64)
    kept_ids[rank] = ids[kept]
    row_voxel = np.full(n, -1, dtype=np.int64)
    row_voxel[rows[voxel_kept]] = ids[voxel_kept]
    return Voxelized(ids=kept_ids, counts=count, means=sums / np.maximum(count, 1)[:, None],
                     in_range=len(points), occupied=len(unique),
                     voxel_cap_points=int((~voxel_kept).sum()),
                     point_cap_points=int((voxel_kept & (slot >= grid.max_points)).sum()),
                     row_voxel=row_voxel)


def voxel_centers(ids, grid=DETECTOR):
    _, ny, nz = grid.shape
    cells = np.stack([ids // (ny * nz), (ids // nz) % ny, ids % nz], axis=1)
    return (cells + 0.5) * np.array(grid.voxel) + np.array(grid.origin)
