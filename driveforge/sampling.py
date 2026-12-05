"""Interpretable temporal and spatial selectors for the fixed 25% budget.

Each selector returns sorted, unique row indices into the merged cloud, so the
detector always receives points[indices] with all five features untouched.

All methods share one ranking rule. Every point draws a random key log(u) / w
(Efraimidis and Spirakis), so keeping the k largest keys is weighted sampling
without replacement with probabilities proportional to w. Optional components
reorder that ranking and can be switched on independently:

* temporal: keyframe_first puts every current-sweep point ahead of older
  sweeps, time_decay sets w = exp(-lambda * time_lag), and recent_sweeps keeps
  whole sweeps from the newest backwards.
* spatial: voxel_m ranks one representative per occupied voxel ahead of the
  remaining points. It is one edge length or an (x, y, z) size, on a grid that
  starts at voxel_origin. coverage_first ranks those representatives ahead of
  the keyframe, keyframe_reps prefers a current-sweep point as representative,
  and detector_range sends points the detector would crop to the end.
* distance: distance_bands splits the budget across 0-20 m, 20-40 m and 40 m+
  with the same quotas as the hybrid selector, then ranks inside each band.
* oracle: rows flagged by a ground-truth mask go first. Only the oracle
  diagnostic may pass that mask; deployable configurations refuse it.

With every component off, the selector is exactly the project's seeded uniform
random baseline.

This is the reference implementation that produced every saved selection.
fast_sampling.py returns the same rows faster for the configurations used by
the default pipeline (see config.DEFAULT_CONFIG).
"""
from dataclasses import dataclass

import numpy as np

from .contracts import budget, check_cloud, random_indices
from .hybrid import band_quotas
from .voxels import voxel_ids


@dataclass(frozen=True)
class SamplerConfig:
    name: str
    keyframe_first: bool = False
    time_decay: float = 0.0       # 1/s; time_lag is the age of each sweep in seconds
    voxel_m: float | tuple | None = None
    distance_bands: bool = False
    voxel_origin: tuple = (0.0, 0.0, 0.0)
    recent_sweeps: bool = False
    coverage_first: bool = False
    keyframe_reps: bool = False
    detector_range: tuple | None = None
    oracle: bool = False

    @property
    def is_uniform(self):
        return not (self.keyframe_first or self.time_decay or self.voxel_m or self.distance_bands
                    or self.recent_sweeps or self.detector_range or self.oracle)


def keyframe_mask(points):
    """Rows of the current (keyframe) sweep."""
    # The loader writes time_lag = (t_keyframe - t_sweep) / 1e6 and requires strictly
    # older sweeps, so the current sweep is exactly the rows with zero lag.
    return points[:, 4] == 0


def random_keys(rng, weights):
    """Efraimidis-Spirakis keys log(u) / w; the k largest are a weighted sample without replacement."""
    u = rng.random(len(weights))
    return np.log(u) / weights


def voxel_representatives(xyz, keys, voxel_m, origin=(0.0, 0.0, 0.0), preferred=None, eligible=None):
    """Mark one point in every occupied voxel: a preferred point if there is one, else the highest key."""
    voxel = voxel_ids(xyz, voxel_m, origin)
    if eligible is not None:
        voxel = np.where(eligible, voxel, -1)
    columns = [-keys] + ([] if preferred is None else [~preferred]) + [voxel]
    order = np.lexsort(columns)
    first = np.ones(len(order), dtype=bool)
    first[1:] = voxel[order[1:]] != voxel[order[:-1]]
    first &= voxel[order] >= 0
    representative = np.zeros(len(xyz), dtype=bool)
    representative[order[first]] = True
    return representative


def in_box(xyz, lo, hi):
    # Strict inequalities and float32 bounds, like mmdet3d's PointsRangeFilter.
    return ((xyz > np.float32(lo)) & (xyz < np.float32(hi))).all(axis=1)


def select_points(points, config, seed, priority=None):
    """Sorted row indices of the budget(N) points kept by config with this seed.

    priority is the ground-truth row mask and is accepted only by the oracle.
    """
    check_cloud(points)
    if (priority is not None) != config.oracle:
        raise ValueError("Only the oracle configuration takes a ground-truth mask, and it requires one")
    n = len(points)
    if config.is_uniform:
        return random_indices(n, seed=seed)
    if budget(n) == 0:
        return np.empty(0, dtype=np.int64)

    rng = np.random.default_rng(seed)
    weights = np.exp(-config.time_decay * points[:, 4].astype(np.float64))
    keys = random_keys(rng, weights)
    keyframe = keyframe_mask(points)
    inside = (in_box(points[:, :3], config.detector_range[:3], config.detector_range[3:])
              if config.detector_range else None)

    if config.distance_bands:
        bands, quotas = band_quotas(points)
        groups = [(np.flatnonzero(bands == b), q) for b, q in enumerate(quotas) if q]
    else:
        groups = [(np.arange(n), budget(n))]

    chosen = []
    for rows, quota in groups:
        # np.lexsort sorts by the last column first, so tiers are appended from least to most important.
        columns = [-keys[rows]]
        if config.voxel_m:
            rep = voxel_representatives(points[rows, :3], keys[rows], config.voxel_m, config.voxel_origin,
                                        preferred=keyframe[rows] if config.keyframe_reps else None,
                                        eligible=None if inside is None else inside[rows])
            tiers = [~keyframe[rows]] if config.keyframe_first else []
            tiers = tiers + [~rep] if config.coverage_first else [~rep] + tiers
            columns += tiers
        elif config.keyframe_first:
            columns.append(~keyframe[rows])
        if config.recent_sweeps:
            columns.append(points[rows, 4])
        if inside is not None:
            columns.append(~inside[rows])
        if priority is not None:
            columns.append(~priority[rows])
        chosen.append(rows[np.lexsort(columns)[:quota]])
    return np.sort(np.concatenate(chosen))
