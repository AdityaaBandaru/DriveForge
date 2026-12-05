"""Faster equivalents of the keyframe-first + voxel selector in sampling.py.

The reference ranks every row with two np.lexsort calls: one by (voxel, key)
to find each voxel's representative, and one by (keyframe, representative,
key) to order the whole cloud. Only the representative of each voxel and the
first budget rows of the final order are ever used, so both full sorts can be
replaced without changing which rows are returned:

* representatives: group rows by voxel id with a single integer sort, take
  the maximum key per voxel with a segmented reduction, and break exact key
  ties by the smallest row index, which is what the stable lexsort does;
* final order: the lexsort tiers (keyframe and representative, keyframe only,
  representative only, the rest) are filled in order, and only the tier that
  crosses the budget needs a partial selection by key (np.partition), again
  with ties broken by row index.

Random keys come from the same NumPy generator calls as the reference, so the
same seed selects the same rows. select_points_fast falls back to the
reference for configurations it does not cover. The CUDA variant applies the
same rules with PyTorch and is checked against the reference row for row.
"""
import time

import numpy as np

from .contracts import budget, check_cloud
from .sampling import keyframe_mask, random_keys, select_points


def supported(config):
    """Configurations whose ranking is keyframe tier, voxel tier, key."""
    return (config.voxel_m is not None and not config.distance_bands and not config.recent_sweeps
            and not config.coverage_first and not config.keyframe_reps
            and config.detector_range is None and not config.oracle)


def seeded_keys(points, config, seed):
    """The reference's random keys, bit for bit; without time decay every weight is exactly 1."""
    rng = np.random.default_rng(seed)
    if config.time_decay == 0:
        return np.log(rng.random(len(points)))
    return random_keys(rng, np.exp(-config.time_decay * points[:, 4].astype(np.float64)))


def compact_voxel_ids(xyz, voxel_m, origin):
    """Injective voxel ids from the same float32 cell arithmetic as voxels.voxel_ids.

    Works one contiguous column at a time; the ids only have to separate voxels,
    so they need not equal the reference ids.
    """
    size = np.broadcast_to(np.float32(voxel_m), 3)
    shift = np.broadcast_to(np.float32(origin), 3)
    cells = []
    for axis in range(3):
        c = xyz[:, axis] - shift[axis]
        c /= size[axis]
        cells.append(np.floor(c, out=c))
    low = [c.min() for c in cells]
    span = [int(c.max() - lo) + 1 for c, lo in zip(cells, low)]
    if max(abs(float(c.min())) + abs(float(c.max())) for c in cells) >= 2**24:
        # float32 stops representing every integer cell index here; use the reference ids.
        from .voxels import voxel_ids
        return voxel_ids(xyz, voxel_m, origin)
    dtype = np.int32 if span[0] * span[1] * span[2] < 2**31 else np.int64
    ids = (cells[0] - low[0]).astype(dtype)
    for c, lo, s in zip(cells[1:], low[1:], span[1:]):
        ids *= s
        ids += (c - lo).astype(dtype)
    return ids


def representatives(voxel, keys):
    """One row per voxel: the highest key, and on equal keys the lowest row index."""
    n = len(voxel)
    bits = max(n - 1, 1).bit_length()
    if int(voxel.max()) < 2 ** (62 - bits):
        # Sorting (voxel, row) packed into one int64 is a stable argsort by voxel, but much faster.
        packed = np.sort((voxel.astype(np.int64) << bits) | np.arange(n))
        order, sorted_voxel = packed & ((1 << bits) - 1), packed >> bits
    else:
        order = np.argsort(voxel, kind="stable")
        sorted_voxel = voxel[order]
    boundary = np.empty(n, dtype=bool)
    boundary[0] = True
    np.not_equal(sorted_voxel[1:], sorted_voxel[:-1], out=boundary[1:])
    starts = np.flatnonzero(boundary)
    sorted_keys = keys[order]
    best = np.maximum.reduceat(sorted_keys, starts)
    hits = np.flatnonzero(sorted_keys == np.repeat(best, np.diff(starts, append=n)))
    # Rows keep index order inside a voxel, so the first hit of each voxel has the lowest index.
    voxel_of_hit = np.searchsorted(starts, hits, side="right")
    first = np.empty(len(hits), dtype=bool)
    first[0] = True
    np.not_equal(voxel_of_hit[1:], voxel_of_hit[:-1], out=first[1:])
    rep = np.zeros(n, dtype=bool)
    rep[order[hits[first]]] = True
    return rep


def top_by_key(rows, keys, m):
    """The m rows with the largest keys; equal keys go to the lower row index."""
    if m >= len(rows):
        return rows
    if m == 0:
        return rows[:0]
    k = keys[rows]
    cut = np.partition(k, len(k) - m)[len(k) - m]
    above = rows[k > cut]
    ties = rows[k == cut]   # rows is increasing, so this keeps index order
    return np.concatenate([above, ties[:m - len(above)]])


def fill_tiers(tiers, keys, quota):
    """Take whole tiers in priority order and a key-ranked part of the tier that crosses the quota."""
    chosen = []
    for rows in tiers:
        take = top_by_key(rows, keys, quota)
        chosen.append(take)
        quota -= len(take)
        if quota == 0:
            break
    return np.sort(np.concatenate(chosen)) if chosen else np.empty(0, dtype=np.int64)


def select_points_fast(points, config, seed):
    if not supported(config):
        return select_points(points, config, seed)
    check_cloud(points)
    n = len(points)
    quota = budget(n)
    if quota == 0:
        return np.empty(0, dtype=np.int64)
    # Same generator calls as sampling.select_points, so the keys are bit-identical.
    keys = seeded_keys(points, config, seed)
    rep = representatives(compact_voxel_ids(points[:, :3], config.voxel_m, config.voxel_origin), keys)
    if config.keyframe_first:
        key = keyframe_mask(points)
        tiers = [key & rep, key & ~rep, ~key & rep, ~key & ~rep]
    else:
        tiers = [rep, ~rep]
    return fill_tiers([np.flatnonzero(t) for t in tiers], keys, quota)


class TorchSelector:
    """The same selection on a PyTorch device, from a host cloud to host indices.

    Keys are still drawn on the host with NumPy, because the seeded generator
    defines the reference selection; they travel to the device with the
    coordinates. Each lexsort of the reference becomes two stable sorts (key,
    then the tier or voxel column), which is exactly lexsort's order including
    ties. Pinned host buffers are reused between frames, and the only
    synchronisation is the final copy of the indices back to the host.
    """

    def __init__(self, device="cuda"):
        import torch
        self.torch = torch
        self.device = torch.device(device)
        self.pin = self.device.type == "cuda"
        self.capacity = 0

    def _buffers(self, n):
        torch = self.torch
        if n > self.capacity:
            self.capacity = int(n * 1.25)
            self.host_points = torch.empty((self.capacity, 4), dtype=torch.float32, pin_memory=self.pin)
            self.host_keys = torch.empty(self.capacity, dtype=torch.float64, pin_memory=self.pin)
        return self.host_points[:n], self.host_keys[:n]

    def __call__(self, points, config, seed, timings=None):
        if not supported(config):
            raise ValueError(f"{config.name} is not covered by the device selector")
        check_cloud(points)
        n = len(points)
        quota = budget(n)
        if quota == 0:
            return np.empty(0, dtype=np.int64)
        torch = self.torch
        began = time.perf_counter()
        keys = seeded_keys(points, config, seed)
        host_points, host_keys = self._buffers(n)
        staged = host_points.numpy()
        staged[:, :3] = points[:, :3]
        staged[:, 3] = points[:, 4]
        host_keys.numpy()[:] = keys
        if timings is not None:
            self.host_prep_ms = (time.perf_counter() - began) * 1e3
            self.start_event = self._event()
        cloud = host_points.to(self.device, non_blocking=True)
        key = host_keys.to(self.device, non_blocking=True)
        if timings is not None:
            timings.append(("host_to_device", self._event()))

        size = torch.as_tensor(np.broadcast_to(np.float32(config.voxel_m), 3).copy(), device=self.device)
        shift = torch.as_tensor(np.broadcast_to(np.float32(config.voxel_origin), 3).copy(), device=self.device)
        cells = torch.floor((cloud[:, :3] - shift) / size).to(torch.int64)
        cells -= cells.amin(dim=0)
        span = cells.amax(dim=0) + 1
        voxel = (cells[:, 0] * span[1] + cells[:, 1]) * span[2] + cells[:, 2]

        by_key = torch.sort(-key, stable=True).indices
        by_voxel = by_key[torch.sort(voxel[by_key], stable=True).indices]
        sorted_voxel = voxel[by_voxel]
        first = torch.ones(n, dtype=torch.bool, device=self.device)
        first[1:] = sorted_voxel[1:] != sorted_voxel[:-1]
        # by_voxel is a permutation, so this scatter needs no host synchronisation.
        rep = torch.empty_like(first)
        rep[by_voxel] = first

        tier = (~rep).to(torch.int8)
        if config.keyframe_first:
            tier += 2 * (cloud[:, 3] != 0).to(torch.int8)
        ranked = by_key[torch.sort(tier[by_key], stable=True).indices]
        chosen = torch.sort(ranked[:quota]).values
        if timings is not None:
            timings.append(("select", self._event()))
        out = chosen.cpu().numpy()
        if timings is not None:
            timings.append(("device_to_host", self._event()))
        return out

    def _event(self):
        if self.device.type != "cuda":
            return None
        event = self.torch.cuda.Event(enable_timing=True)
        event.record()
        return event
