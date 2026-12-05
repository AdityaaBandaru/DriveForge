"""The fast selectors must return exactly the rows of sampling.select_points. Run with pytest."""
import hashlib

import numpy as np
import pytest

from driveforge.contracts import budget, select_rows
from driveforge.fast_sampling import (TorchSelector, compact_voxel_ids, fill_tiers, representatives,
                                      select_points_fast, supported)
from driveforge.headroom import CONFIGS
from driveforge.sampling import SamplerConfig, keyframe_mask, select_points, voxel_representatives
from driveforge.voxels import voxel_ids

FAST = [c for c in CONFIGS if supported(c)] + [
    SamplerConfig("voxel only", voxel_m=0.5),
    SamplerConfig("decay + voxel", keyframe_first=True, time_decay=5.0, voxel_m=1.0),
    SamplerConfig("anisotropic", keyframe_first=True, voxel_m=(0.3, 0.3, 0.5), voxel_origin=(-54.0, -54.0, -5.0)),
]
IDS = [c.name for c in FAST]


def synthetic_cloud(n, seed=0, sweeps=10, keyframe_share=0.15):
    """Merged sweeps with nuScenes-like ranges; the current sweep is the zero-lag prefix."""
    rng = np.random.default_rng(seed)
    radius = rng.gamma(2.0, 10.0, n)
    angle = rng.uniform(0, 2 * np.pi, n)
    sweep = np.r_[np.zeros(int(n * keyframe_share), int),
                  np.sort(rng.integers(1, sweeps, n - int(n * keyframe_share)))]
    return np.column_stack([radius * np.cos(angle), radius * np.sin(angle), rng.normal(-1, 1, n),
                            rng.uniform(0, 255, n), sweep * 0.05]).astype(np.float32)


def dense_cloud(n, seed=0):
    """Many points per 0.25 m voxel, duplicate rows and points on voxel boundaries."""
    points = synthetic_cloud(n, seed)
    points[:, :3] = np.round(points[:, :3] / 4, 1).astype(np.float32)
    if n:
        points[n // 3: n // 3 + 50] = points[n // 3]
    return points


def digest(idx):
    # Same checksum as the saved selection.json files: int32 row indices.
    return hashlib.sha256(np.asarray(idx, dtype=np.int32).tobytes()).hexdigest()


@pytest.mark.parametrize("config", FAST, ids=IDS)
@pytest.mark.parametrize("n", [0, 1, 2, 3, 4, 7, 101, 5000, 60000])
@pytest.mark.parametrize("make", [synthetic_cloud, dense_cloud])
def test_cpu_matches_reference(config, n, make):
    points = make(n, seed=n)
    for seed in (42, 43):
        assert digest(select_points_fast(points, config, seed)) == digest(select_points(points, config, seed))


@pytest.mark.parametrize("config", FAST, ids=IDS)
def test_contract(config):
    points = synthetic_cloud(20001)
    before = points.copy()
    idx = select_points_fast(points, config, 42)
    kept = select_rows(points, idx, budget(len(points)))    # unique, sorted, in bounds, exact count
    assert np.array_equal(points, before) and np.array_equal(kept, points[idx]) and kept.shape[1] == 5
    assert digest(select_points_fast(points, config, 42)) == digest(idx)
    assert digest(select_points_fast(points, config, 43)) != digest(idx)


def test_keyframe_priority():
    points = synthetic_cloud(40000)
    config = SamplerConfig("T+V", keyframe_first=True, voxel_m=0.25)
    idx = select_points_fast(points, config, 42)
    assert keyframe_mask(points)[idx].sum() == keyframe_mask(points).sum()


def test_tie_breaking_matches_lexsort():
    # Quantised keys force many exact ties inside voxels and at the budget cut.
    rng = np.random.default_rng(0)
    points = dense_cloud(30000)
    keys = -rng.integers(0, 20, len(points)).astype(np.float64)
    keyframe = keyframe_mask(points)
    voxel = compact_voxel_ids(points[:, :3], 0.25, (-54.0, -54.0, -5.0))
    rep = representatives(voxel, keys)
    assert np.array_equal(rep, voxel_representatives(points[:, :3], keys, 0.25, (-54.0, -54.0, -5.0)))
    tiers = [keyframe & rep, keyframe & ~rep, ~keyframe & rep, ~keyframe & ~rep]
    for quota in (1, 1000, int(keyframe.sum()), budget(len(points)), len(points)):
        expected = np.sort(np.lexsort([-keys, ~rep, ~keyframe])[:quota])
        assert np.array_equal(fill_tiers([np.flatnonzero(t) for t in tiers], keys, quota), expected)


def test_compact_ids_group_like_reference():
    points = dense_cloud(20000)
    a = compact_voxel_ids(points[:, :3], 0.25, (-54.0, -54.0, -5.0))
    b = voxel_ids(points[:, :3], 0.25, (-54.0, -54.0, -5.0))
    # Same partition of rows into voxels.
    _, ia = np.unique(a, return_inverse=True)
    _, ib = np.unique(b, return_inverse=True)
    pairs = np.unique(np.stack([ia, ib]), axis=1)
    assert pairs.shape[1] == ia.max() + 1 == ib.max() + 1


def test_unsupported_configs_fall_back():
    points = synthetic_cloud(3000)
    for config in CONFIGS:
        if not config.oracle:
            assert np.array_equal(select_points_fast(points, config, 42), select_points(points, config, 42))


try:
    import torch
    DEVICES = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])
except ImportError:
    DEVICES = []


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("config", FAST, ids=IDS)
@pytest.mark.parametrize("n", [0, 1, 3, 7, 101, 60000])
def test_torch_matches_reference(device, config, n):
    select = TorchSelector(device)
    for make in (synthetic_cloud, dense_cloud):
        points = make(n, seed=n)
        for seed in (42, 43):
            assert digest(select(points, config, seed)) == digest(select_points(points, config, seed))
