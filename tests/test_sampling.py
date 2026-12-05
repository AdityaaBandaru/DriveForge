"""Synthetic checks for the temporal and spatial selectors. Run with pytest from the project root."""
import hashlib

import numpy as np
import pytest

from driveforge.contracts import budget, random_indices, select_rows
from driveforge.hybrid import band_quotas
from driveforge.sampling import SamplerConfig, keyframe_mask, select_points
from driveforge.study import SINGLE_COMPONENT, ablation_configs

CONFIGS = list(SINGLE_COMPONENT) + ablation_configs(
    SamplerConfig("t", time_decay=5.0), SamplerConfig("v", voxel_m=1.0))[1:] + ablation_configs(
    SamplerConfig("k", keyframe_first=True), SamplerConfig("v", voxel_m=0.5))[1:]
IDS = [f"{i}-{c.name}" for i, c in enumerate(CONFIGS)]


def synthetic_cloud(n, seed=0, sweeps=10):
    """Ten merged sweeps with nuScenes-like ranges; sweep 0 has zero time lag."""
    rng = np.random.default_rng(seed)
    radius = rng.gamma(2.0, 10.0, n)
    angle = rng.uniform(0, 2 * np.pi, n)
    sweep = np.sort(rng.integers(0, sweeps, n))
    return np.column_stack([radius * np.cos(angle), radius * np.sin(angle), rng.normal(-1, 1, n),
                            rng.uniform(0, 255, n), sweep * 0.05]).astype(np.float32)


@pytest.mark.parametrize("config", CONFIGS, ids=IDS)
@pytest.mark.parametrize("n", [0, 1, 2, 3, 7, 101, 20000])
def test_exact_budget_unique_sorted_in_bounds(config, n):
    points = synthetic_cloud(n)
    idx = select_points(points, config, seed=42)
    assert len(idx) == budget(n)
    # The project's own validator rejects duplicates, unsorted rows and bad bounds.
    kept = select_rows(points, idx, budget(n))
    assert kept.shape == (budget(n), 5) and kept.dtype == np.float32


@pytest.mark.parametrize("config", CONFIGS, ids=IDS)
def test_seeded_determinism(config):
    points = synthetic_cloud(5000)
    digest = lambda seed: hashlib.sha256(select_points(points, config, seed).tobytes()).hexdigest()
    assert digest(42) == digest(42)
    assert digest(42) != digest(43)


@pytest.mark.parametrize("config", CONFIGS, ids=IDS)
def test_features_unchanged_and_rows_from_input(config):
    points = synthetic_cloud(4000)
    before = hashlib.sha256(points.tobytes()).hexdigest()
    idx = select_points(points, config, seed=7)
    assert hashlib.sha256(points.tobytes()).hexdigest() == before
    rows = {r.tobytes() for r in points}
    assert all(r.tobytes() in rows for r in points[idx])


def test_uniform_is_project_random_baseline():
    points = synthetic_cloud(3001)
    for seed in (42, 46):
        assert np.array_equal(select_points(points, SamplerConfig("u"), seed), random_indices(3001, seed))


def test_keyframe_first_fills_with_older_sweeps():
    points = synthetic_cloud(20000)
    current = keyframe_mask(points)
    assert current.sum() < budget(len(points))
    idx = select_points(points, SamplerConfig("k", keyframe_first=True), 42)
    assert current[idx].sum() == current.sum()


def test_keyframe_first_samples_inside_large_keyframe():
    points = synthetic_cloud(20000, sweeps=2)
    current = keyframe_mask(points)
    assert current.sum() > budget(len(points))
    a = select_points(points, SamplerConfig("k", keyframe_first=True), 42)
    b = select_points(points, SamplerConfig("k", keyframe_first=True), 43)
    assert current[a].all() and current[b].all() and not np.array_equal(a, b)


def test_time_decay_prefers_recent_sweeps():
    points = synthetic_cloud(20000)
    mean_lag = [points[select_points(points, SamplerConfig("t", time_decay=lam), 42), 4].mean()
                for lam in (0.0, 2.0, 10.0)]
    assert mean_lag[0] > mean_lag[1] > mean_lag[2] > 0


def test_voxel_coverage_beats_uniform():
    points = synthetic_cloud(20000)
    occupied = lambda idx: len(np.unique(np.floor(points[idx, :3]).astype(int), axis=0))
    uniform = select_points(points, SamplerConfig("u"), 42)
    voxel = select_points(points, SamplerConfig("v", voxel_m=1.0), 42)
    assert occupied(voxel) > occupied(uniform)


def test_sparse_voxels_more_cells_than_budget():
    points = np.zeros((40, 5), np.float32)
    points[:, 0] = np.arange(40) * 5.0  # every point in its own voxel
    idx = select_points(points, SamplerConfig("v", voxel_m=1.0), 1)
    assert len(idx) == budget(40) == len(np.unique(idx))


def test_distance_quotas_match_hybrid_convention():
    points = synthetic_cloud(20000)
    bands, quotas = band_quotas(points)
    idx = select_points(points, SamplerConfig("d", distance_bands=True), 42)
    np.testing.assert_array_equal(np.bincount(bands[idx], minlength=3), quotas)


def test_combined_respects_every_component():
    points = synthetic_cloud(20000, sweeps=2)
    config = SamplerConfig("kvd", keyframe_first=True, voxel_m=1.0, distance_bands=True)
    bands, quotas = band_quotas(points)
    idx = select_points(points, config, 42)
    np.testing.assert_array_equal(np.bincount(bands[idx], minlength=3), quotas)
    assert len(idx) == budget(len(points))
