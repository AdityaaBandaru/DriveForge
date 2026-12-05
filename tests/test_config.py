"""The YAML configurations must equal the definitions that produced the saved results."""
import numpy as np
import pytest

from driveforge import headroom, study
from driveforge.config import (DEFAULT_CONFIG, DEFAULT_SEED, default_selector, evaluation_protocols,
                               reduce_cloud, sampler_configs)
from driveforge.contracts import budget
from driveforge.evaluation import THRESHOLDS
from driveforge.fast_sampling import supported
from driveforge.metrics import pilot_metrics
from driveforge.sampling import SamplerConfig, select_points
from driveforge.voxels import DETECTOR

# Literal copies of the hard-coded definitions in bundle 8fa9ca19 (study.py, headroom.py, latency.py).
DET_ORIGIN = (-54.0, -54.0, -5.0)
HISTORIC_SINGLE_COMPONENT = (
    SamplerConfig("uniform"),
    SamplerConfig("keyframe_first", keyframe_first=True),
    SamplerConfig("time_l2", time_decay=2.0),
    SamplerConfig("time_l5", time_decay=5.0),
    SamplerConfig("time_l10", time_decay=10.0),
    SamplerConfig("voxel_0.5m", voxel_m=0.5),
    SamplerConfig("voxel_1m", voxel_m=1.0),
    SamplerConfig("voxel_2m", voxel_m=2.0),
    SamplerConfig("distance", distance_bands=True),
)
HISTORIC_HEADROOM = (
    SamplerConfig("uniform"),
    SamplerConfig("T+V 0.5m", keyframe_first=True, voxel_m=0.5),
    SamplerConfig("T+V 0.25m", keyframe_first=True, voxel_m=0.25, voxel_origin=DET_ORIGIN),
    SamplerConfig("T+V 0.15m", keyframe_first=True, voxel_m=0.15, voxel_origin=DET_ORIGIN),
    SamplerConfig("T+V detector grid", keyframe_first=True, voxel_m=(0.075, 0.075, 0.2), voxel_origin=DET_ORIGIN),
    SamplerConfig("detector-voxel coverage", keyframe_first=True, voxel_m=(0.075, 0.075, 0.2),
                  voxel_origin=DET_ORIGIN, coverage_first=True, keyframe_reps=True,
                  detector_range=(-54.0, -54.0, -5.0, 54.0, 54.0, 3.0)),
    SamplerConfig("recent sweeps", recent_sweeps=True),
    SamplerConfig("oracle GT+1m", keyframe_first=True, voxel_m=0.5, oracle=True),
)
HISTORIC_DEFAULT = SamplerConfig("T+V 0.25m", keyframe_first=True, voxel_m=0.25, voxel_origin=DET_ORIGIN)


def test_experiment_configs_unchanged():
    assert study.SINGLE_COMPONENT == HISTORIC_SINGLE_COMPONENT
    assert headroom.CONFIGS == HISTORIC_HEADROOM
    for loaded, historic in zip(headroom.CONFIGS, HISTORIC_HEADROOM):
        assert vars(loaded) == vars(historic)
        assert all(type(getattr(loaded, k)) is type(getattr(historic, k)) for k in vars(historic))


def test_default_is_stage11_tv025():
    assert DEFAULT_CONFIG == HISTORIC_DEFAULT and DEFAULT_SEED == 42
    assert DEFAULT_CONFIG in headroom.CONFIGS and supported(DEFAULT_CONFIG)
    assert DEFAULT_CONFIG.voxel_origin == tuple(DETECTOR.range[:3])


def test_unknown_experiment():
    with pytest.raises(KeyError):
        sampler_configs("missing")


def test_evaluation_protocols_match_code():
    protocols = evaluation_protocols()
    assert tuple(protocols["protocols"]["pilot"]["seeds"]) == study.SEEDS
    assert tuple(protocols["protocols"]["headroom_heldout"]["seeds"]) == headroom.SEEDS
    assert tuple(protocols["nuscenes_style_ap"]["distance_thresholds_m"]) == THRESHOLDS
    pilot = protocols["pilot_matching"]
    defaults = pilot_metrics.__defaults__
    assert (pilot["score_threshold"], pilot["match_distance_m"]) == defaults


def test_default_selector_cpu_and_reduce_cloud():
    rng = np.random.default_rng(0)
    points = np.column_stack([rng.normal(0, 20, (5000, 3)), rng.uniform(0, 255, 5000),
                              np.repeat(np.arange(10) * 0.05, 500)]).astype(np.float32)
    select = default_selector("cpu")
    idx = select(points)
    assert np.array_equal(idx, select_points(points, DEFAULT_CONFIG, 42))
    reduced = reduce_cloud(points, select=select)
    assert reduced.shape == (budget(len(points)), 5) and np.array_equal(reduced, points[idx])
