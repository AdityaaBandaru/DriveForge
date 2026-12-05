"""Synthetic checks for the detector-aligned study. Run with pytest from the project root."""
import hashlib

import numpy as np
import pytest

from driveforge.contracts import budget, select_rows
from driveforge.evaluation import average_precision, fp_types, match_frame, precision_recall
from driveforge.headroom import CONFIGS
from driveforge.metrics import pilot_metrics
from driveforge.sampling import SamplerConfig, keyframe_mask, select_points
from driveforge.voxels import VoxelGrid, hard_voxelize, in_range, voxel_ids

from test_sampling import synthetic_cloud

DEPLOYABLE = [c for c in CONFIGS if not c.oracle]
ORACLE = next(c for c in CONFIGS if c.oracle)


def reference_voxelize(points, grid):
    """Row-by-row hard voxelization, written the way mmcv describes it."""
    lo, size = np.float32(grid.range[:3]), np.float32(grid.voxel)
    slots, order = {}, []
    for p in points:
        if not ((p[:3] > lo) & (p[:3] < np.float32(grid.range[3:]))).all():
            continue
        cell = tuple(np.floor((p[:3] - lo) / size).astype(int))
        if any(c < 0 or c >= s for c, s in zip(cell, grid.shape)):
            continue
        if cell not in slots:
            if len(order) == grid.max_voxels:
                continue
            slots[cell] = []
            order.append(cell)
        if len(slots[cell]) < grid.max_points:
            slots[cell].append(p)
    return order, [len(slots[c]) for c in order], [np.mean(slots[c], axis=0) for c in order]


@pytest.mark.parametrize("caps", [(3, 50), (10, 10**6), (1, 7)])
def test_hard_voxelize_matches_row_by_row_reference(caps):
    grid = VoxelGrid(voxel=(0.5, 0.5, 0.4), range=(-4.0, -4.0, -2.0, 4.0, 4.0, 1.0),
                     max_points=caps[0], max_voxels=caps[1])
    rng = np.random.default_rng(1)
    points = np.column_stack([rng.uniform(-5, 5, (3000, 3)), rng.uniform(0, 1, (3000, 2))]).astype(np.float32)
    points[:200, :3] = np.round(points[:200, :3] * 2) / 2  # rows exactly on voxel faces
    order, counts, means = reference_voxelize(points, grid)
    result = hard_voxelize(points, grid)
    nx, ny, nz = grid.shape
    assert [((i // nz) // ny, (i // nz) % ny, i % nz) for i in result.ids] == order
    assert result.counts.tolist() == counts
    np.testing.assert_allclose(result.means, np.array(means), rtol=1e-5, atol=1e-6)
    assert result.point_cap_points + result.voxel_cap_points + sum(counts) == result.in_range


@pytest.mark.parametrize("config", DEPLOYABLE, ids=[c.name for c in DEPLOYABLE])
@pytest.mark.parametrize("n", [0, 1, 2, 3, 101, 20000])
def test_new_selectors_keep_exact_budget(config, n):
    points = synthetic_cloud(n)
    idx = select_points(points, config, seed=42)
    assert select_rows(points, idx, budget(n)).shape == (budget(n), 5)


@pytest.mark.parametrize("config", DEPLOYABLE[1:], ids=[c.name for c in DEPLOYABLE[1:]])
def test_new_selectors_are_seeded(config):
    points = synthetic_cloud(6000)
    digest = lambda seed: hashlib.sha256(select_points(points, config, seed).tobytes()).hexdigest()
    assert digest(42) == digest(42) and digest(42) != digest(43)


def test_ground_truth_mask_only_reaches_the_oracle():
    points = synthetic_cloud(2000)
    mask = np.zeros(len(points), dtype=bool)
    for config in DEPLOYABLE:
        with pytest.raises(ValueError):
            select_points(points, config, 42, priority=mask)
    with pytest.raises(ValueError):
        select_points(points, ORACLE, 42)


@pytest.mark.parametrize("share", [0.05, 0.6])
def test_oracle_keeps_foreground_first(share):
    points = synthetic_cloud(8000)
    mask = np.random.default_rng(3).random(len(points)) < share
    kept = np.zeros(len(points), dtype=bool)
    kept[select_points(points, ORACLE, 42, priority=mask)] = True
    if mask.sum() <= budget(len(points)):
        assert kept[mask].all()
    else:
        assert mask[kept].all()
        # Inside an over-full foreground the T+V order applies: keyframe rows first.
        assert (mask & keyframe_mask(points)).sum() <= budget(len(points))
        assert kept[mask & keyframe_mask(points)].all()


def test_recent_sweeps_keep_whole_newest_sweeps():
    points = synthetic_cloud(9000)
    config = next(c for c in CONFIGS if c.recent_sweeps)
    idx = select_points(points, config, 42)
    lag = points[:, 4]
    cutoff = lag[idx].max()
    assert (np.isin(np.flatnonzero(lag < cutoff), idx)).all()
    assert not np.isin(np.flatnonzero(lag > cutoff), idx).any()


def test_detector_coverage_reaches_every_in_range_voxel_when_it_can():
    config = next(c for c in CONFIGS if c.coverage_first)
    rng = np.random.default_rng(5)
    # Few occupied detector voxels, so the budget can cover all of them.
    base = rng.uniform(-50, 50, (300, 3)).astype(np.float32)
    base[:, 2] = rng.uniform(-3, 1, 300)
    xyz = np.repeat(base, 40, axis=0) + rng.normal(0, 0.005, (12000, 3)).astype(np.float32)
    points = np.column_stack([xyz, rng.uniform(0, 1, 12000), np.repeat(np.arange(10), 1200) * 0.05])
    points = points.astype(np.float32)
    idx = select_points(points, config, 42)
    grid = VoxelGrid()
    inside = in_range(points, grid)
    ids = voxel_ids(points[:, :3], grid.voxel, grid.origin, grid.shape)
    wanted = np.unique(ids[inside & (ids >= 0)])
    assert np.isin(wanted, ids[idx]).all()


def test_t_v_half_metre_is_the_earlier_study_selector():
    points = synthetic_cloud(7000)
    earlier = SamplerConfig("T+V", keyframe_first=True, voxel_m=0.5)
    t_v = next(c for c in CONFIGS if c.name == "T+V 0.5m")
    assert np.array_equal(select_points(points, earlier, 44), select_points(points, t_v, 44))


def random_scene(rng, n_gt=30, n_pred=60):
    labels = np.array(["car", "pedestrian"], dtype=object)
    g_label, g_xy = labels[rng.integers(0, 2, n_gt)], rng.uniform(-40, 40, (n_gt, 2))
    p_label = labels[rng.integers(0, 2, n_pred)]
    p_xy = np.concatenate([g_xy[rng.integers(0, n_gt, n_pred // 2)] + rng.normal(0, 1.2, (n_pred // 2, 2)),
                           rng.uniform(-40, 40, (n_pred - n_pred // 2, 2))])
    return p_label, rng.random(n_pred), p_xy, g_label, g_xy


@pytest.mark.parametrize("seed", range(5))
def test_matcher_reproduces_pilot_counts(seed):
    rng = np.random.default_rng(seed)
    p_label, p_score, p_xy, g_label, g_xy = random_scene(rng)
    preds = [dict(sample_token="t", translation=[*xy, 0.0], detection_name=l, detection_score=s)
             for l, s, xy in zip(p_label, p_score, p_xy)]
    gt = [dict(label=l, xy=xy, distance=10.0) for l, xy in zip(g_label, g_xy)]
    pilot = pilot_metrics({"t": preds}, {"t": gt})["overall"]
    match = match_frame(p_label, p_score, p_xy, g_label, g_xy, 2.0)
    kept = p_score >= 0.30
    assert pilot["tp"] == (match[kept] >= 0).sum() and pilot["fp"] == (match[kept] < 0).sum()


def test_average_precision_edge_cases():
    assert average_precision(precision_recall(np.array([0.9]), np.array([True]), 1)[0]) == pytest.approx(1.0)
    assert average_precision(precision_recall(np.array([0.9]), np.array([False]), 1)[0]) == 0.0
    # Half the boxes found with perfect precision: precision is 1 up to 50% recall, then 0.
    ap = average_precision(precision_recall(np.array([0.9, 0.8]), np.array([True, True]), 4)[0])
    assert ap == pytest.approx(40 / 90, abs=1e-12)  # recall bins 11-50 of the 90 scored


def test_average_precision_matches_devkit():
    devkit = pytest.importorskip("nuscenes.eval.detection.algo")
    from nuscenes.eval.common.data_classes import EvalBoxes
    from nuscenes.eval.common.utils import center_distance
    from nuscenes.eval.detection.data_classes import DetectionBox
    rng = np.random.default_rng(11)
    gts, preds = EvalBoxes(), EvalBoxes()
    ours = {d: ([], []) for d in (0.5, 1.0, 2.0, 4.0)}
    npos = 0
    for f in range(6):
        p_label, p_score, p_xy, g_label, g_xy = random_scene(rng)
        token = f"s{f}"
        gts.add_boxes(token, [DetectionBox(sample_token=token, translation=(*xy, 0.0), size=(1, 1, 1),
                                           detection_name=l) for l, xy in zip(g_label, g_xy)])
        preds.add_boxes(token, [DetectionBox(sample_token=token, translation=(*xy, 0.0), size=(1, 1, 1),
                                             detection_name=l, detection_score=float(s))
                                for l, s, xy in zip(p_label, p_score, p_xy)])
        car = p_label == "car"
        npos += int((g_label == "car").sum())
        for d in ours:
            m = match_frame(p_label, p_score, p_xy, g_label, g_xy, d)
            ours[d][0].append(p_score[car])
            ours[d][1].append(m[car] >= 0)
    for d, (scores, tp) in ours.items():
        expected = devkit.calc_ap(devkit.accumulate(gts, preds, "car", center_distance, d), 0.1, 0.1)
        got = average_precision(precision_recall(np.concatenate(scores), np.concatenate(tp), npos)[0])
        assert got == pytest.approx(expected, abs=1e-12)


def test_false_positive_causes():
    g_label = np.array(["car", "pedestrian"], dtype=object)
    g_xy = np.array([[0.0, 0.0], [10.0, 0.0]])
    p_label = np.array(["car", "car", "car", "car", "car"], dtype=object)
    p_xy = np.array([[0.1, 0.0], [0.5, 0.0], [3.0, 0.0], [10.2, 0.0], [30.0, 0.0]])
    tp = match_frame(p_label, np.array([0.9, 0.8, 0.7, 0.6, 0.5]), p_xy, g_label, g_xy, 2.0) >= 0
    assert fp_types(p_label, p_xy, tp, g_label, g_xy).tolist() == [
        "", "duplicate", "localization 2-4 m", "class confusion", "background"]
