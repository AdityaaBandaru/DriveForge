"""Threshold-free detection metrics for the sampling studies.

Matching follows the nuScenes detection benchmark: per class, predictions are
taken in descending score order and each one claims the nearest unmatched
ground-truth box of its class when the horizontal center distance is below the
threshold. AP integrates precision over recall at 101 points and ignores recall
below 10% and precision below 10% (min_recall = min_precision = 0.1).

These numbers use the project's ground-truth filter and a subset of frames, so
they are nuScenes-style, not the official benchmark; official mAP and NDS come
only from metrics.official with the devkit.
"""
import numpy as np
import pandas as pd

THRESHOLDS = (0.5, 1.0, 2.0, 4.0)
RANGE_BANDS = ((0.0, 20.0, "0-20m"), (20.0, 40.0, "20-40m"), (40.0, 50.0, "40-50m"))
RECALL_GRID = np.linspace(0, 1, 101)


def range_band(distance):
    edges = [b[1] for b in RANGE_BANDS[:-1]]
    return np.array([b[2] for b in RANGE_BANDS])[np.searchsorted(edges, distance, side="right")]


def match_frame(pred_label, pred_score, pred_xy, gt_label, gt_xy, threshold):
    """Greedy score-ordered matching; returns the matched ground-truth index of every prediction or -1."""
    matched = np.full(len(pred_label), -1, dtype=np.int64)
    taken = np.zeros(len(gt_label), dtype=bool)
    if len(gt_label) == 0:
        return matched
    dist = np.linalg.norm(pred_xy[:, None, :] - gt_xy[None, :, :], axis=2)
    dist[pred_label[:, None] != gt_label[None, :]] = np.inf
    for i in np.argsort(-pred_score, kind="stable"):
        row = np.where(taken, np.inf, dist[i])
        j = int(np.argmin(row))
        if row[j] < threshold:
            matched[i], taken[j] = j, True
    return matched


def frame_tables(token, preds, gt, ego_xy, thresholds=THRESHOLDS, classes=None):
    """One row per prediction and one per ground-truth box, with matches at every threshold."""
    keep = [p for p in preds if classes is None or p["detection_name"] in classes]
    index = [j for j, g in enumerate(gt) if classes is None or g["label"] in classes]
    boxes = [gt[j] for j in index]
    p_label = np.array([p["detection_name"] for p in keep], dtype=object)
    p_score = np.array([p["detection_score"] for p in keep], dtype=float)
    p_xy = np.array([p["translation"][:2] for p in keep], dtype=float).reshape(-1, 2)
    g_label = np.array([g["label"] for g in boxes], dtype=object)
    g_xy = np.array([g["xy"] for g in boxes], dtype=float).reshape(-1, 2)
    g_dist = np.array([g["distance"] for g in boxes], dtype=float)
    pred = pd.DataFrame(dict(token=token, label=p_label, score=p_score,
                             distance=np.linalg.norm(p_xy - ego_xy, axis=1)))
    truth = pd.DataFrame(dict(token=token, gt=np.array(index, dtype=np.int64), label=g_label, distance=g_dist,
                              band=range_band(g_dist) if len(boxes) else np.array([], dtype=object)))
    for d in thresholds:
        m = match_frame(p_label, p_score, p_xy, g_label, g_xy, d)
        pred[f"tp_{d:g}"] = m >= 0
        best = np.full(len(boxes), -1.0)
        best[m[m >= 0]] = p_score[m >= 0]
        truth[f"score_{d:g}"] = best  # score of the matching prediction, -1 when missed
    pred["fp_type"] = fp_types(p_label, p_xy, pred["tp_2"].to_numpy(), g_label, g_xy)
    return pred, truth


def fp_types(p_label, p_xy, tp, g_label, g_xy):
    """Explain each unmatched prediction at 2 m, checking the causes in this order."""
    kind = np.where(tp, "", "background").astype(object)
    if len(g_label) == 0:
        return kind
    dist = np.linalg.norm(p_xy[:, None, :] - g_xy[None, :, :], axis=2)
    same = p_label[:, None] == g_label[None, :]
    near_same = (np.where(same, dist, np.inf) < 2.0).any(axis=1)
    loose_same = (np.where(same, dist, np.inf) < 4.0).any(axis=1)
    near_other = (np.where(~same, dist, np.inf) < 2.0).any(axis=1)
    for mask, name in ((near_other, "class confusion"), (loose_same, "localization 2-4 m"),
                       (near_same, "duplicate")):
        kind[~tp & mask] = name  # later assignments take precedence
    return kind


def precision_recall(scores, tp, npos):
    """nuScenes accumulate(): precision on a 101-point recall grid and the matching score."""
    if npos == 0 or not np.any(tp):
        return np.zeros(101), np.zeros(101)
    order = np.argsort(-scores, kind="stable")
    hits = np.cumsum(tp[order]).astype(float)
    false = np.cumsum(~tp[order]).astype(float)
    precision = np.interp(RECALL_GRID, hits / npos, hits / (hits + false), right=0)
    confidence = np.interp(RECALL_GRID, hits / npos, scores[order], right=0)
    return precision, confidence


def average_precision(precision, min_recall=0.1, min_precision=0.1):
    """nuScenes calc_ap()."""
    clipped = np.clip(precision[round(100 * min_recall) + 1:] - min_precision, 0, None)
    return float(np.mean(clipped)) / (1.0 - min_precision)


def ap_table(pred, truth, keys, thresholds=THRESHOLDS):
    """AP for every group in keys (for example method, seed, label) and distance threshold."""
    npos = truth.groupby(keys, sort=False).size()
    rows = []
    for key, count in npos.items():
        key = key if isinstance(key, tuple) else (key,)
        sel = pred
        for k, v in zip(keys, key):
            sel = sel[sel[k] == v]
        for d in thresholds:
            precision, _ = precision_recall(sel.score.to_numpy(), sel[f"tp_{d:g}"].to_numpy(), count)
            rows.append(dict(zip(keys, key), threshold=d, gt=int(count), ap=average_precision(precision)))
    return pd.DataFrame(rows)


def pr_curve(pred, npos, threshold=2.0):
    precision, confidence = precision_recall(pred.score.to_numpy(), pred[f"tp_{threshold:g}"].to_numpy(), npos)
    return pd.DataFrame(dict(recall=RECALL_GRID, precision=precision, score=confidence))


def bootstrap_ap_difference(pred_a, pred_b, truth, frames_by_scene, threshold=2.0, draws=1000,
                            block=5, seed=0):
    """Seed-averaged AP(a) - AP(b) with a moving-block bootstrap over frames inside each scene.

    pred_a and pred_b hold one class and may hold several seeds (column seed).
    Consecutive keyframes 0.5 s apart are strongly correlated, so frames are
    resampled in contiguous blocks and the scenes themselves are kept fixed.
    """
    rng = np.random.default_rng(seed)
    col = f"tp_{threshold:g}"
    gt_count = truth.groupby("token").size().to_dict()
    empty = (np.zeros(0), np.zeros(0, dtype=bool))

    def frames(pred):
        return [{t: (g.score.to_numpy(), g[col].to_numpy().astype(bool)) for t, g in run.groupby("token")}
                for _, run in pred.groupby("seed", dropna=False)]

    runs = dict(a=frames(pred_a), b=frames(pred_b))

    def ap(name, tokens):
        npos = sum(gt_count.get(t, 0) for t in tokens)
        values = []
        for run in runs[name]:
            parts = [run.get(t, empty) for t in tokens]
            scores = np.concatenate([p[0] for p in parts])
            tp = np.concatenate([p[1] for p in parts])
            values.append(average_precision(precision_recall(scores, tp, npos)[0]))
        return float(np.mean(values))

    every = [t for tokens in frames_by_scene.values() for t in tokens]
    estimate = ap("a", every) - ap("b", every)
    samples = []
    for _ in range(draws):
        tokens = []
        for frames_in_scene in frames_by_scene.values():
            n = len(frames_in_scene)
            starts = rng.integers(0, max(n - block + 1, 1), size=int(np.ceil(n / block)))
            tokens += [frames_in_scene[s + i] for s in starts for i in range(min(block, n))][:n]
        samples.append(ap("a", tokens) - ap("b", tokens))
    low, high = np.quantile(samples, [0.025, 0.975])
    return dict(difference=estimate, ci_low=float(low), ci_high=float(high))
