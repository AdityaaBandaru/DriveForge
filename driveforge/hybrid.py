"""Point selection for the fixed 25% experiment."""
import numpy as np

from .contracts import budget, check_cloud


def band_quotas(points):
    bands = np.searchsorted((20., 40.), np.linalg.norm(points[:, :2], axis=1), side="right")
    counts = np.bincount(bands, minlength=3)
    # Give leftover rows to the largest fractional remainders.
    quotas = counts // 4
    order = np.argsort(-(counts % 4), kind="stable")
    quotas[order[:budget(len(points)) - quotas.sum()]] += 1
    return bands, quotas


def hybrid_select(points, scores):
    check_cloud(points)
    if scores.shape != (len(points),) or not np.isfinite(scores).all():
        raise ValueError("Expected one finite logit per original row")
    bands, quotas = band_quotas(points)
    chosen = []
    for band, quota in enumerate(quotas):
        if quota == 0:
            continue
        rows = np.flatnonzero(bands == band)
        rank = np.empty(len(rows), dtype=float)
        rank[np.argsort(scores[rows], kind="stable")] = np.arange(len(rows)) / max(len(rows) - 1, 1)
        cells = np.floor(points[rows, :3] / 1.0).astype(np.int64)
        _, cell, population = np.unique(cells, axis=0, return_inverse=True, return_counts=True)
        cell = cell.reshape(-1)
        importance = 0.8 * rank + 0.2 / np.sqrt(population[cell])

        # Reserve up to 30% of this band for its highest-scoring distinct voxels.
        best_first = np.lexsort((rows, -importance))
        _, first = np.unique(cell[best_first], return_index=True)
        representatives = best_first[np.sort(first)[:round(0.30 * int(quota))]]
        available = np.ones(len(rows), dtype=bool)
        available[representatives] = False
        rest = best_first[available[best_first]][:quota - len(representatives)]
        chosen.extend([rows[representatives], rows[rest]])
    return np.sort(np.concatenate(chosen)) if chosen else np.empty(0, dtype=np.int64)
