"""PointNet++-inspired point scorer used by the learned and hybrid selectors.

One set-abstraction level on at most 8,192 anchors (one per occupied 0.8 m
voxel), with two ball-query scales (0.8 m / 16 neighbours and 2.4 m / 32),
followed by feature propagation from the three nearest anchors and a per-point
MLP. It is trained to predict whether a current-sweep point lies inside an
annotated box (see train.py). This is a research baseline: it ranks points
well below the rule-based selectors and is not part of the default pipeline.
"""
from dataclasses import dataclass

import numpy as np
from scipy.spatial import cKDTree
import torch
from torch import nn

from .contracts import check_cloud, ranked_indices


@dataclass(frozen=True)
class Geometry:
    voxel: float = 0.80
    max_anchors: int = 8192
    radii: tuple = (0.8, 2.4)
    neighbors: tuple = (16, 32)
    anchor_chunk: int = 512
    query_chunk: int = 16384

    def __post_init__(self):
        if (self.voxel <= 0 or self.max_anchors < 1 or len(self.radii) != 2 or
                len(self.neighbors) != 2 or min(self.radii) <= 0 or min(self.neighbors) < 1 or
                min(self.query_chunk, self.anchor_chunk) < 1):
            raise ValueError("Invalid grouping parameters")


class Neighborhoods:
    """Anchor points and KD-trees for grouping and interpolation on one cloud."""

    def __init__(self, points, cfg):
        check_cloud(points)
        if not len(points):
            raise ValueError("Cannot build anchors for an empty cloud")
        self.points = points
        self.cfg = cfg
        xyz = points[:, :3]
        cells = np.floor(xyz / cfg.voxel).astype(np.int64)
        _, representatives = np.unique(cells, axis=0, return_index=True)
        if len(representatives) > cfg.max_anchors:
            # Fixed spatially distributed subset of occupied cells; no GT or score involved.
            representatives = np.random.default_rng(0).choice(representatives, cfg.max_anchors, replace=False)
        self.anchors = np.ascontiguousarray(xyz[np.sort(representatives)])
        self.raw_tree = cKDTree(xyz)
        self.anchor_tree = cKDTree(self.anchors)

    def groups(self, start, stop, scale):
        anchors = self.anchors[start:stop]
        radius = self.cfg.radii[scale]
        k = self.cfg.neighbors[scale]
        dist, rows = self.raw_tree.query(anchors, k=list(range(1, k + 1)), distance_upper_bound=radius)
        valid = np.isfinite(dist)
        group = self.points[np.where(valid, rows, 0), :4].copy()
        group[:, :, :3] = (group[:, :, :3] - anchors[:, None, :]) / radius
        group[:, :, 3] /= 255.
        return group, valid

    def interpolation(self, xyz):
        k = min(3, len(self.anchors))
        dist, indices = self.anchor_tree.query(xyz, k=list(range(1, k + 1)))
        # Exact hits copy that representative, including when there is just one anchor.
        exact = dist == 0
        weights = 1 / np.maximum(dist, 1e-10)
        weights = np.where(exact.any(axis=1, keepdims=True), exact, weights)
        weights /= weights.sum(axis=1, keepdims=True)
        return indices, weights.astype(np.float32)


class Selector(nn.Module):
    """Scores every row of a merged cloud; select() keeps the budget(N) highest scores."""

    def __init__(self, cfg=None):
        super().__init__()
        self.cfg = cfg or Geometry()
        self.branches = nn.ModuleList(nn.Sequential(nn.Linear(4, 16), nn.ReLU(),
                                                    nn.Linear(16, 24), nn.ReLU()) for _ in range(2))
        self.point_mlp = nn.Sequential(nn.Linear(4, 32), nn.ReLU(), nn.Linear(32, 32), nn.ReLU())
        self.head = nn.Sequential(nn.Linear(80, 48), nn.ReLU(), nn.Linear(48, 1))
        self.register_buffer("normalizer", torch.tensor([50., 50., 5., 255.]))

    def tensor(self, array):
        return torch.as_tensor(array, device=self.normalizer.device)

    def encode(self, neighborhoods):
        chunks = []
        for start in range(0, len(neighborhoods.anchors), self.cfg.anchor_chunk):
            scales = []
            for scale, mlp in enumerate(self.branches):
                group, valid = neighborhoods.groups(start, start + self.cfg.anchor_chunk, scale)
                feature = mlp(self.tensor(group))
                feature = feature.masked_fill(~self.tensor(valid).unsqueeze(-1), -torch.inf)
                scales.append(feature.max(dim=1).values)
            chunks.append(torch.cat(scales, dim=1))
        return torch.cat(chunks)

    def decode(self, neighborhoods, context, query):
        idx, weights = neighborhoods.interpolation(query[:, :3])
        local = (context[self.tensor(idx)] * self.tensor(weights).unsqueeze(-1)).sum(dim=1)
        point = self.point_mlp(self.tensor(query[:, :4]) / self.normalizer)
        return self.head(torch.cat((point, local), dim=1)).squeeze(-1)

    def forward(self, points, rows=None):
        """Training: build context from the complete frame, decode just supervised rows."""
        neighborhoods = Neighborhoods(points, self.cfg)
        context = self.encode(neighborhoods)
        query = points if rows is None else points[rows]
        return self.decode(neighborhoods, context, query)

    @torch.inference_mode()
    def score(self, points):
        check_cloud(points)
        if not len(points):
            return np.empty(0, np.float32)
        self.eval()
        neighborhoods = Neighborhoods(points, self.cfg)
        context = self.encode(neighborhoods)
        scores = np.empty(len(points), np.float32)
        for start in range(0, len(points), self.cfg.query_chunk):
            span = slice(start, start + self.cfg.query_chunk)
            scores[span] = self.decode(neighborhoods, context, points[span]).cpu().numpy()
        if not np.isfinite(scores).all():
            raise FloatingPointError("Non-finite selector logit")
        return scores

    def select(self, points):
        return ranked_indices(self.score(points))
