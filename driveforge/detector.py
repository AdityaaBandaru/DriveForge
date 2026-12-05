"""Adapter around the pinned CenterPoint model. Runs only in the detector interpreter.

DriveForge builds the merged cloud itself (data.py), so the adapter skips the
first two steps of the test pipeline (LoadPointsFromFile and
LoadPointsFromMultiSweeps) and feeds the selected [N, 5] rows to the rest of
it. Everything after that, including the range filter and voxelization, is the
model's own code.
"""
from copy import deepcopy
from pathlib import Path
import subprocess
import time
import numpy as np
import torch

from .contracts import CLASSES, CKPT_HASH, COMMIT, DETECTOR_CONFIG, check_cloud, sha256
from .metrics import validate_predictions


def pipeline_tail(pipeline):
    steps = deepcopy(pipeline)
    if ([s["type"] for s in steps[:2]] != ["LoadPointsFromFile", "LoadPointsFromMultiSweeps"]
            or steps[1]["sweeps_num"] != 9 or list(steps[1]["use_dim"]) != list(range(5))
            or steps[-1]["type"] != "Pack3DDetInputs"):
        raise ValueError("Unexpected CenterPoint test pipeline")
    return steps[2:]


class CenterPoint:
    """The frozen detector; refuses any source revision, checkpoint or class order other than Full25's."""

    def __init__(self, repo, checkpoint, device="cuda:0"):
        from mmengine.dataset import Compose, pseudo_collate
        from mmdet3d.apis import init_model
        from mmdet3d.structures import LiDARPoints, get_box_type
        if not torch.cuda.is_available():
            raise RuntimeError("Select a GPU runtime in Colab, then rerun setup")
        repo = Path(repo).resolve()
        commit = subprocess.check_output(["git", "-C", str(repo), "rev-parse", "HEAD"], text=True).strip()
        if commit != COMMIT or sha256(checkpoint) != CKPT_HASH:
            raise ValueError("Detector source or checkpoint differs from Full25")
        self.device = torch.device(device)
        model = init_model(str(repo / DETECTOR_CONFIG), str(checkpoint), device=device)
        self.model = model.eval().requires_grad_(False)
        head_classes = tuple(c for task in self.model.cfg.model.pts_bbox_head.tasks for c in task.class_names)
        if tuple(self.model.dataset_meta["classes"]) != CLASSES or head_classes != CLASSES:
            raise ValueError("Detector class order differs from Full25")
        self.pipeline = Compose(pipeline_tail(self.model.cfg.test_pipeline))
        self.point_type = LiDARPoints
        self.box_type, self.box_mode = get_box_type("LiDAR")
        self.collate = pseudo_collate

    def pack(self, frame, retained):
        """Run the remaining CPU test pipeline on the retained rows; returns the batch and the rows it kept."""
        check_cloud(retained)
        packed = self.pipeline(dict(points=self.point_type(retained, points_dim=5),
                                    timestamp=frame.scans[0]["timestamp"] / 1e6,
                                    sample_idx=frame.token, lidar_points=dict(lidar_path=str(frame.path)),
                                    axis_align_matrix=np.eye(4)))
        packed["data_samples"].set_metainfo(dict(box_type_3d=self.box_type, box_mode_3d=self.box_mode))
        n = len(packed["inputs"]["points"])
        return self.collate([packed]), n

    @torch.inference_mode()
    def predict(self, batch, warmups=2, repeats=5):
        """Boxes, scores and labels of the last pass, plus the synchronised wall time of each timed pass."""
        if repeats < 1 or warmups < 0:
            raise ValueError("Invalid timing repeats")
        for _ in range(warmups):
            self.model.test_step(batch)
        durations = []
        for _ in range(repeats):
            torch.cuda.synchronize(self.device)
            begin = time.perf_counter()
            result = self.model.test_step(batch)[0]
            torch.cuda.synchronize(self.device)
            durations.append(time.perf_counter() - begin)
        pred = result.pred_instances_3d
        boxes, scores, labels = (t.detach().cpu().numpy() for t in
                                 (pred.bboxes_3d.tensor, pred.scores_3d, pred.labels_3d))
        validate_predictions(boxes, scores, labels)
        return boxes, scores, labels, durations
