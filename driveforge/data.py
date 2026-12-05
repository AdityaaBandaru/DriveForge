"""nuScenes-mini tables and ten-sweep LiDAR clouds, read straight from the raw files.

No MMDetection3D info files are needed. Frame.points reproduces what
CenterPoint's LoadPointsFromFile + LoadPointsFromMultiSweeps(sweeps_num=9)
would build: the current keyframe sweep followed by up to nine older sweeps,
all expressed in the current sweep's LiDAR frame, with the fifth column set to
the age of each sweep in seconds.
"""
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from .contracts import CLASSES, TRAIN, VAL, check_cloud, read_json

CATEGORY = {
    **{"vehicle." + s: s for s in ("car", "truck", "trailer", "bicycle", "motorcycle")},
    "vehicle.construction": "construction_vehicle", "vehicle.bus.bendy": "bus",
    "vehicle.bus.rigid": "bus", "movable_object.barrier": "barrier",
    "movable_object.trafficcone": "traffic_cone",
    **{"human.pedestrian." + s: "pedestrian" for s in
       ("adult", "child", "construction_worker", "police_officer")},
}


def pose(record):
    """4x4 transform from a nuScenes record with translation and a [w, x, y, z] quaternion."""
    transform = np.eye(4)
    transform[:3, :3] = Rotation.from_quat(np.roll(record["rotation"], -1)).as_matrix()
    transform[:3, 3] = record["translation"]
    return transform


@dataclass
class Frame:
    """One keyframe: the merged cloud and what is needed to place boxes in global coordinates."""
    token: str
    scene: str
    points: np.ndarray
    scans: list
    key_count: int
    lidar_global: np.ndarray
    path: Path


class Mini:
    """Lookup tables of the v1.0-mini release, keyed by token, plus LIDAR_TOP keyframes per sample."""

    def __init__(self, root):
        self.root = Path(root).expanduser().resolve()
        if self.root.name == "v1.0-mini" and (self.root / "sample.json").is_file():
            self.root = self.root.parent
        meta = self.root / "v1.0-mini"
        if not (meta / "sample.json").is_file():
            raise FileNotFoundError(f"Expected v1.0-mini/sample.json under {self.root}")
        self.tables = {}
        for name in ("scene", "sample", "sample_data", "ego_pose", "calibrated_sensor",
                     "sensor", "sample_annotation", "instance", "category"):
            self.tables[name] = {r["token"]: r for r in read_json(meta / (name + ".json"))}
        self.refs = {}
        self.annotations = defaultdict(list)
        for scan in self.tables["sample_data"].values():
            calib = self.get("calibrated_sensor", scan["calibrated_sensor_token"])
            if scan["is_key_frame"] and self.get("sensor", calib["sensor_token"])["channel"] == "LIDAR_TOP":
                self.refs[scan["sample_token"]] = scan
        for ann in self.tables["sample_annotation"].values():
            self.annotations[ann["sample_token"]].append(ann)
        names = {s["name"] for s in self.tables["scene"].values()}
        if set(TRAIN) & set(VAL) or names != set(TRAIN + VAL):
            raise ValueError("Expected the official 8/2 nuScenes-mini scene split")

    def get(self, name, token):
        return self.tables[name][token]

    def scene(self, token):
        return self.get("scene", self.get("sample", token)["scene_token"])["name"]

    def tokens(self, scenes):
        return sorted((t for t in self.refs if self.scene(t) in scenes),
                      key=lambda t: (self.scene(t), self.get("sample", t)["timestamp"]))

    def scans(self, token):
        """The keyframe sweep and up to nine older sweeps of the same scene, newest first."""
        scan = self.refs[token]
        scans = [scan]
        while len(scans) < 10 and scan["prev"]:
            previous = self.get("sample_data", scan["prev"])
            if self.scene(previous["sample_token"]) != self.scene(token):
                raise ValueError("Sweep chain crossed a scene boundary")
            if previous["timestamp"] >= scan["timestamp"]:
                raise ValueError("Expected strictly older LiDAR sweeps")
            scans.append(previous)
            scan = previous
        return scans

    def transform(self, scan):
        """global_from_sensor for one sweep: ego pose at that sweep's time times the sensor calibration."""
        return (pose(self.get("ego_pose", scan["ego_pose_token"])) @
                pose(self.get("calibrated_sensor", scan["calibrated_sensor_token"])))

    def frame(self, token, allow_short=False):
        scans = self.scans(token)
        if not allow_short and len(scans) != 10:
            raise ValueError(f"{token} has only {len(scans)} real sweeps")
        ref = scans[0]
        global_from_ref = self.transform(ref)
        ref_from_global = np.linalg.inv(global_from_ref)
        clouds = []
        for i, scan in enumerate(scans):
            path = self.root / scan["filename"]
            points = np.fromfile(path, dtype="<f4").reshape(-1, 5)
            if i:
                # Older sweeps only: drop returns within 1 m of the sensor (mostly the ego
                # vehicle's roof), as mmdet3d's LoadPointsFromMultiSweeps does with remove_close.
                points = points[~((np.abs(points[:, 0]) < 1) & (np.abs(points[:, 1]) < 1))]
                # Move the sweep into the current sweep's frame through global coordinates,
                # so ego motion between the two timestamps is compensated. Moving objects
                # are not, which is why older sweeps smear them.
                transform = ref_from_global @ self.transform(scan)
                points[:, :3] = points[:, :3] @ transform[:3, :3].T + transform[:3, 3]
            points[:, 4] = (ref["timestamp"] - scan["timestamp"]) / 1e6
            clouds.append(points)
        points = np.ascontiguousarray(np.concatenate(clouds))
        check_cloud(points)
        return Frame(token, self.scene(token), points, scans, len(clouds[0]),
                     global_from_ref, self.root / ref["filename"])

    def detection_annotations(self, token):
        """(class, annotation) pairs for the ten detection classes; other categories are skipped."""
        for ann in self.annotations[token]:
            instance = self.get("instance", ann["instance_token"])
            label = CATEGORY.get(self.get("category", instance["category_token"])["name"])
            if label in CLASSES:
                yield label, ann


def in_annotation_box(xyz_global, ann, margin=0.0):
    """nuScenes GT uses center + quaternion, size [width, length, height]; margin widens every side."""
    basis = pose(ann)
    local = (xyz_global - basis[:3, 3]) @ basis[:3, :3]
    half_xyz = np.asarray(ann["size"])[[1, 0, 2]] * 0.5 + margin
    return (np.abs(local) <= half_xyz + 1e-6).all(axis=1)


def box_labels(xyz_global, annotations, margin=0.0):
    labels = np.zeros(len(xyz_global), dtype=np.bool_)
    for _, ann in annotations:
        labels |= in_annotation_box(xyz_global, ann, margin)
    return labels


def keyframe_labels(data, frame, *, purpose):
    """Box membership of every current-sweep point, refusing scenes outside the allowed split."""
    allowed = {"training": TRAIN, "evaluation": VAL}[purpose]
    if frame.scene not in allowed or data.scene(frame.token) != frame.scene:
        raise ValueError(f"Forbidden scene for {purpose}: {frame.scene}")
    xyz = frame.points[:frame.key_count, :3]
    xyz_global = xyz @ frame.lidar_global[:3, :3].T + frame.lidar_global[:3, 3]
    return box_labels(xyz_global, data.detection_annotations(frame.token))
