"""Pilot detection metrics and the wrapper around the official nuScenes devkit.

The pilot matcher counts TP/FP/FN at one operating point (score >= 0.30,
centre distance < 2 m). It is used for the two-class car and pedestrian
comparisons of stages 6-10 and is not comparable with official mAP or NDS,
which only official() reports. evaluation.py holds the threshold-free AP.
"""
import numpy as np
from scipy.spatial.transform import Rotation

from .contracts import CLASSES, VAL, read_json
from .data import pose

RANGES = dict.fromkeys(("car", "truck", "bus", "trailer", "construction_vehicle"), 50)
RANGES.update(dict.fromkeys(("bicycle", "motorcycle", "pedestrian"), 40))
RANGES.update(barrier=30, traffic_cone=30)
DEFAULT_ATTR = dict(car="vehicle.parked", truck="vehicle.parked", trailer="vehicle.parked",
                    construction_vehicle="vehicle.parked", bus="vehicle.moving",
                    pedestrian="pedestrian.moving", bicycle="cycle.without_rider",
                    motorcycle="cycle.without_rider", barrier="", traffic_cone="")


def attribute(label, speed):
    if speed > 0.2:
        if label in ("car", "truck", "bus", "trailer", "construction_vehicle"):
            return "vehicle.moving"
        if label in ("bicycle", "motorcycle"):
            return "cycle.with_rider"
    elif label == "pedestrian":
        return "pedestrian.standing"
    elif label == "bus":
        return "vehicle.stopped"
    return DEFAULT_ATTR[label]


def validate_predictions(boxes, scores, labels):
    n = len(boxes)
    if boxes.shape != (n, 9) or scores.shape != (n,) or labels.shape != (n,):
        raise ValueError("Expected boxes [B,9], scores [B], labels [B]")
    if (not np.isfinite(boxes).all() or not np.isfinite(scores).all() or
            np.any(boxes[:, 3:6] <= 0) or np.any((scores < 0) | (scores > 1)) or
            labels.dtype.kind not in "iu" or np.any((labels < 0) | (labels >= len(CLASSES)))):
        raise ValueError("Invalid detector output")


def global_predictions(token, boxes, scores, labels, global_from_lidar, ego_from_lidar):
    """Convert CenterPoint LiDAR-frame boxes into nuScenes result records in global coordinates.

    Boxes are [x, y, z_bottom, dx, dy, dz, yaw, vx, vy]; nuScenes expects box
    centres and sizes as [width, length, height]. Boxes beyond the class range
    from the ego vehicle are dropped, as the devkit does.
    """
    validate_predictions(boxes, scores, labels)
    result = []
    for box, score, label_id in zip(boxes, scores, labels):
        name = CLASSES[label_id]
        center = box[:3].astype(float)
        center[2] += box[5] / 2
        ego = ego_from_lidar[:3, :3] @ center + ego_from_lidar[:3, 3]
        if np.linalg.norm(ego[:2]) > RANGES[name]:
            continue
        world = global_from_lidar[:3, :3] @ center + global_from_lidar[:3, 3]
        orientation = Rotation.from_matrix(global_from_lidar[:3, :3]) * Rotation.from_euler("z", box[6])
        vel = global_from_lidar[:3, :3] @ np.array([box[7], box[8], 0.])
        result.append(dict(sample_token=token, translation=world.tolist(), size=box[[4, 3, 5]].tolist(),
                           rotation=np.roll(orientation.as_quat(), 1).tolist(), velocity=vel[:2].tolist(),
                           detection_name=name, detection_score=float(score),
                           attribute_name=attribute(name, np.linalg.norm(vel[:2]))))
    return result


def ground_truth(data, token, scenes=VAL, boxes=False):
    # Callers name the scenes they are allowed to score; boxes=True adds the box geometry.
    if data.scene(token) not in scenes:
        raise ValueError(f"{token} is outside the requested scenes")
    scan = data.refs[token]
    ego_pose = pose(data.get("ego_pose", scan["ego_pose_token"]))
    result = []
    for label, ann in data.detection_annotations(token):
        if ann["num_lidar_pts"] + ann["num_radar_pts"] == 0:
            continue
        center = np.array(ann["translation"])
        ego_distance = np.linalg.norm((center - ego_pose[:3, 3])[:2])
        if ego_distance < RANGES[label]:
            record = dict(label=label, xy=center[:2], distance=ego_distance)
            if boxes:
                record.update(translation=ann["translation"], size=ann["size"], rotation=ann["rotation"])
            result.append(record)
    return result


def pilot_metrics(preds, gt, score_threshold=0.30, match_m=2.0):
    """Class-aware score-greedy one-to-one matching per sample, horizontal global meters."""
    if not gt or set(preds) != set(gt):
        raise ValueError("Predictions and GT must cover the same nonempty token set")
    counts = {c: [0, 0, 0] for c in CLASSES}  # tp, fp, fn
    distance = {key: [0, 0] for key in ("0-20m", "20-40m", "40m+")}
    for token, objects in gt.items():
        used = set()
        for p in sorted(preds[token], key=lambda p: -p["detection_score"]):
            if p["sample_token"] != token:
                raise ValueError("Prediction token mismatch")
            if p["detection_score"] < score_threshold:
                continue
            label = p["detection_name"]
            candidates = [(np.linalg.norm(np.array(p["translation"][:2]) - g["xy"]), j)
                          for j, g in enumerate(objects) if j not in used and label == g["label"]]
            dist, j = min(candidates, default=(float("inf"), -1))
            if dist < match_m:
                used.add(j)
                counts[label][0] += 1
            else:
                counts[label][1] += 1
        for j, g in enumerate(objects):
            if j not in used:
                counts[g["label"]][2] += 1
            key = "0-20m" if g["distance"] < 20 else ("20-40m" if g["distance"] < 40 else "40m+")
            distance[key][0] += int(j in used)
            distance[key][1] += 1

    def stats(v):
        tp, fp, fn = map(int, v)
        return dict(tp=tp, fp=fp, fn=fn, precision=tp / (tp + fp) if tp + fp else None,
                    recall=tp / (tp + fn) if tp + fn else None)
    return dict(frames=len(gt), score_threshold=score_threshold, match_distance_m=match_m,
                overall=stats(np.sum(list(counts.values()), axis=0)),
                per_class={k: stats(v) for k, v in counts.items()},
                gt_distance={k: dict(matched=m, total=n, recall=m / n if n else None)
                             for k, (m, n) in distance.items()})


def official(data, results, out):
    """Official mAP and NDS for a results.json covering every mini_val sample (detector env only)."""
    from nuscenes import NuScenes
    from nuscenes.eval.detection.config import config_factory
    from nuscenes.eval.detection.evaluate import NuScenesEval
    expected = set(data.tokens(VAL))
    if set(read_json(results)["results"]) != expected:
        raise ValueError("Official evaluation requires every mini_val token, including scene starts")
    nu = NuScenes(version="v1.0-mini", dataroot=str(data.root), verbose=False)
    evaluator = NuScenesEval(nu, config_factory("detection_cvpr_2019"), str(results),
                             eval_set="mini_val", output_dir=str(out), verbose=False)
    evaluator.main(plot_examples=0, render_curves=False)
    summary = read_json(out / "metrics_summary.json")
    return {"mAP": summary["mean_ap"], "NDS": summary["nd_score"]}
