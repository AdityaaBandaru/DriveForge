"""Detector worker: run CenterPoint on every saved selection of a run folder.

Run only with the pinned CenterPoint interpreter, for example
    python -m driveforge.pilot_detector --base DET --out RUN --clouds CLOUDS
It reads RUN/selection.json and RUN/selection/<token>.npz (written by
study.prepare_selection or the pilot stage) and writes
RUN/predictions/<method>/<token>.npz. Every study uses this worker.
"""
import argparse
from importlib.metadata import version
from pathlib import Path
import platform
import sys
from types import SimpleNamespace

import numpy as np
import torch

from .contracts import CLASSES, CKPT_HASH, COMMIT, budget, read_json, select_rows, write_json
from .detector import CenterPoint


def run_detector(base, out, clouds, repeats=3):
    selection = read_json(out / "selection.json")
    detector = CenterPoint(base / "mmdetection3d", base / "centerpoint.pth", device="cuda:0")
    classes = list(detector.model.dataset_meta["classes"])
    if classes != list(CLASSES):
        raise ValueError("Detector metadata and scoring labels disagree")
    methods = selection["methods"]
    meta = dict(python=sys.executable, python_version=platform.python_version(),
                gpu=torch.cuda.get_device_name(), torch=str(torch.__version__), cuda=torch.version.cuda,
                mmengine=version("mmengine"), mmdet3d=version("mmdet3d"), mmcv=version("mmcv"),
                classes=classes, checkpoint_sha256=CKPT_HASH, source_commit=COMMIT,
                warmups=1, timed_repeats=repeats)
    write_json(out / "detector.json", meta)
    print(f"{meta['gpu']} | {meta['python']} | PyTorch {meta['torch']}", flush=True)

    for i, token in enumerate(selection["tokens"]):
        frame_meta = selection["frames"][token]
        frame = SimpleNamespace(token=token, path=Path(frame_meta["path"]),
                                scans=[{"timestamp": frame_meta["timestamp"]}])
        points = np.load(clouds / f"{token}.npy", mmap_mode="r")
        if list(points.shape) != [frame_meta["points"], 5]:
            raise ValueError(f"Unexpected cloud for {token}")
        # Rotate the method order so the same method does not always run first.
        start = i % len(methods)
        with np.load(out / "selection" / f"{token}.npz") as selected:
            for method in methods[start:] + methods[:start]:
                count = len(points) if method == "full" else budget(len(points))
                retained = select_rows(points, selected[method], count)
                batch, post_range = detector.pack(frame, retained)
                boxes, scores, labels, seconds = detector.predict(batch, warmups=1, repeats=repeats)
                target = out / "predictions" / method
                target.mkdir(parents=True, exist_ok=True)
                np.savez_compressed(target / f"{token}.npz", boxes=boxes, scores=scores,
                                    labels=labels, seconds=seconds, post_range=post_range)
                print(f"{i + 1}/{len(selection['tokens'])} {method:8} {token[:8]}  "
                      f"{len(retained):,} rows  {len(scores)} boxes", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("base", "out", "clouds"):
        parser.add_argument("--" + name, required=True, type=Path)
    parser.add_argument("--repeats", type=int, default=3)
    args = parser.parse_args()
    run_detector(args.base, args.out, args.clouds, args.repeats)
