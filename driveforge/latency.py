"""Latency of the T+V 0.25 m selectors and CenterPoint, run with the detector interpreter.

Everything runs in one process on the detector's GPU, so every timed path
starts from the host cloud and ends with synchronised detector output:

  selector   host cloud -> sorted host indices (NumPy reference, NumPy fast, CUDA)
  pack       points[indices] through the detector's CPU test pipeline
  detector   model.test_step, which includes the model's own voxelization
  pipeline   selector + gather + pack + detector as one wall-clock interval

Clouds are read from .npy files before timing; disk reads are not included.
Each measurement has warm-up calls and is repeated; the report keeps the median
per frame. Predictions on the selected input are hashed and compared with the
saved stage 11 run.
"""
import argparse
import hashlib
from importlib.metadata import version
from pathlib import Path
import platform
import sys
import time
from types import SimpleNamespace

import numpy as np
import torch

from .contracts import budget, read_json, select_rows, write_json
from .fast_sampling import TorchSelector, select_points_fast
from .sampling import SamplerConfig, select_points
from .voxels import DETECTOR

CONFIG = SamplerConfig("T+V 0.25m", keyframe_first=True, voxel_m=0.25, voxel_origin=DETECTOR.range[:3])
SEED = 42


def index_digest(idx):
    # Same convention as selection.json (int32 row indices), shortened to 64 bits like the reference file.
    return hashlib.sha256(np.asarray(idx, dtype=np.int32).tobytes()).hexdigest()[:16]


def prediction_digest(boxes, scores, labels):
    h = hashlib.sha256()
    for array in (boxes, scores, labels):
        h.update(np.ascontiguousarray(array).tobytes())
    return h.hexdigest()[:16]


def timed(fn, repeats, warmups=1, cuda=False):
    for _ in range(warmups):
        out = fn()
    seconds = []
    for _ in range(repeats):
        if cuda:
            torch.cuda.synchronize()
        start = time.perf_counter()
        out = fn()
        if cuda:
            torch.cuda.synchronize()
        seconds.append((time.perf_counter() - start) * 1e3)
    return out, seconds


def peak_mib(fn):
    torch.cuda.synchronize()
    base = torch.cuda.memory_allocated()
    torch.cuda.reset_peak_memory_stats()
    out = fn()
    torch.cuda.synchronize()
    return out, (torch.cuda.max_memory_allocated() - base) / 2**20


def machine():
    cpu = platform.processor()
    try:
        cpu = next(l.split(":", 1)[1].strip() for l in open("/proc/cpuinfo") if l.startswith("model name"))
    except (OSError, StopIteration):
        pass
    import os
    return dict(gpu=torch.cuda.get_device_name(), cpu=cpu, cpu_count=os.cpu_count(),
                python=platform.python_version(), torch=torch.__version__, cuda=torch.version.cuda,
                numpy=np.__version__, mmdet3d=version("mmdet3d"), mmcv=version("mmcv"))


def run(base, clouds, tokens, reference, out, repeats=5, pipeline_repeats=3):
    from .detector import CenterPoint   # needs the pinned MMDetection3D interpreter
    detector = CenterPoint(base / "mmdetection3d", base / "centerpoint.pth", device="cuda:0")
    gpu = TorchSelector("cuda")
    saved = read_json(reference)["frames"]
    frames = read_json(clouds / "frames.json")
    rows = []

    def infer(batch):
        with torch.inference_mode():
            result = detector.model.test_step(batch)[0].pred_instances_3d
            return (result.bboxes_3d.tensor.cpu().numpy(), result.scores_3d.cpu().numpy(),
                    result.labels_3d.cpu().numpy())

    # Compile and cache CUDA kernels and allocator blocks before any frame is timed.
    first = np.load(clouds / f"{tokens[0]}.npy")
    for _ in range(5):
        gpu(first, CONFIG, SEED)

    for i, token in enumerate(tokens):
        points = np.load(clouds / f"{token}.npy")
        meta = frames[token]
        frame = SimpleNamespace(token=token, path=Path(meta["path"]), scans=[{"timestamp": meta["timestamp"]}])
        k = budget(len(points))
        row = dict(token=token, points=len(points), retained=k)
        samples = {}

        ref, samples["reference"] = timed(lambda: select_points(points, CONFIG, SEED), repeats)
        fast, samples["fast_cpu"] = timed(lambda: select_points_fast(points, CONFIG, SEED), repeats)
        cuda, samples["cuda"] = timed(lambda: gpu(points, CONFIG, SEED), repeats, cuda=True)

        # Where the CUDA selector spends its time, from events on the default stream.
        marks = []
        torch.cuda.synchronize()
        start = time.perf_counter()
        gpu(points, CONFIG, SEED, timings=marks)
        torch.cuda.synchronize()
        row["cuda_wall_once_ms"] = (time.perf_counter() - start) * 1e3
        events = dict(marks)
        row["cuda_h2d_ms"] = gpu.start_event.elapsed_time(events["host_to_device"])
        row["cuda_kernels_ms"] = events["host_to_device"].elapsed_time(events["select"])
        row["cuda_d2h_ms"] = events["select"].elapsed_time(events["device_to_host"])
        row["cuda_host_prep_ms"] = gpu.host_prep_ms
        _, row["cuda_peak_mib"] = peak_mib(lambda: gpu(points, CONFIG, SEED))

        digests = {name: index_digest(idx) for name, idx in (("reference", ref), ("fast_cpu", fast), ("cuda", cuda))}
        row.update({f"{name}_sha256": d for name, d in digests.items()})
        row["indices_identical"] = len(set(digests.values())) == 1
        row["matches_saved_selection"] = digests["reference"] == saved[token]["selection"]

        retained = select_rows(points, fast, k)
        (batch, _), samples["pack_selected"] = timed(lambda: detector.pack(frame, retained), repeats)
        (full_batch, _), samples["pack_full"] = timed(lambda: detector.pack(frame, points), repeats)
        selected_pred, samples["detector_selected"] = timed(lambda: infer(batch), repeats, cuda=True)
        full_pred, samples["detector_full"] = timed(lambda: infer(full_batch), repeats, cuda=True)
        _, row["detector_selected_peak_mib"] = peak_mib(lambda: infer(batch))
        _, row["detector_full_peak_mib"] = peak_mib(lambda: infer(full_batch))
        row["selected_prediction_sha256"] = prediction_digest(*selected_pred)
        row["full_prediction_sha256"] = prediction_digest(*full_pred)
        row["selected_predictions_match_saved"] = row["selected_prediction_sha256"] == saved[token]["selected_predictions"]
        row["full_predictions_match_saved"] = row["full_prediction_sha256"] == saved[token]["full_predictions"]
        row["selected_boxes"] = len(selected_pred[1])

        pipelines = dict(
            full=lambda: infer(detector.pack(frame, points)[0]),
            reference=lambda: infer(detector.pack(frame, points[select_points(points, CONFIG, SEED)])[0]),
            fast_cpu=lambda: infer(detector.pack(frame, points[select_points_fast(points, CONFIG, SEED)])[0]),
            cuda=lambda: infer(detector.pack(frame, points[gpu(points, CONFIG, SEED)])[0]),
        )
        for name, fn in pipelines.items():
            _, samples[f"pipeline_{name}"] = timed(fn, pipeline_repeats, cuda=True)
        row.update({f"{name}_ms": float(np.median(s)) for name, s in samples.items()})
        row["samples_ms"] = samples
        rows.append(row)
        print(f"{i + 1}/{len(tokens)} {token[:8]} {len(points):,} pts | ref {row['reference_ms']:.1f} "
              f"fast {row['fast_cpu_ms']:.1f} cuda {row['cuda_ms']:.1f} ms | det {row['detector_full_ms']:.0f}/"
              f"{row['detector_selected_ms']:.0f} ms | same idx {row['indices_identical']} "
              f"saved idx {row['matches_saved_selection']} saved pred {row['selected_predictions_match_saved']}",
              flush=True)

    write_json(out / "latency_frames.json", rows)
    write_json(out / "latency_config.json", dict(
        config=vars(CONFIG), seed=SEED, repeats=repeats, pipeline_repeats=pipeline_repeats, warmups=1,
        frames=len(tokens), reference=str(reference), machine=machine(), python=sys.executable))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("base", "clouds", "reference", "out"):
        parser.add_argument("--" + name, required=True, type=Path)
    parser.add_argument("--tokens", nargs="+", required=True)
    parser.add_argument("--repeats", type=int, default=5)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    run(args.base, args.clouds, args.tokens, args.reference, args.out, args.repeats)
