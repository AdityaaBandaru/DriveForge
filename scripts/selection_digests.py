"""Write SHA-256 digests of selector and metric outputs on deterministic synthetic inputs.

Run once with the old source tree and once with the new one on PYTHONPATH and
compare the two JSON files; identical digests mean the refactor did not change
which rows are selected or how detections are scored. Needs no dataset or GPU.

    PYTHONPATH=old python scripts/selection_digests.py old.json
    PYTHONPATH=.   python scripts/selection_digests.py new.json
"""
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

from driveforge import contracts, hybrid, sampling, fast_sampling, headroom, study
from driveforge.sampling import SamplerConfig


def digest(array):
    return hashlib.sha256(np.ascontiguousarray(array).tobytes()).hexdigest()


def cloud(n, seed, sweeps=10, dense=False):
    rng = np.random.default_rng(seed)
    radius = rng.gamma(2.0, 10.0, n)
    angle = rng.uniform(0, 2 * np.pi, n)
    sweep = np.sort(rng.integers(0, sweeps, n))
    points = np.column_stack([radius * np.cos(angle), radius * np.sin(angle), rng.normal(-1, 1, n),
                              rng.uniform(0, 255, n), sweep * 0.05]).astype(np.float32)
    if dense:
        points[:, :3] = np.round(points[:, :3] / 4, 1)
    return points


def main(out):
    configs = list(study.SINGLE_COMPONENT) + list(headroom.CONFIGS)
    configs += study.ablation_configs(SamplerConfig("t", keyframe_first=True), SamplerConfig("v", voxel_m=0.5))
    configs += study.ablation_configs(SamplerConfig("t", time_decay=5.0), SamplerConfig("v", voxel_m=1.0))
    configs = list(dict.fromkeys(configs))
    torch_cpu = fast_sampling.TorchSelector("cpu")
    result = {}
    for n in (0, 1, 7, 101, 4999, 60000, 250000):
        for dense in (False, True):
            points = cloud(n, seed=n, dense=dense)
            tag = f"n={n},dense={dense}"
            mask = points[:, 0] > 5
            result[f"random_indices {tag}"] = digest(contracts.random_indices(n, 42))
            for config in configs:
                for seed in (42, 43):
                    priority = mask if config.oracle else None
                    idx = sampling.select_points(points, config, seed, priority=priority)
                    result[f"select_points {config.name} s{seed} {tag}"] = digest(idx)
                    if fast_sampling.supported(config):
                        fast = fast_sampling.select_points_fast(points, config, seed)
                        result[f"fast {config.name} s{seed} {tag}"] = digest(fast)
                        if n <= 60000:
                            result[f"torch_cpu {config.name} s{seed} {tag}"] = digest(torch_cpu(points, config, seed))
            scores = np.random.default_rng(n).normal(size=n).astype(np.float32)
            result[f"ranked {tag}"] = digest(contracts.ranked_indices(scores))
            if n:
                result[f"hybrid {tag}"] = digest(hybrid.hybrid_select(points, scores))
                bands, quotas = hybrid.band_quotas(points)
                result[f"bands {tag}"] = digest(bands) + digest(quotas)
    Path(out).write_text(json.dumps(result, indent=1, sort_keys=True))
    print(f"{len(result)} digests written to {out}")


if __name__ == "__main__":
    main(sys.argv[1])
