"""Official nuScenes detection metrics on every mini_val sample, with the devkit.

Run with the pinned CenterPoint interpreter, which has nuscenes-devkit installed.
"""
import argparse
from pathlib import Path

import numpy as np

from .contracts import VAL, read_json, write_json
from .data import Mini
from .metrics import global_predictions, official


def results_file(data, run, method, path):
    sel = read_json(run / "selection.json")
    if set(sel["tokens"]) != set(data.tokens(VAL)):
        raise ValueError("The run must cover every mini_val sample")
    results = {}
    for token in sel["tokens"]:
        meta = sel["frames"][token]
        with np.load(run / "predictions" / method / f"{token}.npz") as a:
            results[token] = global_predictions(token, a["boxes"], a["scores"], a["labels"],
                                                np.array(meta["global_from_lidar"]), np.array(meta["ego_from_lidar"]))
    write_json(path, dict(meta=dict(use_lidar=True, use_camera=False, use_radar=False, use_map=False,
                                    use_external=False), results=results))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", required=True, type=Path)
    parser.add_argument("--run", required=True, type=Path)
    parser.add_argument("--methods", nargs="+", required=True)
    args = parser.parse_args()
    data = Mini(args.data)
    scores = {}
    for method in args.methods:
        folder = args.run / "official" / method
        folder.mkdir(parents=True, exist_ok=True)
        results_file(data, args.run, method, folder / "results.json")
        scores[method] = official(data, folder / "results.json", folder)
        summary = read_json(folder / "metrics_summary.json")
        scores[method].update({f"AP {c}": summary["mean_dist_aps"][c] for c in ("car", "pedestrian")})
        print(method, {k: round(v, 4) for k, v in scores[method].items()}, flush=True)
    write_json(args.run / "official.json", scores)


if __name__ == "__main__":
    main()
