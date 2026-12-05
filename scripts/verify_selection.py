"""Replay the default T+V 0.25 m selectors on the 81 mini_val frames and compare with the saved run.

Needs nuScenes-mini (see scripts/prepare_data.py) but no GPU. Every selector
(NumPy reference, fast NumPy, PyTorch on CPU, and PyTorch on CUDA when
available) must reproduce the index checksums in reference/tv025_baseline.json,
which come from the stage 11 run behind the official 0.475 mAP / 0.526 NDS.

    python scripts/verify_selection.py --data /path/to/nuscenes --out /tmp/check
"""
import argparse
import hashlib
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from driveforge.config import DEFAULT_CONFIG, DEFAULT_SEED  # noqa: E402
from driveforge.contracts import REFERENCE, budget, read_json  # noqa: E402
from driveforge.data import Mini  # noqa: E402
from driveforge.fast_sampling import TorchSelector  # noqa: E402
from driveforge.latency import index_digest  # noqa: E402
from driveforge.speed import verify_saved_selections  # noqa: E402


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path, help="folder for the merged clouds and the report")
    parser.add_argument("--repeats", type=int, default=1)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    reference = REFERENCE / "tv025_baseline.json"
    checks = verify_saved_selections(Mini(args.data), reference, args.out, repeats=args.repeats)

    import torch
    if torch.cuda.is_available():
        gpu = TorchSelector("cuda")
        saved = read_json(reference)["frames"]
        checks["cuda_matches_saved"] = [
            index_digest(gpu(np.load(args.out / f"{t}.npy"), DEFAULT_CONFIG, DEFAULT_SEED)) == saved[t]["selection"]
            for t in checks.token]

    checks["budget_ok"] = [budget(n) == round(n * 0.25) for n in checks.points]
    checks.to_csv(args.out / "selection_checks.csv", index=False)
    matches = [c for c in checks if c.endswith("_matches_saved")]
    print(checks[matches + ["points_match_saved"]].sum().to_string())
    digest = hashlib.sha256(checks[["token", *matches]].to_csv(index=False).encode()).hexdigest()[:16]
    if not checks[matches + ["points_match_saved"]].all().all():
        raise SystemExit("Some frames differ from the saved selection")
    print(f"All {len(checks)} frames match the saved indices ({digest})")


if __name__ == "__main__":
    main()
