"""Train the PointNet++ selector on the eight mini_train scenes.

Fixed epoch count and no tuning on mini_val. The shipped checkpoint
(starter/selector.pt) came from the defaults below: 6 frames per scene,
3 epochs, 8,192 supervised current-sweep points per frame, seed 42.
"""
import argparse
from dataclasses import asdict
from pathlib import Path
import os
import platform
import time

import numpy as np
import scipy
import torch
from torch.nn import functional as F

from .contracts import TRAIN, VAL, seed_all, sha256, write_json
from .data import Mini, keyframe_labels
from .selector import Selector, Geometry


def training_tokens(data, per_scene, seed):
    rng = np.random.default_rng(seed)
    tokens = []
    for scene in TRAIN:
        eligible = [t for t in data.tokens((scene,)) if len(data.scans(t)) == 10]
        if not eligible:
            raise ValueError(f"No ten-sweep training frames for {scene}")
        n = min(per_scene, len(eligible))
        tokens.extend(sorted(rng.choice(eligible, n, replace=False).tolist()))
    return tokens


def train(data, out, device="cpu", epochs=3, per_scene=6, queries=8192, seed=42):
    if min(epochs, per_scene, queries) <= 0:
        raise ValueError("epochs, per_scene and queries must be positive")
    seed_all(seed)
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    tokens = training_tokens(data, per_scene, seed)
    model = Selector().to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=0.001)
    record = dict(format=1, geometry=asdict(model.cfg), seed=seed, epochs=epochs,
                  train_scenes=list(TRAIN), heldout_scenes=list(VAL), sample_tokens=tokens,
                  per_scene=per_scene, queries=queries, lr=0.001, supervision="keyframe_box_membership",
                  device=str(device), python=platform.python_version(), numpy=np.__version__,
                  scipy=scipy.__version__, torch=str(torch.__version__), losses=[])
    for epoch in range(epochs):
        rng = np.random.default_rng(np.random.SeedSequence([seed, epoch, 1]))
        loss_sum, positives, total = 0., 0, 0
        start = time.perf_counter()
        for token in rng.permutation(tokens).tolist():
            frame = data.frame(token)
            labels = keyframe_labels(data, frame, purpose="training")
            rows = np.sort(rng.choice(frame.key_count, min(queries, frame.key_count), replace=False))
            target = model.tensor(labels[rows].astype(np.float32))
            # Estimate class balance on all current-keyframe labels of this training frame.
            npos = int(labels.sum())
            weight = min(20., max(1., (len(labels) - npos) / max(1, npos)))
            opt.zero_grad(set_to_none=True)
            logits = model(frame.points, rows)
            loss = F.binary_cross_entropy_with_logits(logits, target, pos_weight=logits.new_tensor(weight))
            if not torch.isfinite(loss):
                raise FloatingPointError(f"Invalid loss on {token}")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5., error_if_nonfinite=True)
            opt.step()
            loss_sum += loss.item()
            positives += int(labels[rows].sum())
            total += len(rows)
        record["losses"].append(dict(epoch=epoch + 1, mean_bce=loss_sum / len(tokens),
                                     positive_rows=positives, supervised_rows=total))
        print(f"Epoch {epoch + 1}/{epochs} {record['losses'][-1]} ({time.perf_counter() - start:.1f}s)", flush=True)
    tmp = out / "selector.pt.partial"
    torch.save({"weights": model.state_dict(), "training": record}, tmp)
    os.replace(tmp, out / "selector.pt")
    write_json(out / "training.json", {**record, "checkpoint_sha256": sha256(out / "selector.pt")})
    return model


def load_selector(path, device):
    """Load a checkpoint written by train() and check its format and scene split."""
    payload = torch.load(path, map_location=device, weights_only=True)
    rec = payload["training"]
    if rec["format"] != 1 or tuple(rec["train_scenes"]) != TRAIN or tuple(rec["heldout_scenes"]) != VAL:
        raise ValueError("Wrong selector format or scene split")
    model = Selector(Geometry(**rec["geometry"])).to(device)
    model.load_state_dict(payload["weights"])
    return model.eval(), rec


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--epochs", type=int, default=3)
    p.add_argument("--per-scene", type=int, default=6)
    p.add_argument("--queries", type=int, default=8192)
    p.add_argument("--seed", type=int, default=42)
    a = p.parse_args()
    torch.set_num_threads(2)
    train(Mini(a.data), a.out, a.device, a.epochs, a.per_scene, a.queries, a.seed)


if __name__ == "__main__":
    main()
