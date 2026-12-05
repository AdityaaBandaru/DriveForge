"""Isolate the historic CUDA stack from Colab's kernel. Re-runnable install steps."""
import argparse
from pathlib import Path
import os
import platform
import shutil
import subprocess
import sys
import tempfile
from urllib.request import urlopen

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT))
from driveforge.contracts import CKPT_HASH, COMMIT, sha256

WEIGHT_URL = ("https://download.openmmlab.com/mmdetection3d/v1.0.0_models/centerpoint/"
              "centerpoint_0075voxel_second_secfpn_circlenms_4x8_cyclic_20e_nus/"
              "centerpoint_0075voxel_second_secfpn_circlenms_4x8_cyclic_20e_nus_20220810_011659-04cb3a3b.pth")


def fetch_weights(path):
    if path.exists() and sha256(path) == CKPT_HASH:
        return
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as tmp:
        with urlopen(WEIGHT_URL, timeout=120) as src:
            shutil.copyfileobj(src, tmp)
    if sha256(tmp.name) != CKPT_HASH:
        Path(tmp.name).unlink()
        raise ValueError("Weight download failed the Full25 SHA-256 check")
    os.replace(tmp.name, path)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--base", type=Path, required=True)
    a = p.parse_args()
    if (platform.system(), platform.machine()) != ("Linux", "x86_64") or not shutil.which("nvidia-smi"):
        raise RuntimeError("This stage requires a Linux x86_64 Colab GPU runtime. Select T4 and reconnect.")

    def run(*args):
        subprocess.run([str(x) for x in args], check=True)
    run("nvidia-smi", "--query-gpu=name,driver_version", "--format=csv,noheader")
    base = a.base.expanduser().resolve()
    base.mkdir(parents=True, exist_ok=True)
    env, repo = base / "env", base / "mmdetection3d"
    python = env / "bin/python"
    if not python.is_file():
        # uv installs a matching standalone Python even when Colab uses a newer kernel.
        run(sys.executable, "-m", "pip", "install", "uv==0.9.28")
        run(sys.executable, "-m", "uv", "venv", "--seed", "--python", "3.10", env)
    run(python, "-c", "import sys; assert sys.version_info[:2] == (3,10)")
    run(python, "-m", "pip", "install", "pip<25", "setuptools==69.5.1", "wheel<0.46")
    run(python, "-m", "pip", "install", "torch==2.1.0+cu118", "torchvision==0.16.0+cu118",
        "--index-url", "https://download.pytorch.org/whl/cu118")
    run(python, "-m", "pip", "install", "-r", PROJECT / "requirements-detector.txt")
    if not (repo / ".git").is_dir():
        run("git", "clone", "--no-checkout", "https://github.com/open-mmlab/mmdetection3d.git", repo)
    run("git", "-C", repo, "checkout", "--detach", COMMIT)
    run(python, "-m", "pip", "install", "--no-deps", "--no-build-isolation", "-e", repo)
    run(python, "-m", "pip", "check")
    run(python, "-c", "import torch, mmcv, mmdet3d; from mmcv.ops import Voxelization; "
        "assert torch.cuda.is_available() and torch.version.cuda=='11.8'; "
        "v=Voxelization([.1,.1,.1],[-1,-1,-1,1,1,1],5,100).cuda().eval(); "
        "assert len(v(torch.zeros((2,5),device='cuda'))[0])==1; print(torch.cuda.get_device_name())")
    fetch_weights(base / "centerpoint.pth")
    print("Detector interpreter, repository and weights:", python, repo, base / "centerpoint.pth")


if __name__ == "__main__":
    main()
