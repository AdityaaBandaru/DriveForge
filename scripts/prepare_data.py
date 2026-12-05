"""Prepare only mini tables, maps and LiDAR files, from a local archive or download URL."""
import argparse
from pathlib import Path, PurePosixPath
import shutil
import tarfile
import tempfile
import os
from urllib.request import urlopen

URL = "https://www.nuscenes.org/data/v1.0-mini.tgz"


def extract(archive, target):
    target = Path(target)
    target.mkdir(parents=True, exist_ok=True)
    with tarfile.open(archive, "r|*") as tar:
        for member in tar:
            parts = PurePosixPath(member.name).parts
            if not member.isfile() or ".." in parts or not parts:
                continue
            if not (parts[0] in ("maps", "v1.0-mini") or parts[:2] in
                    (("samples", "LIDAR_TOP"), ("sweeps", "LIDAR_TOP"))):
                continue
            dest = target.joinpath(*parts)
            dest.parent.mkdir(parents=True, exist_ok=True)
            with tar.extractfile(member) as src, tempfile.NamedTemporaryFile(dir=dest.parent, delete=False) as tmp:
                shutil.copyfileobj(src, tmp)
            os.replace(tmp.name, dest)
    for name in ("maps", "v1.0-mini", "samples/LIDAR_TOP", "sweeps/LIDAR_TOP"):
        if not (target / name).is_dir() or not any((target / name).iterdir()):
            raise ValueError("Incomplete mini archive: " + name)
    if not (target / "v1.0-mini/sample_annotation.json").is_file():
        raise ValueError("Missing mini annotation table")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", required=True, type=Path)
    p.add_argument("--archive", type=Path)
    p.add_argument("--url", default=URL)
    a = p.parse_args()
    if a.archive:
        extract(a.archive, a.data)
    else:
        # Check the payload early. Expired links can return HTML with HTTP 200.
        a.data.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=a.data.parent) as cache:
            archive = Path(cache) / "mini.tgz"
            try:
                with urlopen(a.url, timeout=120) as src, archive.open("wb") as dst:
                    first = src.read(2)
                    if first != b"\x1f\x8b":
                        raise ValueError("Expected gzip; download endpoint returned another file type")
                    dst.write(first)
                    shutil.copyfileobj(src, dst)
                extract(archive, a.data)
            except Exception as exc:
                raise RuntimeError("Mini download/extraction failed. Set ARCHIVE to your v1.0-mini.tar or .tgz, "
                                   "or use a current signed URL from the nuScenes download page.") from exc
    print("LiDAR, metadata and maps at", a.data.resolve())


if __name__ == "__main__":
    main()
