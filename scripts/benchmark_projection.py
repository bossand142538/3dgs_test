"""Time and verify the full X4 projector, including I/O, on a prepared Mac job."""

import argparse
import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

PROJECT = Path(__file__).resolve().parent / "x4/project_views.py"


def measure(work):
    """Run in fresh directories so a missing or stale output cannot pass the byte check."""
    measurements = []
    count = len(list((work / "raw/a").glob("*.jpg")))
    if count == 0 or len(list((work / "raw/b").glob("*.jpg"))) != count:
        raise ValueError("Expected two lenses with equal numbers of frames")
    for backend in ("cpu", "metal", "metal", "cpu"):
        with TemporaryDirectory(dir=work, prefix="projector-test-") as tmp:
            root = Path(tmp)
            for name in ("sfm", "raw", "moving", "sampling.json"):
                (root / name).symlink_to(work / name)
            start = perf_counter()
            out = subprocess.check_output(
                [sys.executable, "-u", PROJECT, "both", root],
                env={**os.environ, "SPLAT_X4_PROJECTOR": backend},
                text=True,
            )
            elapsed = perf_counter() - start
            files = sorted(p for p in (root / "colmap").glob("*/*/*") if p.is_file())
            hashes = {
                str(p.relative_to(root)): hashlib.sha256(p.read_bytes()).hexdigest() for p in files
            }
            digest = hashlib.sha256(json.dumps(hashes, sort_keys=True).encode()).hexdigest()
            if len(files) != count * 20 or (measurements and digest != measurements[0]["digest"]):
                raise ValueError(f"Projection produced missing or different files on {backend}")
            measurements.append(
                {
                    "backend": backend,
                    "seconds": elapsed,
                    "details": out,
                    "files": len(files),
                    "digest": digest,
                }
            )
            print(backend, elapsed, digest, flush=True)
    return measurements


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("work", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Choose a new JSON output path")
    results = measure(args.work.resolve())
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x") as output:
        json.dump(results, output, indent=2)
        output.write("\n")
