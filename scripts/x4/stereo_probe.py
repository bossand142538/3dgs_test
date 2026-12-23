"""Compare full calibrated stereo audits on reserved captures, including cold starts."""

import argparse
import json
import os
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from pathlib import Path
from statistics import median
from time import perf_counter

import numpy as np
import pycolmap

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from room_depth import geometry
from x4.stereo_seeds import capture


def trial(work, trial_dir, holdout, size, workers, device, loop_peers=False):
    trial_dir.mkdir()
    (trial_dir / "colmap").symlink_to(work / "colmap", target_is_directory=True)
    cmd = [
        sys.executable,
        str(HERE / "stereo_seeds.py"),
        "--work",
        str(trial_dir),
        "--size",
        str(size),
        "--audit",
        "--workers",
        str(workers),
        "--backend",
        device,
        "--holdout-from",
        str(holdout),
    ]
    if loop_peers:
        cmd.append("--loop-peers")
    start = perf_counter()
    subprocess.run(
        cmd,
        check=True,
        env={**os.environ, "OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1"},
    )
    duration = perf_counter() - start
    d = json.loads((trial_dir / "stereo-audit/metrics.json").read_text())
    if d["loop_peers"] != loop_peers:
        raise ValueError("Unexpected stereo pairing policy")
    rows = d["maps"]
    return {
        "device": device,
        "seconds": duration,
        "worker_seconds": d["wall_seconds"],
        "matcher": d["matcher"],
        "attempted": d["attempted_reference_views"],
        "accepted": len(rows),
        "cpu_maps": sum(r["matcher"] == "cpu" for r in rows),
        "coverage_pixels": sum(round(r["coverage"] * size * size) for r in rows),
        "sparse_checks": sum(r["sparse_checks"] for r in rows),
        "median_view_error": median(r["median_sparse_relative_error"] for r in rows)
        if rows
        else None,
    }


def paired_errors(views, cpu, gpu):
    """Use identical sparse observations and record disagreements on common depth pixels."""
    residuals = []
    dense = []
    maps = 0
    for view in views:
        name = Path(view.name).with_suffix(".npz")
        a, b = cpu / "stereo-audit" / name, gpu / "stereo-audit" / name
        if not (a.is_file() and b.is_file()):
            continue
        maps += 1
        with np.load(a) as first, np.load(b) as second:
            for key in ("K", "rotation", "translation"):
                if not np.array_equal(first[key], second[key]):
                    raise ValueError(f"Camera mismatch for {name}")
            da, db = first["depth"], second["depth"]
        if not np.isfinite(da).all() or not np.isfinite(db).all():
            raise ValueError("Non-finite depth")
        common = (da > 0) & (db > 0)
        dense.append(np.abs(da[common] - db[common]) / da[common])
        # geometry() is COLMAP-centred, stereo_seeds uses OpenCV centres.
        x, y = np.rint(view.sparse[:, :2] - 0.5).astype(int).T
        h, w = da.shape
        ok = (x >= 0) & (y >= 0) & (x < w) & (y < h) & (view.sparse[:, 2] > 0)
        x, y, z = x[ok], y[ok], view.sparse[ok, 2]
        observed = common[y, x]
        err = np.abs(np.stack((da[y, x], db[y, x])) - z) / z
        residuals.append(err[:, observed])
    err = np.concatenate(residuals, axis=1) if residuals else np.empty((2, 0))
    delta = np.concatenate(dense) if dense else np.empty(0)
    pairs = {
        "common_maps": maps,
        "common_sparse": int(err.shape[1]),
        "common_pixels": len(delta),
        "median_relative_depth_change": float(np.median(delta)) if len(delta) else None,
        "p90_relative_depth_change": float(np.percentile(delta, 90))
        if len(delta)
        else None,
    }
    for key, values in zip(("cpu", "gpu"), err, strict=True):
        pairs[key] = {
            "median_error": float(np.median(values)) if len(values) else None,
            "p90_error": float(np.percentile(values, 90)) if len(values) else None,
            "over_10_percent": float(np.mean(values > 0.1)) if len(values) else None,
        }
    return pairs


def verdict(cpu, gpu, paired, speedup):
    """Require useful speed and similar coverage, including the tails of the sparse residuals."""
    reasons = []
    if gpu["matcher"]["device"] == "cpu" or gpu["matcher"]["gpu_pairs"] == 0:
        reasons.append("GPU unavailable or failed validation")
    if speedup < 1.05:
        reasons.append("less than 5 percent speedup")
    if gpu["accepted"] < 0.95 * cpu["accepted"]:
        reasons.append("fewer validated reference views")
    if (
        min(
            gpu["coverage_pixels"] / max(cpu["coverage_pixels"], 1),
            gpu["sparse_checks"] / max(cpu["sparse_checks"], 1),
        )
        < 0.90
    ):
        reasons.append("reduced coverage")
    if paired["common_maps"] < 5 or paired["common_sparse"] < max(
        40, 0.30 * cpu["sparse_checks"]
    ):
        reasons.append("insufficient common observations")
    else:
        a, b = paired["cpu"], paired["gpu"]
        if (
            b["median_error"] > a["median_error"] * 1.1 + 0.001
            or gpu["median_view_error"] > cpu["median_view_error"] * 1.1 + 0.001
        ):
            reasons.append("higher median depth error")
        if (
            b["p90_error"] > a["p90_error"] * 1.2 + 0.003
            or b["over_10_percent"] > a["over_10_percent"] + 0.01
        ):
            reasons.append("higher outlier rate")
    return reasons


def micro(device, size, workers, repeats):
    """Measure just bidirectional disparity including transfers, independent of storage."""
    import cv2
    from x4.stereo_gpu import Matcher

    if size < 144 or workers < 1 or repeats < 1:
        raise ValueError("Expected size >= 144 and positive counts")
    cv2.setNumThreads(1)
    count = 64
    n = 2 * workers * repeats
    data = []
    rng = np.random.default_rng(2026)
    for i in range(n):
        ref = cv2.GaussianBlur(
            rng.integers(0, 256, (size, size), dtype=np.uint8), (5, 5), 0.8
        )
        sign = (-1) ** i
        data.append((ref, np.roll(ref, -sign * 13, axis=1), sign, count))
    result = {"size": size, "workers": workers, "pairs": n, "disparities": count}
    for backend in ("cpu", device):
        with closing(Matcher(backend)) as match, ThreadPoolExecutor(workers) as pool:
            start = perf_counter()
            outputs = list(pool.map(lambda params, fn=match: fn(*params), data))
            seconds = perf_counter() - start
            error = max(
                abs(float(np.median(left[:, count + 4 : size - count - 4])) - 13 * sign)
                for (left, _), (_, _, sign, _) in zip(outputs, data, strict=True)
            )
            result[backend] = {
                **match.report,
                "seconds": seconds,
                "ms_per_pair": 1000 * seconds / n,
                "max_median_shift_error": error,
            }
    result["speedup"] = (
        result["cpu"]["seconds"] / result[device]["seconds"]
        if result[device]["device"] == device
        else None
    )
    return result


def benchmark(
    work, output, device, size=384, workers=4, repeats=2, *, loop_peers=False
):
    work, output = work.resolve(), output.resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    sparse = work / "colmap/sparse"
    if (sparse / "0/cameras.bin").is_file():
        sparse /= "0"
    model = pycolmap.Reconstruction(str(sparse))
    views = geometry(model, (size, size))
    times = sorted({capture(v.name) for v in views if capture(v.name) % 13 == 7})
    if not times or repeats < 1 or min(size, workers) < 1:
        raise ValueError(
            "Expected positive settings and a registered block with reserved captures"
        )
    trials = []
    with tempfile.TemporaryDirectory(dir=output.parent) as tmp:
        root = Path(tmp)
        holdout = root / "holdout.json"
        holdout.write_text(json.dumps({"holdout_capture_indices": times}))
        for i in range(repeats):
            order = (device, "cpu") if i % 2 else ("cpu", device)
            for backend in order:
                folder = root / f"{backend}-{i}"
                result = trial(
                    work, folder, holdout, size, workers, backend, loop_peers
                )
                trials.append(result)
                print(json.dumps(result), flush=True)
                if result["matcher"].get("failed"):
                    break
            if trials[-1]["matcher"].get("failed"):
                break
        paired = paired_errors(views, root / "cpu-0", root / f"{device}-0")
    cpu, gpu = trials[:2]
    speedup = median(t["seconds"] for t in trials if t["device"] == "cpu") / median(
        t["seconds"] for t in trials if t["device"] == device
    )
    reasons = verdict(cpu, gpu, paired, speedup)
    if (
        any(t["matcher"].get("failed") for t in trials)
        and "GPU unavailable or failed validation" not in reasons
    ):
        reasons.append("GPU failure during repetition")
    report = {
        "device": device,
        "size": size,
        "workers": workers,
        "loop_peers": loop_peers,
        "holdout_capture_indices": times,
        "trials": trials,
        "paired": paired,
        "speedup": speedup,
        "recommended": device if not reasons else "cpu",
        "reasons": reasons,
    }
    output.write_text(json.dumps(report, allow_nan=False, indent=2) + "\n")
    print(json.dumps({k: v for k, v in report.items() if k != "trials"}), flush=True)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work", type=Path)
    parser.add_argument(
        "--micro",
        action="store_true",
        help="No source files. Time disparity and transfers only.",
    )
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--device", choices=("metal", "cuda"), required=True)
    parser.add_argument("--size", type=int, default=384)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--repeats", type=int, default=2)
    parser.add_argument(
        "--loop-peers",
        action="store_true",
        help="Include spatially nearby observations from a later pass over the route",
    )
    args = parser.parse_args()
    if args.micro:
        if args.loop_peers:
            parser.error("The synthetic --micro benchmark has no camera trajectory")
        result = micro(args.device, args.size, args.workers, args.repeats)
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
        print(json.dumps(result))
    elif args.work:
        benchmark(
            args.work,
            args.out,
            args.device,
            args.size,
            args.workers,
            args.repeats,
            loop_peers=args.loop_peers,
        )
    else:
        parser.error("Specify --work BLOCK or --micro")
