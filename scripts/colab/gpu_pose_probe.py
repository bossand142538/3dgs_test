"""Benchmark global pose estimation against native PyCOLMAP using a fixed match database."""

from __future__ import annotations

import argparse
import json
import re
import shutil
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import pycolmap as pc

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from gpu_pose_mapping import mapping
from gpu_pose_policy import BACKENDS
from gpu_prepare_solver import record_global
from large_job import digest, put_json


def check_kernel(device="cuda"):
    import torch
    from gpu_pose_schur import Graph

    rng = np.random.default_rng(173)
    ids = np.repeat(np.arange(8), [2, 3, 4, 5, 7, 8, 9, 3])
    cameras = rng.integers(0, 10, size=len(ids))
    graph = Graph(ids, cameras, 10, device)
    errors = {}
    for width in (3, 6):
        x = rng.normal(size=(len(ids), width, 3))
        blocks = np.zeros((10, width, 8, 3))
        np.add.at(blocks, (cameras, slice(None), ids), x)
        full = blocks.reshape(10 * width, -1)
        inputs = torch.as_tensor(x, device=device)
        found = graph.product(inputs, inputs).cpu().numpy()
        error = float(np.max(np.abs(full @ full.T - found)))
        if not error < 1e-9:
            raise ValueError(
                f"Schur product failed its double precision check: {error}"
            )
        errors[str(width)] = error
    return errors


def details(model):
    return {
        "frames": model.num_reg_frames(),
        "points": model.num_points3D(),
        "observations": model.compute_num_observations(),
        "error_px": model.compute_mean_reprojection_error(),
    }


def cameras(model, projected=False):
    """The two middle virtual cameras share each physical lens's optical frame."""
    result = {}
    for im in model.images.values():
        if not im.has_pose:
            continue
        path = Path(im.name)
        lens = path.parent.name
        if projected:
            if lens not in ("a_mid", "b_mid"):
                continue
            lens = lens[0]
        k = int(path.stem.split("_")[-1])
        if (lens, k) in result:
            raise ValueError("Repeated lens and capture index")
        result[lens, k] = (
            im.projection_center(),
            im.cam_from_world().rotation.matrix(),
        )
    return result


def compare(reference, candidate, recorded=None):
    before, after = recorded or details(reference), details(candidate)
    first, second = (
        cameras(reference, projected=recorded is not None),
        cameras(candidate),
    )
    same = sorted(set(first) & set(second))
    if len(same) < 6:
        raise ValueError("Too few common cameras")
    a, b = [np.stack([models[key][0] for key in same]) for models in (first, second)]
    sim = pc.estimate_sim3d(b, a)
    if sim is None:
        raise ValueError("Degenerate camera alignment")
    diameter = np.linalg.norm(np.ptp(a, axis=0))
    centers = np.linalg.norm(sim * b - a, axis=1) / max(diameter, 1e-12)
    m = sim.rotation.matrix()
    delta = np.stack([first[k][1] @ m @ second[k][1].T for k in same])
    angles = np.degrees(
        np.arccos(np.clip((delta.trace(axis1=1, axis2=2) - 1) / 2, -1, 1))
    )
    checks = {
        "coverage": set(first) <= set(second),
        "points": after["points"] >= 0.97 * before["points"],
        "observations": after["observations"] >= 0.97 * before["observations"],
        "reprojection": after["error_px"] <= min(1.3, before["error_px"] * 1.02 + 0.01),
        "centers": np.percentile(centers, 95) <= 0.003,
        "rotations": np.percentile(angles, 95) <= 0.3,
    }
    return {
        "common_views": len(same),
        "center_p95_fraction_of_span": float(np.percentile(centers, 95)),
        "rotation_p95_deg": float(np.percentile(angles, 95)),
        "passed": bool(all(checks.values())),
        "checks": {k: bool(v) for k, v in checks.items()},
    }


def database_digest(path):
    """Never label results paired while there are uncommitted SQLite pages."""
    for suffix in ("-wal", "-journal"):
        sidecar = path.with_name(path.name + suffix)
        if sidecar.exists() and sidecar.stat().st_size:
            raise ValueError(
                "Close the matcher and checkpoint SQLite before comparing pose solvers"
            )
    return digest(path)


def trial_database(source, folder, expected):
    """PyCOLMAP opens SQLite read/write, even to consume existing matches."""
    target = folder / "matches.db"
    with source.open("rb") as original, target.open("xb") as copy:
        shutil.copyfileobj(original, copy, length=8 << 20)
    if database_digest(target) != expected or database_digest(source) != expected:
        raise ValueError("Match database changed before a paired trial")
    return target


def validate_reference(before, report):
    if (
        not report.get("database_sha256")
        or before.get("database_sha256") != report["database_sha256"]
    ):
        raise ValueError("Different or unverified match database")
    if any(before[k] != report[k] for k in ("hardware", "pycolmap", "threads")):
        raise ValueError("Different probe host, version, or number of threads")
    native = [t for t in before["trials"] if t["method"] == "native"]
    if len(native) != 1:
        raise ValueError("Select one native run with matching projected cameras")
    return native[0]


def model_files(root):
    return {
        name + ".bin": digest(root / (name + ".bin"))
        for name in ("cameras", "frames", "rigs", "images", "points3D")
    }


def read_native_model(folder, reference):
    actual = model_files(folder)
    if actual != reference.get("model_sha256"):
        raise ValueError(
            "Changed native reference files or missing --save-native checksums"
        )
    model = pc.Reconstruction(folder)
    metrics = details(model)
    if any(
        metrics[k] != reference[k] for k in ("frames", "points", "observations")
    ) or not np.isclose(metrics["error_px"], reference["error_px"], rtol=0, atol=1e-8):
        raise ValueError("Native reference statistics do not match the saved trial")
    return model, actual


def trial_verdict(tests, name):
    """Require all geometric checks, even when timing several GPU repeats."""
    current = [t for t in tests if t["method"] == name]
    before = [t["seconds"] for t in tests if t["method"] == "native"]
    speedup = float(np.median(before) / np.median([t["seconds"] for t in current]))
    checks = [t["comparison"] for t in current]
    result = next((test for test in checks if not test["passed"]), checks[-1])
    return {
        "comparison": result,
        "speedup": speedup,
        "repeats": len(current),
        "passed": result["passed"] and speedup > 1.05,
    }


def probe(args):
    if not args.db.is_file():
        raise FileNotFoundError(args.db)
    db_sha256 = database_digest(args.db)
    reference_path = args.native_model or args.projected
    if (
        bool(args.reference) != bool(reference_path)
        or ("native" in args.order and args.order[0] != "native")
        or args.order.count("native") > 1
        or (
            args.save_native
            and ("native" not in args.order or args.save_native.exists())
        )
    ):
        raise ValueError(
            "Use one native run first, or a verified stored reference; save into a new directory"
        )
    if args.out.resolve() in {
        path.resolve() for path in (args.reference, args.db) if path is not None
    }:
        raise ValueError("Keep probe output separate from the reference and database")
    # Invalidate an earlier result at this path before the first CUDA check.
    # A timeout between repeats must never enable the first, faster trial.
    put_json(args.out, {"complete": False})
    start = time.monotonic()
    import torch

    if not torch.cuda.is_available():
        raise RuntimeError("Requires a CUDA device")
    report = {
        "complete": False,
        "order": list(args.order),
        "hardware": torch.cuda.get_device_name(),
        "database_sha256": db_sha256,
        "pycolmap": pc.__version__,
        "kernel_abs_error": check_kernel(),
        "threads": args.threads,
        "warmup_seconds": time.monotonic() - start,
        "trials": [],
    }
    print(json.dumps(report), flush=True)
    with tempfile.TemporaryDirectory(dir=args.temp) as tmp:
        scratch = Path(tmp)
        images = args.images or scratch / "no-colors"
        images.mkdir(exist_ok=True)
        best = {}
        recorded = None
        if args.reference is not None:
            if "native" in args.order:
                raise ValueError("An earlier native trial requires a GPU-only order")
            before = json.loads(args.reference.read_text())
            native = validate_reference(before, report)
            if args.native_model:
                best["native"], native["model_sha256"] = read_native_model(
                    args.native_model, native
                )
            else:
                recorded = native
                best["native"] = pc.Reconstruction(args.projected)
                if (
                    len(cameras(best["native"], projected=True))
                    != 2 * recorded["frames"]
                ):
                    raise ValueError("Native and projected image counts disagree")
            report["trials"].append(native)
            report["reused_native_trial"] = True
        for name in args.order:
            profile = {"method": name}
            config = pc.GlobalPipelineOptions(num_threads=args.threads, random_seed=21)
            config.mapper.bundle_adjustment.refine_focal_length = False
            config.mapper.bundle_adjustment.refine_extra_params = False
            config.mapper.bundle_adjustment.ceres.use_gpu = False
            config.mapper.global_positioning.use_gpu = False
            dest = scratch / str(len(report["trials"]))
            dest.mkdir()
            log = dest / "trace.log"
            # Give every solver the same starting bytes. Keep copying and
            # digest verification outside the solver clock.
            db = trial_database(args.db, dest, db_sha256)
            start = time.monotonic()
            with record_global(log):
                if name == "native":
                    models = pc.global_mapping(db, images, dest, config)
                else:
                    models = mapping(
                        db,
                        images,
                        dest,
                        config,
                        profile=profile,
                        bundle=BACKENDS[name],
                    )
            profile["seconds"] = time.monotonic() - start
            db.unlink()
            if name == "native":
                profile["phases"] = {
                    key: float(t)
                    for key, t in re.findall(
                        r"global_mapper\.cc:\d+\] ([a-zA-Z ]+) done in ([\d.]+) seconds",
                        log.read_text(errors="replace"),
                    )
                }
            model = max(models.values(), key=lambda m: m.num_reg_frames())
            best[name] = model
            profile.update(details(model))
            if name == "native" and args.save_native:
                args.save_native.mkdir(parents=True)
                model.write(args.save_native)
                profile["model_sha256"] = model_files(args.save_native)
            report["trials"].append(profile)
            if "native" in best and name != "native":
                profile["comparison"] = compare(best["native"], best[name], recorded)
                verdict = trial_verdict(report["trials"], name)
                report.update(verdict)
                report.setdefault("variants", {})[name] = verdict
            if database_digest(args.db) != db_sha256:
                raise ValueError("Match database changed during a paired trial")
            put_json(args.out, report)
            print(json.dumps(profile), flush=True)
    report["complete"] = True
    put_json(args.out, report)
    print(json.dumps(report.get("comparison")), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--db", type=Path, required=True)
    parser.add_argument("--images", type=Path)
    parser.add_argument("--temp", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--threads", type=int, default=8)
    parser.add_argument(
        "--reference",
        type=Path,
        help="Reuse a native trial from the identical match database",
    )
    parser.add_argument(
        "--save-native", type=Path, help="Save the raw native baseline for repeat tests"
    )
    cameras_arg = parser.add_mutually_exclusive_group()
    cameras_arg.add_argument(
        "--native-model", type=Path, help="Raw native model matching --reference"
    )
    cameras_arg.add_argument(
        "--projected", type=Path, help="Calibrated colmap/sparse from that native solve"
    )
    parser.add_argument(
        "--order",
        nargs="+",
        choices=["native", *BACKENDS],
        default=["native", "cuda"],
    )
    probe(parser.parse_args())
