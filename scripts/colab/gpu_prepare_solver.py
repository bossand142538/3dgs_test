"""Verify Ceres linear solves and audit the backend used by PyCOLMAP 4.2.1.

COLMAP 4.2.1 estimators/global_positioning.cc always selects SPARSE_SCHUR.
estimators/bundle_adjustment_ceres.cc selects the backend by problem size
and can retry a failed CUDA solve on CPU. The Ceres version banner and COLMAP
feature-extraction CUDA support do not identify the library used for a solve.
"""

import argparse
import contextlib
import ctypes
import functools
import json
import math
import os
import re
import subprocess
import sys
from pathlib import Path

import pycolmap as pc

PINNED = "4.2.1"
SOLVERS = {"dense": "DENSE_SCHUR", "sparse": "SPARSE_SCHUR"}
SUCCESS = {"CONVERGENCE", "NO_CONVERGENCE", "USER_SUCCESS"}


def full_report_evidence(report):
    """Read the Used column and linear algebra line, which Ceres emits for that solver."""
    solver = re.search(
        r"^Linear solver[ \t]+([A-Z_]+)[ \t]+([A-Z_]+)[ \t]*$", report, re.MULTILINE
    )
    steps = re.search(
        r"^[ \t]+Linear solver[ \t]+[-+.\deE]+[ \t]+\((\d+)\)", report, re.MULTILINE
    )
    end = re.search(r"^Termination:[ \t]+([A-Z_]+)", report, re.MULTILINE)
    used = solver[2] if solver else None
    kind = {
        "DENSE_SCHUR": "Dense",
        "DENSE_QR": "Dense",
        "DENSE_NORMAL_CHOLESKY": "Dense",
        "SPARSE_SCHUR": "Sparse",
        "SPARSE_NORMAL_CHOLESKY": "Sparse",
    }.get(used)
    lib = (
        re.search(
            rf"^{kind} linear algebra library[ \t]+([\w.-]+)", report, re.MULTILINE
        )
        if kind
        else None
    )
    library = lib[1].upper() if lib else None
    n = int(steps[1]) if steps else 0
    termination = end[1] if end else None
    backend = "unverified"
    if n > 0 and termination in SUCCESS:
        if (kind, library) in {
            ("Dense", "CUDA"),
            ("Sparse", "CUDA_SPARSE"),
            ("Sparse", "CUDSS"),
        }:
            backend = "cuda"
        elif library in {
            "EIGEN",
            "LAPACK",
            "SUITE_SPARSE",
            "CX_SPARSE",
            "ACCELERATE_SPARSE",
            "EIGEN_SPARSE",
        }:
            backend = "cpu"
    return {
        "backend": backend,
        "solver": used,
        "library": library,
        "linear_solves": n,
        "termination": termination,
    }


def small_solve(kind):
    """Run the same Ceres BA entry point as global mapping on a perturbed multi-view problem."""
    scene = pc.synthesize_dataset(
        pc.SyntheticDatasetOptions(
            num_rigs=1,
            num_cameras_per_rig=1,
            num_frames_per_rig=8,
            num_points3D=72,
            track_length=6,
        )
    )
    for pid in scene.point3D_ids():
        pt = scene.point3D(pid)
        pt.xyz = pt.xyz + [0.012, -0.018, 0.006]
    config = pc.BundleAdjustmentConfig()
    for iid in scene.reg_image_ids():
        config.add_image(iid)
    config.fix_gauge(pc.BundleAdjustmentGauge.TWO_CAMS_FROM_WORLD)
    options = pc.BundleAdjustmentOptions()
    options.print_summary = False
    ceres = options.ceres
    ceres.use_gpu = True
    ceres.min_num_images_gpu_solver = 1
    ceres.auto_select_solver_type = False
    so = ceres.solver_options
    so.linear_solver_type = getattr(type(so.linear_solver_type), SOLVERS[kind])
    so.max_num_iterations = 8
    so.num_threads = 1
    solver = pc.create_default_bundle_adjuster(options, config, scene)
    summary = solver.solve().ceres_summary
    full = summary.FullReport()
    ev = full_report_evidence(full)
    cost_ok = (
        math.isfinite(summary.final_cost)
        and 0 <= summary.final_cost < summary.initial_cost
    )
    verified = (
        ev["backend"] == "cuda"
        and ev["solver"] == SOLVERS[kind]
        and summary.IsSolutionUsable()
        and summary.num_linear_solves > 0
        and cost_ok
    )
    return {
        **ev,
        "cuda_verified": bool(verified),
        "full_report": full,
        "initial_cost": float(summary.initial_cost),
        "final_cost": float(summary.final_cost),
        "usable": bool(summary.IsSolutionUsable()),
    }


def probe():
    """Test once per worker process and visible-device selection."""
    return _probe(os.getpid(), os.environ.get("CUDA_VISIBLE_DEVICES"))


@functools.lru_cache(maxsize=4)
def _probe(worker_pid, visible_devices):
    """The process ID distinguishes a forked worker from its parent."""
    report = {
        "pycolmap": pc.__version__,
        "cuda_visible_devices": visible_devices,
        "worker_pid": worker_pid,
        "colmap_cuda_compiled": bool(pc.has_cuda),
        "tests": {},
    }
    for kind in SOLVERS:
        if pc.__version__.split("+", 1)[0] != PINNED:
            report["tests"][kind] = {
                "cuda_verified": False,
                "error": "Unsupported PyCOLMAP version",
            }
            continue
        try:
            run = subprocess.run(
                [sys.executable, str(Path(__file__).resolve()), "--single", kind],
                capture_output=True,
                text=True,
                timeout=45,
                check=False,
            )
            if run.returncode:
                report["tests"][kind] = {
                    "cuda_verified": False,
                    "returncode": run.returncode,
                    "error": run.stderr[-1600:],
                }
                continue
            candidate = json.loads(run.stdout)
            if run.stderr.strip():
                candidate["native_messages"] = run.stderr[-1600:]
            report["tests"][kind] = candidate
        except (OSError, ValueError, subprocess.TimeoutExpired) as exc:
            report["tests"][kind] = {"cuda_verified": False, "error": str(exc)}
    return report


def configure_global(options, max_images, report):
    """Set optional native-solver flags and return *requests*, not a claim of GPU usage."""
    ba = options.mapper.bundle_adjustment.ceres
    gp = options.mapper.global_positioning
    ba.use_gpu = gp.use_gpu = False
    verified = {}
    for kind, required_solver in SOLVERS.items():
        item = report.get("tests", {}).get(kind, {})
        ev = full_report_evidence(item.get("full_report", ""))
        verified[kind] = (
            report.get("pycolmap") == pc.__version__
            and pc.__version__.split("+", 1)[0] == PINNED
            and report.get("cuda_visible_devices")
            == os.environ.get("CUDA_VISIBLE_DEVICES")
            and item.get("cuda_verified") is True
            and ev["backend"] == "cuda"
            and ev["solver"] == required_solver
        )
    gp.use_gpu = bool(verified["sparse"] and max_images >= gp.min_num_images_gpu_solver)
    expected = "cpu"
    if max_images >= ba.min_num_images_gpu_solver:
        if verified["sparse"]:
            ba.use_gpu = True
            if verified["dense"]:
                ba.auto_select_solver_type = True
                expected = "native_auto"
            else:
                # A sparse-only probe authorizes precisely the tested direct sparse path.
                ba.auto_select_solver_type = False
                so = ba.solver_options
                so.linear_solver_type = getattr(
                    type(so.linear_solver_type), SOLVERS["sparse"]
                )
                expected = "sparse_cuda"
        elif verified["dense"] and max_images <= 512:
            # Windowed X4 problems can have ~400 images. Permit direct dense CUDA here,
            # while retaining the native 50-image dense limit for any internal CPU retry.
            ba.use_gpu = True
            ba.auto_select_solver_type = True
            ba.max_num_images_direct_dense_gpu_solver = max(
                ba.max_num_images_direct_dense_gpu_solver, max_images
            )
            expected = "dense_cuda"
    return {
        "max_images": int(max_images),
        "probe_verified": verified,
        "global_positioning_request": "sparse_cuda" if gp.use_gpu else "cpu",
        "bundle_adjustment_request": expected,
        "execution": "requires_native_full_report",
    }


def flush_streams():
    sys.stdout.flush()
    sys.stderr.flush()
    ctypes.CDLL(None).fflush(None)


@contextlib.contextmanager
def record_global(path):
    """Capture C++ solver reports around one global_mapping call in its dedicated worker."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    log = pc.logging
    changes = {"minloglevel": 0, "logtostderr": True, "verbose_level": 3}
    if hasattr(log, "logtostdout"):
        changes["logtostdout"] = False
    saved = {k: getattr(log, k) for k in changes}
    with path.open("wb") as stream, contextlib.ExitStack() as stack:
        flush_streams()
        for fd in (1, 2):
            original = os.dup(fd)
            stack.callback(os.close, original)
            stack.callback(os.dup2, original, fd)
            os.dup2(stream.fileno(), fd)
        try:
            for key, value in changes.items():
                setattr(log, key, value)
            yield
        finally:
            flush_streams()
            for key, value in saved.items():
                setattr(log, key, value)


_NATIVE = re.compile(r"^[IWEF]\d{4,8}\s.*?\s([^ /:\]]+\.(?:cc|cpp|cu)):\d+\]")
_SOURCES = {
    "global_positioning.cc": "global_positioning",
    "bundle_adjustment_ceres.cc": "bundle_adjustment",
}


def audit_global(path):
    """Classify native FullReports by their originating source; missing reports stay unverified."""
    stages = {s: [] for s in _SOURCES.values()}
    fallback = []
    seconds = {}
    phase_names = {
        "Rotation averaging": "pose_rotation",
        "Track establishment": "pose_tracks",
        "Global positioning": "pose_position",
        "Iterative bundle adjustment": "pose_adjustment",
        "Iterative retriangulation and refinement": "pose_retriangulation",
    }
    stage, buf = None, []

    def finish():
        if stage and buf:
            stages[stage].append(full_report_evidence("".join(buf)))

    with Path(path).open(errors="replace") as f:
        for line in f:
            phase = re.search(r"global_mapper\.cc:\d+\] ([a-zA-Z ]+) done in ([\d.]+) seconds", line)
            if phase and phase[1] in phase_names:
                key = phase_names[phase[1]]
                seconds[key] = seconds.get(key, 0.0) + float(phase[2])
            header = _NATIVE.match(line)
            if header:
                finish()
                stage = _SOURCES.get(header[1])
                buf = []
                if len(fallback) < 8 and any(
                    word in line.lower()
                    for word in ("falling back", "retrying with cpu")
                ):
                    fallback.append(line.strip()[:450])
            if stage and ("Solver Summary (v " in line or buf):
                buf.append(
                    line[line.index("Solver Summary (v ") :] if not buf else line
                )
    finish()
    result = {"native_fallback_messages": fallback, "stage_seconds": seconds}
    for stage, entries in stages.items():
        counts = {
            backend: sum(x["backend"] == backend for x in entries)
            for backend in ("cpu", "cuda", "unverified")
        }
        used = {x["backend"] for x in entries if x["backend"] in {"cpu", "cuda"}}
        label = "mixed_cuda_cpu" if len(used) > 1 else next(iter(used), "unverified")
        result[stage] = {
            "observed_backend": label,
            "report_counts": counts,
            "reports": entries,
        }
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument(
        "--probe",
        action="store_true",
        help="Run dense and sparse Ceres GPU verification",
    )
    mode.add_argument("--single", choices=tuple(SOLVERS), help=argparse.SUPPRESS)
    mode.add_argument("--audit", type=Path, help="Read captured native Ceres reports")
    args = parser.parse_args()
    answer = (
        small_solve(args.single)
        if args.single
        else (audit_global(args.audit) if args.audit else probe())
    )
    print(json.dumps(answer, indent=None if args.single else 2, allow_nan=False))
