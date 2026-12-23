"""GPU-first calibrated preparation with measured acceleration for long X4 recordings."""

import contextlib
import hashlib
import json
import os
import re
import subprocess
import tempfile
import time
from functools import partial
from pathlib import Path

import gpu_prepare_projection as projection
import gpu_prepare_solver as ceres
import large_prepare as base
import pycolmap as pc
from large_prepare_media import decode_select


@contextlib.contextmanager
def feature_log(path):
    # Record native backend selection without enabling expensive debug-level diagnostics.
    with path.open("wb") as output, contextlib.ExitStack() as stack:
        ceres.flush_streams()
        for fd in (1, 2):
            saved = os.dup(fd)
            stack.callback(os.close, saved)
            stack.callback(os.dup2, saved, fd)
            os.dup2(output.fileno(), fd)
        try:
            yield
        finally:
            ceres.flush_streams()


def observed_sift(path):
    backends, evidence = set(), []
    with path.open(errors="replace") as file:
        for line in file:
            if "SIFT" in line.upper() and "CREATING" in line.upper():
                if len(evidence) < 4:
                    evidence.append(line.strip()[-300:])
                if re.search(r"\b(?:CUDA|GPU)\b", line, re.IGNORECASE):
                    backends.add("cuda")
                if re.search(r"\bCPU\b", line, re.IGNORECASE):
                    backends.add("cpu")
    return {
        "backend": "+".join(sorted(backends)) or "unverified",
        "native_messages": evidence,
    }


def hardware():
    try:
        return subprocess.check_output(
            [
                "nvidia-smi",
                "--query-gpu=name,uuid,driver_version,memory.total",
                "--format=csv,noheader",
            ],
            text=True,
            timeout=5,
        ).strip()
    except (OSError, subprocess.SubprocessError):
        return None


def adequate(models, num_captures):
    for model in models.values():
        if model.num_points3D() < 100:
            continue
        registered = sum(
            i.has_pose and i.name.startswith("a/") for i in model.images.values()
        )
        if (
            registered >= 0.95 * num_captures
            and model.compute_mean_reprojection_error() <= 1.3
        ):
            return True
    return False


def gpu_window(source, work, window, probe_data, lenses, options, device, threads):
    started = time.perf_counter()
    i = window[0]
    timings = {}
    profile = {
        "hardware": hardware(),
        "pycolmap": pc.__version__,
        "sift": {},
        "mapping_runs": [],
        "projection": [],
        "segmentation": {
            "model": "DeepLabV3 ResNet50",
            "device": device.name,
            "autocast_fp16": device == pc.Device.cuda,
        },
    }
    log_dir = work / "gpu_profiles" / f"{i:03d}"
    log_dir.mkdir(parents=True, exist_ok=True)
    native = device == pc.Device.cuda
    solver = {}
    if native and options.ba_device == "auto":
        start = time.perf_counter()
        solver = ceres.probe()
        timings["ceres_probe"] = round(time.perf_counter() - start, 3)
        base.atomic_json(log_dir / "ceres_probe.json", solver)
    profile["verified_ceres"] = {
        k: v["cuda_verified"] for k, v in solver.get("tests", {}).items()
    }

    def stage(name, fn, *args, **kwargs):
        print(f"Window {i}, starting {name}", flush=True)
        start = time.perf_counter()
        try:
            if name in ("feature_extraction", "feature_matching", "rescue_matching"):
                path = log_dir / (name + ".log")
                try:
                    with feature_log(path):
                        result = fn(*args, **kwargs)
                finally:
                    profile["sift"][name] = observed_sift(path)
                    print(f"{name}: {profile['sift'][name]}", flush=True)
                return result
            return fn(*args, **kwargs)
        finally:
            elapsed = time.perf_counter() - start
            timings[name] = round(timings.get(name, 0) + elapsed, 3)
            print(f"Window {i}, {name} {elapsed:.2f}s", flush=True)

    def mapping(root, frames, threads):
        def global_runner(db, images, folder, config):
            attempts = profile["mapping_runs"]

            def solve(label, dest, request):
                start = time.perf_counter()
                log = log_dir / f"mapping-{len(attempts)}.log"
                result = {"attempt": label, "request": request}
                attempts.append(result)
                try:
                    with ceres.record_global(log):
                        return pc.global_mapping(db, images, dest, config)
                finally:
                    audit = ceres.audit_global(log)
                    result["audit"] = audit
                    result["seconds"] = round(time.perf_counter() - start, 3)
                    print(
                        f"Global pose solve: positioning={audit['global_positioning']['observed_backend']}, "
                        f"bundle adjustment={audit['bundle_adjustment']['observed_backend']}, {result['seconds']}s",
                        flush=True,
                    )

            request = ceres.configure_global(config, 2 * len(frames), solver)
            if native and options.ba_device == "auto":
                import gpu_pose_policy

                try:
                    from x4.stereo_cuda import device_name

                    # nvidia-smi lists physical devices, including hidden devices.
                    active = device_name()
                except (ImportError, RuntimeError, OSError):
                    active = None
                profile["active_gpu"] = active
                method = gpu_pose_policy.choose(active, pc.__version__, len(frames))
                if method != "native":
                    # Keep native Ceres reports separate from the custom CUDA stages.
                    # A native CPU solve is always available for a rejected GPU candidate.
                    log = log_dir / f"mapping-{len(attempts)}.log"
                    result = {"attempt": "calibrated_" + method, "pose": {}}
                    attempts.append(result)
                    start = time.perf_counter()
                    try:
                        with ceres.record_global(log):
                            fast = gpu_pose_policy.run(
                                method, db, images, folder, config, result["pose"]
                            )
                        supported = adequate(fast, len(frames)) and any(
                            m.num_points3D() >= 20 * len(frames)
                            and m.compute_num_observations() >= 100 * len(frames)
                            and m.num_reg_frames() >= 0.95 * len(frames)
                            and m.compute_mean_reprojection_error() <= 1.3
                            for m in fast.values()
                        )
                        result["accepted"] = supported
                        if supported:
                            return fast
                        result["error"] = "Insufficient calibrated support"
                    except (
                        ImportError,
                        OSError,
                        ValueError,
                        KeyError,
                        RuntimeError,
                        TypeError,
                        ArithmeticError,
                        MemoryError,
                    ) as exc:
                        result["error"] = str(exc)[:700]
                    finally:
                        result["audit"] = ceres.audit_global(log)
                        result["seconds"] = round(time.perf_counter() - start, 3)
                        print(
                            f"X4 {method} pose solver: {result['seconds']} s, "
                            f"{result.get('error', 'accepted')}",
                            flush=True,
                        )
            use_cuda = (
                config.mapper.global_positioning.use_gpu
                or config.mapper.bundle_adjustment.ceres.use_gpu
            )
            if not use_cuda:
                return solve("cpu", folder, request)
            try:
                fast = solve("verified_cuda_requested", folder, request)
            except (ValueError, RuntimeError) as exc:
                attempts[-1]["error"] = str(exc)[:700]
                fast = {}
            if adequate(fast, len(frames)):
                return fast
            # Keep usable models from both paths; normal downstream coverage/error selection
            # and incremental recovery apply to the union, including disconnected submodels.
            request = ceres.configure_global(config, 2 * len(frames), {})
            with tempfile.TemporaryDirectory(
                dir=folder.parent, prefix="global-cpu-retry-"
            ) as scratch:
                try:
                    fallback = solve("cpu_quality_retry", Path(scratch), request)
                except (RuntimeError, ValueError) as exc:
                    attempts[-1]["error"] = str(exc)[:700]
                    if not fast:
                        raise
                    fallback = {}
            return {k: m for k, m in enumerate([*fast.values(), *fallback.values()])}

        def recover(root, threads):
            profile["incremental_recovery_calls"] = (
                profile.get("incremental_recovery_calls", 0) + 1
            )
            return stage("incremental_cpu", base.map_cameras, root, threads)

        return base.calibrated_models(root, frames, threads, global_runner, recover)

    projector = partial(
        projection.project,
        mode=options.projection if native else "cpu",
        report=profile["projection"],
    )
    early = None
    if native and projection.concurrent_enabled(
        work,
        profile["hardware"],
        threads,
        options.projection,
        captures=window[4] - window[3] + 1,
        side=options.view_size,
    ):
        profile["early_projection"] = {}
        early = partial(
            projection.overlap,
            mode=options.projection,
            report=profile["projection"],
            trace=profile["early_projection"],
        )
    decoder = partial(
        decode_select,
        verify_hw_frames=True,
        timing=timings,
        offset_seconds=getattr(options, "start_seconds", 0.0),
        duration_seconds=getattr(options, "duration_seconds", None),
        studio_selection=getattr(options, "input_kind", None) == "x4",
    )
    row = base.window_poses(
        source,
        work,
        window,
        probe_data,
        lenses,
        options,
        device,
        threads,
        stage=stage,
        mapping=mapping,
        projector=projector,
        decoder=decoder,
        preproject=early,
    )
    profile["segmentation"].update(row.pop("mask_profile", {}))
    if overlap := profile.get("early_projection"):
        # The blocking projection timer contains the wait and final track remap.
        # Add just the earlier image time, once per window.
        timings["projection"] = round(
            timings["projection"] + overlap["overlapped_seconds"], 3
        )
    observed = set()
    for attempt in profile["mapping_runs"]:
        pose = attempt.get("pose", {})
        accelerated = any(
            c.get("positioning", {}).get("device", "").startswith("cuda")
            for c in pose.get("components", [])
        ) or any(
            solve["device"].startswith("cuda")
            for call in pose.get("bundle", [])
            for solve in call["solves"]
        )
        if attempt.get("accepted") and accelerated:
            observed.add("cuda")
            # Rotation averaging and retriangulation remain native CPU steps.
            observed.add("cpu")
        for k in ("global_positioning", "bundle_adjustment"):
            observed.update(
                backend
                for backend, n in attempt["audit"][k]["report_counts"].items()
                if backend in ("cpu", "cuda") and n
            )
    if profile.get("incremental_recovery_calls"):
        observed.add("cpu")
        profile["incremental_recovery_backend"] = "cpu"
    row["mapping_device"] = "+".join(sorted(observed)) or "unverified"
    row["gpu_profile"] = profile
    row["stage_seconds"] = timings
    row["elapsed_seconds"] = round(time.perf_counter() - started, 2)
    row["source"] = source.name
    row["input_bytes"] = source.stat().st_size
    with source.open("rb") as file:
        file.seek(max(0, row["input_bytes"] - (1 << 20)))
        row["tail_sha256"] = hashlib.sha256(file.read()).hexdigest()
    base.atomic_json(log_dir / "window.json", row)
    return row


def main():
    parser = base.make_parser(__doc__)
    parser.set_defaults(sfm_device="cuda")
    parser.add_argument(
        "--projection",
        choices=["auto", "cuda", "cpu"],
        default="auto",
        help="Auto uses timed native CUDA remapping only after exact OpenCV parity.",
    )
    parser.add_argument(
        "--ba-device",
        choices=["auto", "cpu"],
        default="auto",
        help="Auto uses a measured X4 CUDA solver or a verified Ceres backend, with CPU fallback.",
    )
    parser.add_argument(
        "--benchmark-against", type=Path, help="Prior run's matching window JSON."
    )
    args = base.parse_args(parser)
    base.execute(args, gpu_window)
    if args.benchmark_against:
        from gpu_prepare_benchmark import compare

        reference = json.loads(args.benchmark_against.read_text())
        settings_path = args.benchmark_against.parent.parent / "settings.json"
        if settings_path.is_file():
            settings = json.loads(settings_path.read_text())
            for key in ("source", "input_bytes", "tail_sha256"):
                if key in settings:
                    reference.setdefault(key, settings[key])
        cache = (
            (args.drive / "prepared-043")
            if args.drive
            else (args.work / "prepared-cache")
        )
        i = int(reference["window"])
        candidate = json.loads((cache / "windows" / f"{i:03d}.json").read_text())
        result = compare(candidate, reference)
        dest = (args.drive or args.work) / "gpu_profiles" / f"benchmark-{i:03d}.json"
        base.atomic_json(dest, result)
        print(f"Pose benchmark: {dest}", flush=True)


if __name__ == "__main__":
    main()
