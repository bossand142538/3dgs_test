"""Calibrated dual-lens mapping with an optional global seed and incremental repair."""

import subprocess
from pathlib import Path
from time import perf_counter

import pycolmap as pc
from x4.rig_validation import paired_frames

METHODS = ("incremental", "global", "hybrid")


def largest(folder):
    """A resumed COLMAP model can be at the root or in a numbered child."""
    choices = [p for p in (folder, *sorted(folder.iterdir())) if (p / "images.bin").is_file()]
    if not choices:
        raise ValueError(f"No registered rig in {folder}")
    return max(choices, key=lambda p: pc.Reconstruction(p).num_reg_frames())


def solve(binary, database, images, dest, method, count, *, seed=21, sparse=True):
    """Write isolated candidates. Never extend the reference or a previous method's output."""
    if method not in METHODS:
        raise ValueError(f"Unknown mapper: {method}")
    dest = Path(dest)
    dest.mkdir(parents=True)
    timings = {}
    args = ["--database_path", database, "--image_path", images]
    inc = [
        "--Mapper.num_threads",
        "8",
        "--Mapper.random_seed",
        str(seed),
        "--Mapper.ba_refine_sensor_from_rig",
        "1",
        "--Mapper.ba_refine_focal_length",
        "0",
        "--Mapper.ba_refine_extra_params",
        "0",
        "--Mapper.ba_global_frames_ratio",
        "1.25",
        "--Mapper.ba_global_points_ratio",
        "1.3",
        "--Mapper.ba_global_max_num_iterations",
        "35",
        "--Mapper.ba_global_max_refinements",
        "2",
    ]
    if sparse:
        inc.extend(["--Mapper.ba_max_num_images_direct_sparse_cpu_solver", "2000"])
    glob = [
        "--GlobalMapper.num_threads",
        "8",
        "--GlobalMapper.random_seed",
        str(seed),
        "--GlobalMapper.ba_refine_focal_length",
        "0",
        "--GlobalMapper.ba_refine_extra_params",
        "0",
        "--GlobalMapper.refine_sensor_from_rig",
        "1",
        "--GlobalMapper.gp_use_gpu",
        "0",
        "--GlobalMapper.ba_ceres_use_gpu",
        "0",
    ]

    def run(stage, command, flags):
        folder = dest / stage
        folder.mkdir()
        start = perf_counter()
        try:
            with (dest / (stage + ".log")).open("w") as f:
                subprocess.run(
                    [binary, command, *args, "--output_path", folder, *flags],
                    stdout=f,
                    stderr=subprocess.STDOUT,
                    check=True,
                )
            return largest(folder)
        finally:
            timings[stage] = perf_counter() - start

    if method == "incremental":
        return run("incremental", "mapper", inc), timings
    try:
        base = run("global", "global_mapper", glob)
        model = pc.Reconstruction(base)
        registered = paired_frames(model)
        if len(registered) < 3 or model.num_points3D() == 0:
            raise ValueError("Insufficient global anchors")
    except (subprocess.CalledProcessError, RuntimeError, ValueError):
        if method == "global":
            raise
        return run("fallback", "mapper", inc), timings
    if method == "global":
        return base, timings
    if len(registered) < count:
        try:
            path = run(
                "resume", "mapper", [*inc, "--input_path", base, "--Mapper.multiple_models", "0"]
            )
            candidate = pc.Reconstruction(path)
            if registered.keys() < paired_frames(candidate).keys():
                model = candidate
        except (subprocess.CalledProcessError, RuntimeError, ValueError):
            # Keep the seed untouched if none of the missing frames register.
            pass
    from x4.refine_lenses import adjust

    start = perf_counter()
    adjust(model, False)
    final = dest / "refined"
    final.mkdir()
    model.write(final)
    timings["jointBA"] = perf_counter() - start
    return final, timings


def map_studio(binary, sfm, method, sampled):
    """Only put the selected model in sparse/. Keep trial directories out of downstream discovery."""
    import json
    from tempfile import TemporaryDirectory

    options = subprocess.check_output([binary, "mapper", "-h"], stderr=subprocess.STDOUT, text=True)
    with TemporaryDirectory(dir=sfm) as tmp:
        output = Path(tmp) / "candidates"
        try:
            selected, times = solve(
                binary,
                sfm / "features.db",
                sfm / "images",
                output,
                method,
                sampled,
                sparse="--Mapper.ba_max_num_images_direct_sparse_cpu_solver" in options,
            )
            report = {
                "method": method,
                "selected": str(selected.relative_to(output)),
                "seconds": times,
            }
            selected.rename(sfm / "sparse/0")
            (sfm / "mapper.json").write_text(json.dumps(report, indent=2) + "\n")
        finally:
            for log in output.glob("*.log"):
                log.replace(sfm.parent / "logs" / f"map-{log.name}")
    return {f"map-{name}": round(seconds, 3) for name, seconds in times.items()}
