"""One automatic reconstruction, masked training and publication path for Studio."""

import json
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from time import perf_counter

import pycolmap
from x4.process import prefer_cleanup

CODE = Path(__file__).resolve().parent
REPO = CODE.parent
CHECKPOINT = "trained_model_params.npz"


class Commands:
    def __init__(self, work):
        self.work = work
        self.seconds = {}

    def __call__(self, log, *cmd):
        start = perf_counter()
        env = os.environ.copy()
        with (self.work / "logs" / log).open("w") as output:
            try:
                subprocess.run(
                    cmd, stdout=output, stderr=subprocess.STDOUT, cwd=REPO, check=True, env=env
                )
            finally:
                duration = round(perf_counter() - start, 3)
                self.seconds[Path(log).stem] = duration
                print(f"{log} {duration:.2f}s", flush=True)

    def script(self, name, *args, log=None):
        self(log or name + ".log", sys.executable, "-u", CODE / "x4" / (name + ".py"), *args)


def mask_people(work, run, rig):
    """Run the small-person scan and full-frame Vision pass independently."""
    vision = CODE / "x4/mask_people.py" if rig else CODE / "mask_video.py"
    distant = (sys.executable, "-u", CODE / "distant_people.py", work, *(["--rig"] if rig else []))
    with ThreadPoolExecutor(1) as pool:
        task = pool.submit(run, "distant.log", *distant)
        run("mask_people.log", sys.executable, "-u", vision, work)
        task.result()
    run("merge-masks.log", *distant, "--merge")


def size_for(camera, edge, *, source_edge=None):
    registered = max(camera.width, camera.height)
    ratio = min(source_edge or registered, edge) / registered
    return tuple(max(2, 2 * round(side * ratio / 2)) for side in (camera.width, camera.height))


def dimensions(size):
    return ("--size", str(size[0]), "--height", str(size[1]))


def stereo_options(work, plan):
    return (
        "--work",
        work,
        *dimensions(plan.stereo),
        "--stride",
        str(plan.stride),
        "--save-depth",
        "--max-points",
        str(plan.max_points),
        *(["--near-pairs"] if plan.near_pairs else []),
        *(["--loop-peers"] if plan.loop_peers else []),
    )


@dataclass
class Schedule:
    stereo: tuple
    base: tuple
    detail: tuple
    training_steps: int
    detail_steps: int
    refinement_steps: int
    max_points: int
    stride: int
    near_pairs: bool
    loop_peers: bool = False
    detail_budget: int | None = None
    original_views: bool = False


def schedule(camera, rig, mode, edge, captures, *, source_edge=None, decoded=True):
    """Bound memory with progressive training; scale work down on short captures."""
    ultra = mode == "ultra"
    high = mode in ("detail", "ultra")
    quick = mode == "preview"
    if ultra:
        edge = edge or (1792 if rig else 2880)
    elif not edge:
        edge = (1152 if rig else 1600) if high else (704 if rig else 960)
    base = size_for(camera, min(edge, 704 if rig else 960) if high else edge)
    depth = size_for(camera, (384 if quick else 512) if rig else (416 if quick else 640))
    units = captures * (5 if rig else 1)
    first_budget = 5400 if rig else 4600
    steps = 1200 if quick else min(first_budget if high else 3400, max(1900, units * 12))
    detail = min(2880 if rig else 2300, max(900, units * 6)) if high else 0
    refine = 120 if quick else ((500 if rig else 520) if high else 300)
    budget = None
    if ultra:
        # Recover original exposures only if frame numbers and PTS were logged.
        # With older FFmpeg keep the calibrated photos and limit the raster grid.
        detail = min(6200 if rig else 5200, max(1620, units * 12))
        refine = min(960 if rig else 820, max(480, units * 2))
        budget = 1380000 if rig else 1320000
    native = ultra and decoded
    limit = (1792 if rig else source_edge) if native else None
    return Schedule(
        depth,
        base,
        size_for(camera, edge, source_edge=limit),
        steps,
        detail,
        refine,
        55000 if quick else (125000 if rig else 160000),
        3 if quick else 1,
        high and not rig,
        high and rig,
        budget,
        native,
    )


def train(work, plan, status, commands, observations=None):
    initial = work / "training"
    data = work / "colmap-stereo"
    status("train", steps=plan.training_steps)
    commands.script(
        "train_x4",
        "--data",
        data,
        "--out",
        initial,
        *dimensions(plan.base),
        "--steps",
        str(plan.training_steps),
        log="training.log",
    )
    if not plan.detail_steps:
        return initial
    if observations is not None:
        observations.result()
    status("detail", steps=plan.detail_steps)
    training = work / "detail"
    checkpoint = initial / CHECKPOINT
    if (plan.near_pairs or plan.loop_peers) and max(plan.detail) > max(plan.base):
        extra = work / "detail-seeds"
        commands.script(
            "detail_seeds",
            "--work",
            work,
            "--output",
            extra,
            *dimensions(plan.detail),
            *(["--far-field"] if plan.loop_peers and plan.detail_budget else []),
            log="detail-seeds.log",
        )
        if json.loads((extra / "summary.json").read_text())["added"]:
            checkpoint = extra / CHECKPOINT
    commands.script(
        "train_x4",
        "--data",
        data,
        "--out",
        training,
        *dimensions(plan.detail),
        "--steps",
        str(plan.detail_steps),
        "--holdout-from",
        initial / "split.json",
        "--checkpoint",
        checkpoint,
        *(["--training-depth", work / "stereo"] if plan.loop_peers or plan.near_pairs else []),
        *(["--observations", work / "observations"] if plan.original_views else []),
        *(["--detail-budget", str(plan.detail_budget)] if plan.detail_budget else []),
        log="detail.log",
    )
    return training


def evaluate(work, training, plan, status, commands):
    """Make geometry acceptance independent of the reserved reporting times."""
    status("surface", steps=plan.refinement_steps)
    split = training / "split.json"
    candidate = work / "cleanup"
    repaired = work / "repaired"
    # Both processes read the same frozen split. The optimizer sees only
    # stereo/ while the CPU stereo check writes a separate stereo-audit/.
    with ThreadPoolExecutor(1) as pool:
        audit = pool.submit(
            commands.script,
            "stereo_seeds",
            "--work",
            work,
            *dimensions(plan.stereo),
            "--audit",
            "--holdout-from",
            split,
            *(["--near-pairs"] if plan.near_pairs else []),
            *(["--loop-peers"] if plan.loop_peers else []),
            log="stereo-audit.log",
        )
        commands.script(
            "refine_x4",
            "--work",
            work,
            "--training",
            training,
            "--output",
            candidate,
            "--repair-output",
            repaired,
            "--steps",
            str(plan.refinement_steps),
        )
        audit.result()
    result = json.loads((candidate / "training_summary.json").read_text())

    def compare(baseline, model, output):
        commands.script(
            "evaluate_cleanup",
            "--work",
            work,
            "--split",
            split,
            "--baseline",
            baseline / CHECKPOINT,
            "--enhanced",
            model / CHECKPOINT,
            "--output",
            work / output,
            *dimensions((result["width"], result["height"])),
            *(["--observations", work / "observations"] if plan.original_views else []),
            "--no-images",
            log=output + ".log",
        )
        return json.loads((work / output / "metrics.json").read_text())

    from x4.depth_retry import needs_repair, reduced_step, strength

    # Keep the before/after cost of mandatory person removal.
    # Depth fitting is judged only between models with the same repair.
    repair_metrics = None
    if needs_repair(result) or not result["applied"]:
        repair_metrics = compare(training, repaired, "repair-comparison")
    comparison = compare(repaired, candidate, "comparison") if result["applied"] else None
    selected = candidate
    metrics = "comparison"
    reason = "lower near-depth error with preserved coverage, PSNR and SSIM"
    if comparison is not None and not prefer_cleanup(comparison):
        fraction = strength(result, comparison["selection"])
        if fraction is not None:
            selected = work / "balanced"
            reduced_step(repaired, candidate, selected, fraction)
            metrics = "balanced-comparison"
            comparison = compare(repaired, selected, metrics)
            reason = "reduced depth step to preserve surface coverage on selection views"
    if comparison is None or not prefer_cleanup(comparison):
        reason = result.get("reason", "insufficient improvement on selection views")
        selected = repaired
        metrics = "repair-comparison"
        comparison = repair_metrics or compare(training, repaired, metrics)
    summary = json.loads((selected / "training_summary.json").read_text())
    if not summary["applied"] or not (selected / CHECKPOINT).is_file():
        raise ValueError("The selected model has no verified checkpoint")
    decision = dict(
        checkpoint=selected.name,
        reason=reason,
        comparisonBaseline=training.name if selected == repaired else repaired.name,
        repairMetrics="repair-comparison" if repair_metrics or selected == repaired else None,
        selection=comparison["selection"],
        test=comparison["test"],
        allHeldOut=comparison["enhanced"],
        metrics=metrics,
    )
    (work / "selection.json").write_text(json.dumps(decision, indent=2, allow_nan=False) + "\n")
    return selected, decision, summary


def process(source, work, mode, probe, status, frame_count=None, resolution=None, frame_rate=None):
    from capture_proof import record_inputs
    from distant_tracks import complete
    from scene_publication import publish

    start = perf_counter()
    source, work = source.resolve(), work.resolve()
    if work.exists() or (work.parent / "scene").exists():
        raise ValueError("ต้องเริ่มงานใหม่ในโฟลเดอร์ว่างเพื่อไม่ให้ใช้ผลจากงานเดิม")
    rig = source.suffix.lower() == ".insv"
    if rig:
        from x4.process import prepare
    else:
        from perspective import prepare

    commands = Commands(work)
    status("reconstruct")
    # Keep the capture clock, masks and pose estimation identical between
    # detail and ultra. The second pass only replaces the colour observations.
    capture_mode = "detail" if mode == "ultra" else mode
    raw, sampled, fps = prepare(
        source, work, capture_mode, probe, commands, frame_count=frame_count, frame_rate=frame_rate
    )
    registered = raw.num_reg_frames()
    stats = dict(
        frames=registered,
        sampledFrames=sampled,
        points=raw.num_points3D(),
        reprojectionError=raw.compute_mean_reprojection_error(),
    )
    scene = pycolmap.Reconstruction(work / "colmap/sparse")
    tracking = perf_counter()
    complete(work, raw, scene)
    commands.seconds["distant-tracks"] = round(perf_counter() - tracking, 3)
    del raw
    camera = next(iter(scene.cameras.values()))
    sensor = probe["streams"][0]
    decoded = json.loads((work / "sampling.json").read_text()).get("clock") == "decoded"
    plan = schedule(
        camera, rig, mode, resolution, registered,
        source_edge=max(sensor["width"], sensor["height"]), decoded=decoded,
    )
    del camera, scene
    (work / "schedule.json").write_text(json.dumps(vars(plan), indent=2) + "\n")
    status("surface")
    commands.script("stereo_seeds", *stereo_options(work, plan))
    commands.script("add_seeds", work, *(["--measure-edges"] if plan.detail_steps else []))
    record_inputs(work)
    prepared = perf_counter()
    # CPU resampling and video decode can overlap the coarse GPU stage.
    # Wait for the timestamp checks before using any new observations.
    with ThreadPoolExecutor(1) as pool:
        views = None
        if plan.original_views:
            views = pool.submit(
                commands, "observations.log", sys.executable, "-u", CODE / "detail_views.py",
                "--source", source, "--work", work, "--output", work / "observations",
                *dimensions(plan.detail),
            )
        training = train(work, plan, status, commands, views)
    trained = perf_counter()
    model, decision, report = evaluate(work, training, plan, status, commands)
    commands(
        "display.log", sys.executable, "-u", CODE / "display_sampling.py",
        work, model / CHECKPOINT, training / "split.json", work / "display.json",
        "--source-review", work / "source-review.html",
    )
    commands(
        "render-audit.log",
        sys.executable,
        "-u",
        CODE / "render_audit.py",
        "--work",
        work,
        "--checkpoint",
        model / CHECKPOINT,
        "--output",
        work / "render-audit.json",
    )
    ready = perf_counter()
    status("export")
    steps = plan.training_steps + plan.detail_steps
    publish(source, work, model, probe, fps, stats, steps, decision, report, commands)
    # The offline bundle and the independent encoded-film check both read
    # the finished render. Neither stage edits the selected model.
    with ThreadPoolExecutor(1) as pool:
        scan = pool.submit(
            commands, "preview-audit.log", sys.executable, "-u", CODE / "preview_audit.py", work
        )
        commands(
            "offline.log",
            "node",
            REPO / "web/publish-offline.js",
            work / "publishing",
            work / "publishing/offline.html",
        )
        scan.result()
    finished = perf_counter()
    timings = dict(
        mode=mode,
        sampled=sampled,
        registered=registered,
        steps=steps,
        prepareSeconds=round(prepared - start, 3),
        trainingSeconds=round(trained - prepared, 3),
        refinementAndEvaluationSeconds=round(ready - trained, 3),
        exportSeconds=round(finished - ready, 3),
        totalSeconds=round(finished - start, 3),
        subprocessSecondsIncludingOverlap=commands.seconds,
    )
    (work / "timings.json").write_text(json.dumps(timings, indent=2) + "\n")
    # Final wall and subprocess timings only exist after both parallel readers
    # finish. Attach them before finish_run verifies and signs off the artifacts.
    from export_scene import write_metadata
    from processing_summary import mac_processing, update_viewer

    scene_file = work / "publishing/scene.json"
    metadata = json.loads(scene_file.read_text())
    metadata["processing"] = mac_processing(work)
    write_metadata(metadata, scene_file)
    update_viewer(work / "publishing/offline.html", metadata["processing"])
    print(json.dumps(timings), flush=True)
    return timings
