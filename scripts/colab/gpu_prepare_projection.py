"""Project native X4 images through the same quantized OpenCV lens maps on CUDA."""

import os
import shutil
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from pathlib import Path

import cv2
import numpy as np
from large_job_resources import memory_headroom
from large_prepare_media import lens_maps, project_lens_cpu, project_tracks


def load_capture(scratch, lens, capture, width):
    name = f"{capture:04d}"
    image = cv2.imread(str(scratch / "raw" / lens / (name + ".jpg")))
    moving = cv2.imread(
        str(scratch / "moving" / lens / (name + ".png")), cv2.IMREAD_GRAYSCALE
    )
    if (
        image is None
        or image.shape[:2] != (width, width)
        or moving is None
        or moving.shape != (800, 800)
    ):
        raise ValueError(f"Invalid frame or mask for {lens}/{name}")
    return image, moving


def triton_projector(maps, width):
    # Imported lazily: the CPU baseline and index-only mode also work without Triton.
    from gpu_prepare_remap import plan

    return plan(maps, width)


def validate(render, maps, image, moving):
    rgb, static = render(image, moving)
    max_delta, mismatched_masks = 0, 0
    for i, (mapping, small, valid) in enumerate(maps.values()):
        target = cv2.remap(image, *mapping, cv2.INTER_LINEAR)
        target_mask = valid & (cv2.remap(moving, small, None, cv2.INTER_NEAREST) == 0)
        max_delta = max(max_delta, int(cv2.absdiff(target, rgb[i]).max()))
        mismatched_masks += int(np.count_nonzero((static[i] > 0) != target_mask))
    return {
        "max_rgb_delta_u8": max_delta,
        "different_mask_pixels": mismatched_masks,
        "exact": max_delta == 0 and mismatched_masks == 0,
    }


def run_cuda(scratch, out, ids, lens, width, headings, render):
    for name in headings:
        for kind in ["images", "masks"]:
            (out / kind / f"{lens}_{name}").mkdir(parents=True, exist_ok=True)

    def store(capture, result):
        rgbs, masks = result
        for i, name in enumerate(headings):
            path = Path(f"{lens}_{name}/frame_{capture:05d}.jpg")
            if not cv2.imwrite(
                str(out / "images" / path), rgbs[i], [cv2.IMWRITE_JPEG_QUALITY, 94]
            ):
                raise OSError(f"Failed writing {path}")
            if not cv2.imwrite(str(out / "masks" / (str(path) + ".png")), masks[i]):
                raise OSError(f"Failed writing mask {path}")

    pending = []
    with ThreadPoolExecutor(2) as readers, ThreadPoolExecutor(3) as writers:
        it = iter(ids)
        queue = []

        def enqueue(n):
            queue.append((n, readers.submit(load_capture, scratch, lens, n, width)))

        for _ in range(min(len(ids), 2)):
            enqueue(next(it))
        while queue:
            n, reading = queue.pop(0)
            next_id = next(it, None)
            if next_id is not None:
                enqueue(next_id)
            if len(pending) >= 3:
                pending.pop(0).result()
            pending.append(writers.submit(store, n, render(*reading.result())))
        for future in pending:
            future.result()


def render_images(scratch, out, ids, lenses, width, side, *, mode, report):
    try:
        from triton.errors import TritonError
    except ImportError:
        TritonError = RuntimeError
    cv2.setNumThreads(1)
    ids = sorted(ids)
    for lens, params in zip("ab", lenses):
        maps = lens_maps(params, width, side)
        trace = {
            "lens": lens,
            "selected": "opencv_cpu",
            "mode": mode,
            "captures": len(ids),
        }
        report.append(trace)
        remaining = ids
        if mode != "cpu":
            try:
                render = triton_projector(maps, width)
                trace["parity"] = validate(
                    render, maps, *load_capture(scratch, lens, ids[0], width)
                )
                if not trace["parity"]["exact"]:
                    raise ValueError("Projection differs from native OpenCV output")
                use_cuda = True
                if mode == "auto":
                    # Reverse the order on the second pass to limit cache/clock bias.
                    sample = ids[:4]
                    measured = {"cpu": [], "cuda": []}
                    for backend in ("cpu", "cuda", "cuda", "cpu"):
                        start = time.perf_counter()
                        if backend == "cpu":
                            project_lens_cpu(scratch, out, sample, lens, maps, width)
                        else:
                            run_cuda(scratch, out, sample, lens, width, maps, render)
                        measured[backend].append(time.perf_counter() - start)
                    cpu = sum(measured["cpu"]) / 2
                    cuda = sum(measured["cuda"]) / 2
                    trace["timed_sample"] = {
                        "captures": sample,
                        "cpu_seconds": cpu,
                        "cuda_seconds": cuda,
                        "trials_seconds": measured,
                        "scope": "native JPEG read, remap, PNG/JPEG encode and local writes",
                    }
                    use_cuda = cuda <= 0.95 * cpu
                    remaining = ids[len(sample) :]
                if use_cuda:
                    run_cuda(scratch, out, remaining, lens, width, maps, render)
                    trace["selected"] = "cuda_triton"
                    remaining = []
                del render
            except (
                ImportError,
                RuntimeError,
                ValueError,
                AssertionError,
                TritonError,
            ) as exc:
                trace["fallback"] = str(exc)[:400]
                print(
                    f"OpenCV projection for lens {lens}: {trace['fallback']}",
                    flush=True,
                )
                remaining = ids
        if remaining:
            project_lens_cpu(scratch, out, remaining, lens, maps, width)
        print(f"Lens {lens} projection: {trace}", flush=True)


def project(scratch, out, model, ids, lenses, width, side, *, mode, report):
    render_images(scratch, out, ids, lenses, width, side, mode=mode, report=report)
    return project_tracks(out, model, ids, side)


def attach_images(cache, out, ids):
    """Include registered captures only, even if the window split into components."""
    if not ids:
        raise ValueError("No registered captures")
    for kind, ext in (("images", ".jpg"), ("masks", ".jpg.png")):
        folders = sorted((cache / kind).iterdir())
        if len(folders) != 10:
            raise ValueError(f"Incomplete projected {kind}")
        for source in folders:
            target = out / kind / source.name
            target.mkdir(parents=True)
            for capture in sorted(ids):
                name = f"frame_{capture:05d}{ext}"
                try:
                    (target / name).hardlink_to(source / name)
                except OSError:
                    # Some user-selected Linux work volumes lack hard links.
                    shutil.copyfile(source / name, target / name)


@contextmanager
def overlap(scratch, cache, ids, lenses, width, side, *, mode, report, trace):
    """Start one image job during matching. Always join before freeing the JPEGs."""

    def render():
        start = time.perf_counter()
        render_images(
            scratch, cache, ids, lenses, width, side, mode=mode, report=report
        )
        return start, time.perf_counter()

    with ThreadPoolExecutor(max_workers=1, thread_name_prefix="x4-project") as workers:
        job = workers.submit(render)

        def finish(_scratch, out, model, selected, _lenses, _width, _side):
            requested = time.perf_counter()
            start, end = job.result()
            if not trace:
                trace.update(
                    image_seconds=round(end - start, 3),
                    overlapped_seconds=round(max(0.0, min(requested, end) - start), 3),
                    wait_seconds=round(max(0.0, end - requested), 3),
                    captures=len(ids),
                )
            attach_images(cache, out, selected)
            return project_tracks(out, model, selected, side)

        yield finish


def concurrent_enabled(work, hardware, threads, mode, *, captures=0, side=0):
    """Overlap the measured A100 short-window workload when scratch is ample."""
    setting = os.getenv("SPLAT_EARLY_PROJECTION", "auto")
    if setting not in {"auto", "on", "off"}:
        raise ValueError("SPLAT_EARLY_PROJECTION must be auto, on or off")
    if setting != "auto":
        return setting == "on"
    # Unregistered views consume space too. Keep auto conservative until a
    # device and window class have paired end-to-end timings and pixel checks.
    if (
        mode != "auto"
        or (hardware or "").split(",")[0].strip() != "NVIDIA A100-SXM4-40GB"
        or "\n" in (hardware or "")
        or threads < 8
        or not 80 <= captures <= 128
        or not 0 < side <= 704
        or memory_headroom() < 12 * 2**30
    ):
        return False
    try:
        return shutil.disk_usage(work).free >= 4 * 2**30
    except OSError:
        return False
