"""Use CUDA person segmentation on perspective video or both calibrated X4 lenses."""

import argparse
import json
import os
import time
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import torch
from torchvision.models.segmentation import (
    DeepLabV3_ResNet50_Weights,
    deeplabv3_resnet50,
)


def pipeline_enabled(device, count, perspective):
    mode = os.getenv("SPLAT_MASK_PIPELINE", "auto")
    if mode not in {"on", "off", "auto"}:
        raise ValueError("SPLAT_MASK_PIPELINE must be on, off or auto")
    if mode != "auto":
        return mode == "on"
    if device != "cuda" or perspective or count < 160:
        return False
    cpus = (
        len(os.sched_getaffinity(0))
        if hasattr(os, "sched_getaffinity")
        else os.cpu_count() or 1
    )
    return cpus >= 8 and torch.cuda.get_device_name() == "NVIDIA A100-SXM4-40GB"


def read_frame(path, perspective):
    bgr = cv2.imread(
        str(path), cv2.IMREAD_COLOR if perspective else cv2.IMREAD_REDUCED_COLOR_2
    )
    if bgr is None:
        raise OSError(f"Cannot decode {path}")
    h, w = bgr.shape[:2]
    size = tuple(max(8, round(n * 640 / max(w, h))) for n in (w, h))
    small = cv2.resize(bgr, size, interpolation=cv2.INTER_AREA)
    return (h, w), cv2.cvtColor(small, cv2.COLOR_BGR2RGB)


def write_mask(work, path, probs, shape, kernel, perspective):
    h, w = shape
    static_path = work / "sfm/masks" / path.parent.name / (path.name + ".png")
    if perspective:
        static_path.parent.mkdir(parents=True, exist_ok=True)
        moving = cv2.dilate((probs > 0.30).astype(np.uint8), kernel)
        static = 255 * (1 - cv2.resize(moving, (w, h), interpolation=cv2.INTER_NEAREST))
        if not cv2.imwrite(str(static_path), static):
            raise OSError(f"Could not write mask for {path}")
        return
    mask = (cv2.resize(probs, (800, 800)) > 0.30).astype(np.uint8) * 255
    mask = cv2.dilate(mask, kernel)
    number = int(path.stem.split("_")[-1])
    dest = work / "moving" / path.parent.name / f"{number:04d}.png"
    dest.parent.mkdir(parents=True, exist_ok=True)
    sfm_mask = np.zeros((1600, 1600), dtype=np.uint8)
    cv2.circle(sfm_mask, (800, 800), 726, 255, -1)
    sfm_mask[cv2.resize(mask, (1600, 1600), interpolation=cv2.INTER_NEAREST) > 0] = 0
    if not cv2.imwrite(str(dest), mask) or not cv2.imwrite(str(static_path), sfm_mask):
        raise OSError(f"Could not write masks for {path}")


def run_batches(work, files, perspective, batch, infer, pipeline):
    """Decode one batch ahead, overlap CPU mask encoding with the next inference."""
    shape = None
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
    pending = deque()
    # Keep the model and its CUDA context on the caller's thread. Never retain
    # outgoing probabilities for more than two batches, even on slow storage.
    with (
        ThreadPoolExecutor(max_workers=2) as readers,
        ThreadPoolExecutor(max_workers=3) as writers,
    ):

        def load(start):
            return [
                readers.submit(read_frame, p, perspective)
                for p in files[start : start + batch]
            ]

        queued = load(0) if pipeline else []
        for start in range(0, len(files), batch):
            paths = files[start : start + batch]
            if pipeline:
                decoded = [f.result() for f in queued]
                queued = load(start + batch)
            else:
                decoded = [read_frame(p, perspective) for p in paths]
            shape = shape or decoded[0][0]
            if any(value[0] != shape for value in decoded):
                raise ValueError("Inconsistent frame shapes")
            probs = infer(np.stack([value[1] for value in decoded]))
            for path, p in zip(paths, probs, strict=True):
                args = work, path, p, shape, kernel, perspective
                if pipeline:
                    if len(pending) >= 2 * batch:
                        pending.popleft().result()
                    pending.append(writers.submit(write_mask, *args))
                else:
                    write_mask(*args)
            if start % (batch * 10) == 0 or start + batch >= len(files):
                print(
                    f"Person masks inferred: {min(start + batch, len(files))}/{len(files)}",
                    flush=True,
                )
        while pending:
            pending.popleft().result()


@torch.inference_mode()
def mask_people(work, device, perspective=False):
    loaded = time.monotonic()
    weights = DeepLabV3_ResNet50_Weights.DEFAULT
    person = weights.meta["categories"].index("person")
    model = deeplabv3_resnet50(weights=weights).eval().to(device)
    norm = weights.transforms()
    mean = torch.tensor(norm.mean, device=device)[None, :, None, None]
    std = torch.tensor(norm.std, device=device)[None, :, None, None]
    files = sorted((work / "sfm/images").glob("*/*.jpg"))
    if not files:
        raise RuntimeError("No decoded images to segment")

    def infer(rgb):
        x = torch.from_numpy(rgb).permute(0, 3, 1, 2).to(device).float()
        with torch.autocast("cuda", enabled=device == "cuda"):
            logits = model((x / 255 - mean) / std)["out"]
        return logits.float().softmax(dim=1)[:, person].cpu().numpy()

    batch = 6 if device == "cuda" else 1
    pipeline = pipeline_enabled(device, len(files), perspective)
    start = time.monotonic()
    if pipeline:
        cv2.setNumThreads(1)
    run_batches(work, files, perspective, batch, infer, pipeline)
    seconds = time.monotonic() - start
    metadata = {
        "images": len(files),
        "pipeline": pipeline,
        "batch": batch,
        "load_seconds": round(start - loaded, 3),
        "inference_and_io_seconds": round(seconds, 3),
    }
    (work / "sfm/mask_profile.json").write_text(json.dumps(metadata))
    print(
        f"Mask pipeline={pipeline}, {len(files)} images in {seconds:.3f} s after model load",
        flush=True,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("workspace", type=Path)
    parser.add_argument("--device", choices=["cuda", "cpu"], default="cuda")
    parser.add_argument("--perspective", action="store_true")
    args = parser.parse_args()
    mask_people(args.workspace, args.device, args.perspective)
