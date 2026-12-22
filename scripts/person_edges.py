"""Independent local human masks on source pixels previously covered by a box.

Use person probability and optionally the strongest non-person confidence.
No object class or appearance template is supplied to reconstruction.
"""

import argparse
import json
import os
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory

import cv2
import numpy as np
from verify_scene import digest

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent / ".tools/vision/mask2former-coco"
REVISION = "823b60a9dddf1829580505654f6a00b306a65381"
ASSETS = {
    "config.json": "67a0c958aa224132cfe4d744c4ce6bfa1cc9aeae7d8d8682eb0bb3bd1489aa44",
    "preprocessor_config.json": "c25764d27c09d4cd2dcb0100f54221c00c7169446425cc70b2b40481157c3e5c",
    "model.safetensors": "8ffb6e0fe0943308fe84db7ad6b67115379a83cf380b6dc48035c01378421b61",
}


def weights():
    """Fetch only fixed public model files. Local footage stays on this Mac."""
    url = "https://huggingface.co/facebook/mask2former-swin-small-coco-panoptic/resolve/"
    ROOT.mkdir(exist_ok=True, parents=True)
    for name, expected in ASSETS.items():
        if (ROOT / name).is_file() and digest(ROOT / name) == expected:
            continue
        with TemporaryDirectory(dir=ROOT) as tmp:
            target = Path(tmp) / name
            subprocess.run(
                [
                    "curl",
                    "--fail",
                    "--silent",
                    "--show-error",
                    "--location",
                    "--proto",
                    "=https",
                    "--max-time",
                    "300",
                    "--retry",
                    "1",
                    "--output",
                    target,
                    url + REVISION + "/" + name,
                ],
                check=True,
            )
            if digest(target) != expected:
                raise ValueError(f"Wrong fingerprint for {name}")
            target.replace(ROOT / name)
    return ROOT


def instances(paths, out):
    """Keep groups small enough for long captures and deep project paths."""
    with TemporaryDirectory() as tmp:
        binary = Path(tmp) / "instances"
        subprocess.run(["swiftc", "-O", HERE / "person_edges.swift", "-o", binary], check=True)
        for start in range(0, len(paths), 72):
            args = [binary]
            for name, path in paths[start : start + 72]:
                args.extend([path, out / (name + ".png")])
            subprocess.run(args, check=True)


def semantic_masks(paths):
    os.environ["HF_HUB_OFFLINE"] = "1"
    import torch
    from PIL import Image
    from transformers import (
        Mask2FormerForUniversalSegmentation,
        Mask2FormerImageProcessor,
    )

    folder = weights()
    torch.set_num_threads(4)
    model = Mask2FormerForUniversalSegmentation.from_pretrained(
        folder, local_files_only=True, use_safetensors=True
    ).eval()
    processor = Mask2FormerImageProcessor.from_pretrained(folder, local_files_only=True)
    person = model.config.label2id["person"]
    with torch.inference_mode():
        for name, path in paths:
            with Image.open(path) as source:
                photo = source.convert("RGB")
            inputs = processor(
                images=photo, return_tensors="pt", size={"width": 448, "height": 448}
            )
            pred = model(**inputs)
            classes = pred.class_queries_logits.softmax(-1)[0, :, :-1]
            masks = pred.masks_queries_logits.sigmoid()[0]
            probs = torch.einsum("qc,qhw->chw", classes, masks)
            ratio = probs[person] / probs.sum(0).clamp_min(1e-3)
            best = (classes[:, person, None, None] * masks).amax(dim=0)
            score = torch.maximum(ratio, best)
            probs[person] = 0
            other = probs.amax(dim=0).clamp_max(1)
            if not torch.isfinite(score).all() or not torch.isfinite(other).all():
                raise ValueError("Non-finite semantic mask")
            yield name, photo.size, score.numpy(), other.numpy()


def person_probabilities(paths, out):
    for i, (name, size, score, _) in enumerate(semantic_masks(paths)):
        confidence = np.uint8(cv2.resize(score, size) * 255 + 0.5)
        if not cv2.imwrite(str(out / (name + ".png")), confidence):
            raise OSError("Could not save semantic person mask")
        if (i + 1) % 20 == 0:
            print(f"Measured person edges in {i + 1}/{len(paths)} images", flush=True)


def segment(folder):
    from concurrent.futures import ThreadPoolExecutor

    data = json.loads((folder / "views.json").read_text())
    names = [p["name"] for p in data["views"]]
    if any(p["time"] in data["withheld"] for p in data["views"]):
        raise ValueError("Reserved exposure in mask estimation")
    if len(names) != len(set(names)) or any(Path(n).name != n for n in names):
        raise ValueError("Invalid observation list")
    paths = [(n, folder / (n + ".png")) for n in names]
    for name in ("instances", "semantic"):
        (folder / name).mkdir()
    with ThreadPoolExecutor(1) as pool:
        apple = pool.submit(instances, paths, folder / "instances")
        person_probabilities(paths, folder / "semantic")
        apple.result()


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    arg = cli.add_mutually_exclusive_group(required=True)
    arg.add_argument("--prepare", action="store_true")
    arg.add_argument("--observations", type=Path)
    args = cli.parse_args()
    if args.prepare:
        weights()
    else:
        segment(args.observations)
