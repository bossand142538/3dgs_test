"""Use a CUDA person segmentation model on both calibrated X4 lens images."""

import argparse
from pathlib import Path

import cv2
import numpy as np
import torch
from torchvision.models.segmentation import (
    DeepLabV3_ResNet50_Weights,
    deeplabv3_resnet50,
)


@torch.inference_mode()
def mask_people(work, device):
    weights = DeepLabV3_ResNet50_Weights.DEFAULT
    person = weights.meta["categories"].index("person")
    model = deeplabv3_resnet50(weights=weights).eval().to(device)
    norm = weights.transforms()
    mean = torch.tensor(norm.mean, device=device)[None, :, None, None]
    std = torch.tensor(norm.std, device=device)[None, :, None, None]
    files = sorted((work / "sfm/images").glob("*/*.jpg"))
    if not files:
        raise RuntimeError("No fisheye images to segment")
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
    batch = 6 if device == "cuda" else 1
    for start in range(0, len(files), batch):
        paths = files[start : start + batch]
        rgb = []
        for path in paths:
            bgr = cv2.imread(str(path), cv2.IMREAD_REDUCED_COLOR_2)
            small = cv2.resize(bgr, (640, 640), interpolation=cv2.INTER_AREA)
            rgb.append(cv2.cvtColor(small, cv2.COLOR_BGR2RGB))
        x = torch.from_numpy(np.stack(rgb)).permute(0, 3, 1, 2).to(device).float()
        with torch.autocast("cuda", enabled=device == "cuda"):
            logits = model((x / 255 - mean) / std)["out"]
        person_probs = logits.float().softmax(dim=1)[:, person].cpu().numpy()
        for path, probs in zip(paths, person_probs):
            mask = (cv2.resize(probs, (800, 800)) > 0.30).astype(np.uint8) * 255
            mask = cv2.dilate(mask, kernel)
            number = int(path.stem.split("_")[-1])
            dest = work / "moving" / path.parent.name / f"{number:04d}.png"
            dest.parent.mkdir(parents=True, exist_ok=True)
            sfm_mask = np.zeros((1600, 1600), dtype=np.uint8)
            cv2.circle(sfm_mask, (800, 800), 726, 255, -1)
            sfm_mask[cv2.resize(mask, (1600, 1600), interpolation=cv2.INTER_NEAREST) > 0] = 0
            static_path = work / "sfm/masks" / path.parent.name / (path.name + ".png")
            if not cv2.imwrite(str(dest), mask) or not cv2.imwrite(str(static_path), sfm_mask):
                raise OSError(f"Could not write masks for {path}")
        if start % (batch * 10) == 0 or start + batch >= len(files):
            print(f"Person masks: {min(start + batch, len(files))}/{len(files)}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("workspace", type=Path)
    parser.add_argument("--device", choices=["cuda", "cpu"], default="cuda")
    args = parser.parse_args()
    mask_people(args.workspace, args.device)
