"""Prepare downsampled dual fisheye observations and static feature masks."""

import json
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(sys.argv[1])
SIZE = 1600
cv2.setNumThreads(1)


def prepare(path):
    lens = path.parent.name
    name = f"frame_{int(path.stem):05d}.jpg"
    raw = cv2.imread(str(path), cv2.IMREAD_REDUCED_COLOR_2)
    small = cv2.resize(raw, (SIZE, SIZE), interpolation=cv2.INTER_AREA)
    mask = np.zeros((SIZE, SIZE), np.uint8)
    cv2.circle(mask, (800, 800), 726, 255, -1)
    for sub in ["images", "masks"]:
        (ROOT / "sfm" / sub / lens).mkdir(exist_ok=True, parents=True)
    cv2.imwrite(
        str(ROOT / "sfm/images" / lens / name), small, [cv2.IMWRITE_JPEG_QUALITY, 94]
    )
    cv2.imwrite(str(ROOT / "sfm/masks" / lens / (name + ".png")), mask)


with ThreadPoolExecutor(5) as pool:
    list(pool.map(prepare, sorted((ROOT / "raw").glob("*/*.jpg"))))
rig = [
    {
        "cameras": [
            {"image_prefix": "a/", "ref_sensor": True},
            {
                "image_prefix": "b/",
                "cam_from_rig_rotation": [0, 0, 1, 0],
                "cam_from_rig_translation": [0, 0, -0.031],
            },
        ]
    }
]
(ROOT / "sfm/rig.json").write_text(json.dumps(rig, indent=2))
