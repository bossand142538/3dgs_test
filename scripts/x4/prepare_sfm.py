"""Prepare downsampled dual fisheye observations and static feature masks."""

import json
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
from lens_projection import recorded_side

ROOT = Path(sys.argv[1])
SIZE = 1600
side = recorded_side(ROOT)
cv2.setNumThreads(1)

# Before segmentation the valid lens circle is identical for all frames.
circle = np.zeros((SIZE, SIZE), np.uint8)
cv2.circle(circle, (800, 800), 726, 255, -1)
valid_lens = cv2.imencode(".png", circle)[1].tobytes()
for sub in ("images", "masks"):
    for lens in ("a", "b"):
        (ROOT / "sfm" / sub / lens).mkdir(exist_ok=True, parents=True)


def prepare(path):
    lens = path.parent.name
    name = f"frame_{int(path.stem):05d}.jpg"
    raw = cv2.imread(str(path), cv2.IMREAD_REDUCED_COLOR_2 if side >= 2 * SIZE else cv2.IMREAD_COLOR)
    if raw is None:
        raise ValueError(f"Cannot decode {path}")
    small = cv2.resize(raw, (SIZE, SIZE), interpolation=cv2.INTER_AREA)
    output = ROOT / "sfm/images" / lens / name
    if not cv2.imwrite(str(output), small, [cv2.IMWRITE_JPEG_QUALITY, 94]):
        raise OSError(f"Cannot write {output}")
    (ROOT / "sfm/masks" / lens / (name + ".png")).write_bytes(valid_lens)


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
