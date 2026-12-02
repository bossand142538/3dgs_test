"""Set the camera-specific X4 lens calibration and candidate matching pairs."""

import json
import sys
from pathlib import Path

from calibration import lens_parameters

root = Path(sys.argv[1]) / "sfm"
rig = json.loads((root / "rig.json").read_text())
for c, v in zip(rig[0]["cameras"], lens_parameters(Path(sys.argv[2])), strict=True):
    c.update(camera_model_name="OPENCV_FISHEYE", camera_params=v)
(root / "calibrated-rig.json").write_text(json.dumps(rig, indent=2))
names = sorted(p.name for p in (root / "images/a").glob("*.jpg"))
pairs = set()
for idx, n in enumerate(names):
    for j in [1, 2, 3, 5, 8, 13, 21, 34, 55, 89]:
        if idx + j < len(names):
            for l in ["a", "b"]:
                pairs.add(f"{l}/{n} {l}/{names[idx + j]}")
    # The outward and return legs see the same room from opposite lenses.
    if idx % 5 == 0:
        for j in range(0, len(names), 7):
            if abs(j - idx) > 5:
                pairs.add(f"a/{n} b/{names[j]}")
(root / "pairs.txt").write_text("\n".join(sorted(pairs)) + "\n")
