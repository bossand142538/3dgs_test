"""Set the camera-specific X4 lens calibration and candidate matching pairs."""

import json
import sys
from pathlib import Path

from calibration import lens_parameters
from rig_pairs import storage_pairs, write_pairs

root = Path(sys.argv[1]) / "sfm"
rig = json.loads((root / "rig.json").read_text())
for c, v in zip(rig[0]["cameras"], lens_parameters(Path(sys.argv[2])), strict=True):
    c.update(camera_model_name="OPENCV_FISHEYE", camera_params=v)
(root / "calibrated-rig.json").write_text(json.dumps(rig, indent=2))
names = sorted(p.name for p in (root / "images/a").glob("*.jpg"))
write_pairs(root / "pairs.txt", storage_pairs(names))
