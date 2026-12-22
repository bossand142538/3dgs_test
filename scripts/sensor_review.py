"""Write read-only diagnostics on held-out photographs shared by two verified jobs."""

import json
from pathlib import Path

import numpy as np
from PIL import Image
from verify_scene import write_json
from x4.stereo_seeds import capture


def camera_path(cameras):
    """Project the registered centres onto a common convention without changing any pose."""
    names = sorted((n for n in cameras if "/" not in n or n.startswith("a_mid/")), key=capture)
    if len(names) < 3:
        return None
    poses = np.array([cameras[n].viewmat for n in names], dtype=float)
    axes = poses[:, :3, :3]
    points = -np.einsum("nji,nj->ni", axes, poses[:, :3, 3])
    if not np.isfinite(points).all():
        return None
    up = -np.mean(axes[:, 1], axis=0)
    if np.linalg.norm(up) < 0.25:
        return None
    up /= np.linalg.norm(up)
    # Keep the first image's viewing direction facing the top of the plot.
    right = np.cross(axes[0, 2], up)
    if np.linalg.norm(right) < 0.1:
        return None
    right /= np.linalg.norm(right)
    coords = points @ np.stack((right, -np.cross(up, right)), axis=1)
    span = np.max(np.ptp(coords, axis=0))
    if span < 1.0e-8:
        return None
    coords = (coords - 0.5 * (coords.min(axis=0) + coords.max(axis=0))) * 204 / span + np.array(
        [184, 120]
    )
    return [
        [capture(name), round(float(x), 2), round(float(y), 2)]
        for name, (x, y) in zip(names, coords, strict=True)
    ]


class SensorReview:
    """Keep excluded pixels out of the diagnostic images as well as the score."""

    def __init__(self, output):
        self.folder = output / "review"
        self.views = []
        self.paths = None

    def camera_paths(self, original, current):
        left, right = camera_path(original), camera_path(current)
        if left and right and [row[0] for row in left] == [row[0] for row in right]:
            self.paths = [left, right]

    def __call__(self, row, pictures, valid):
        if len(pictures) != 3 or not valid.any():
            raise ValueError("Each comparison requires the source and two rendered views")
        self.folder.mkdir(exist_ok=True)
        item = {
            "name": row["name"],
            "capture": capture(row["name"]),
            "coverage": float(valid.mean()),
            "before": row["baseline"]["psnr"],
            "after": row["enhanced"]["psnr"],
        }
        for key, pixels in zip(("photo", "previous", "current"), pictures, strict=True):
            if pixels.shape != (*valid.shape, 3) or pixels.dtype != np.uint8:
                raise ValueError("Expected matched sensor-grid RGB measurements")
            filename = f"{len(self.views):04d}-{key}.png"
            # A neutral value marks pixels that neither score can safely compare.
            Image.fromarray(np.where(valid[..., None], pixels, np.uint8(119))).save(
                self.folder / filename, compress_level=2
            )
            item[key] = filename
        self.views.append(item)

    def finish(self):
        metrics = json.loads((self.folder.parent / "metrics.json").read_text())
        held = set(metrics["test"]["times"])
        panels = [p for p in self.views if p["capture"] in held]
        if not panels:
            raise ValueError("No shared reporting exposures")
        write_json(self.folder / "views.json", panels)
        content = json.dumps(panels, ensure_ascii=False, allow_nan=False).replace("<", "\\u003c")
        template = Path(__file__).with_name("sensor_review.html").read_text()
        (self.folder / "index.html").write_text(
            template.replace("/*SAMPLES*/", content).replace(
                "/*TRAJECTORIES*/", json.dumps(self.paths, allow_nan=False)
            )
        )
