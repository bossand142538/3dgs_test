"""Offline inspection of the actual three image observations of each verified seed.

The inspection is made after model selection. Its only image inputs are the
measured crops used by the independent verifier. It has no access to renders.
"""

import base64
import json
from pathlib import Path

import cv2
import numpy as np
from source_clock import capture_times


def frame_clock(sampling):
    if sampling.get("clock") != "decoded":
        return {}
    times = capture_times(sampling)
    return {
        i: (int(frame), round(float(times[i]), 6))
        for i, frame in zip(times, sampling["sourceFrames"], strict=True)
    }


def photo_patches(image, valid, pixels):
    """Reveal exactly the recorded colours in verified neighbourhoods only."""
    mask = np.zeros(valid.shape, "u1")
    x, y = pixels.T
    if not valid[y, x].all():
        raise ValueError("Cannot show an observation inside a person mask")
    mask[y, x] = 1
    visible = valid & (cv2.dilate(mask, np.ones((17, 17), "u1")) > 0)
    rgba = np.zeros((*valid.shape, 4), "u1")
    rgba[visible, :3] = image[visible]
    rgba[visible, 3] = 255
    ok, compressed = cv2.imencode(".png", rgba, [cv2.IMWRITE_PNG_COMPRESSION, 3])
    if not ok:
        raise OSError("Cannot encode the inspection")
    return base64.b64encode(compressed).decode("ascii")


def write_inspection(output, proof, sampling, views, groups, rows, pids, side, read):
    clock = frame_clock(sampling)
    sources = []
    # Three fixed records per point, in reference / witness 1 / witness 2 order.
    # Each contains the photo index, crop xy, sensor xy and projection residual.
    links = np.full((len(rows), 3, 6), np.nan, dtype="<f4")
    times = rows[:, [6, 10, 11]]
    for region, cameras in views.items():
        for t, pose in sorted(cameras.items()):
            i, j = np.nonzero((groups[:, None] == region) & (times == t))
            if not len(i):
                continue
            photo, valid, grid, raw_shape = read(pose, with_source=True)
            x = np.array([7, 12, 14])[j]
            coords = np.column_stack([rows[i, x], rows[i, x + 1]])
            projection, _ = pose.project(rows[i, :3], side)
            residual = np.linalg.norm(projection - coords, axis=1)
            pixels = np.rint(coords).astype(int)
            u, v = pixels.T
            links[i, j] = np.column_stack(
                [np.full(len(i), len(sources)), pixels, grid[v, u], residual]
            )
            frame, seconds = clock.get(t, (None, None))
            sources.append(
                dict(
                    time=int(t),
                    lens=pose.source.split("/", 1)[0] if sampling.get("paired") else "",
                    frame=frame,
                    seconds=seconds,
                    shape=raw_shape,
                    pixels=photo_patches(photo, valid, pixels),
                )
            )
    if not np.isfinite(links).all() or len(rows) != proof["verifiedSeeds"]:
        raise ValueError("Missing an observation from the verified point set")
    payload = dict(
        sha=proof["evidenceSHA256"],
        side=side,
        sources=sources,
        groups=groups.tolist(),
        points=pids.tolist(),
        links=base64.b64encode(links.tobytes()).decode("ascii"),
    )
    template = Path(__file__).with_name("edge_inspection.html").read_text()
    encoded = json.dumps(payload, allow_nan=False, separators=(",", ":")).replace("<", r"\u003c")
    with output.open("x") as stream:
        stream.write(template.replace("<!--OBSERVATIONS-->", encoded))
