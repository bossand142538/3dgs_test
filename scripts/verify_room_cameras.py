"""Verify camera registration and publish the observed pose counts."""

import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
import pycolmap

from room_pipeline import ROOM, publish


def camera_map(base, merged, reconstruction):
    scene = json.loads((ROOM.parent.parent / "scene.json").read_text())
    focus, up = np.asarray(scene["focus"]), np.asarray(scene["up"])
    start = next(iter(base.values())).projection_center() - focus
    horizontal = start - up * (start @ up)
    x_axis = horizontal / np.linalg.norm(horizontal)
    axes = np.stack([x_axis, np.cross(up, x_axis)], axis=1)
    radius = scene["radius"]

    def project(points):
        return (np.asarray(points) - focus) @ axes * (155 / radius) + [405, 238]

    page = Image.new("RGB", (810, 480), "#202721")
    draw = ImageDraw.Draw(page)
    points = [point.xyz for point in reconstruction.points3D.values()]
    for x, y in project(points):
        if 18 < x < 792 and 35 < y < 445:
            draw.point((x, y), fill="#46544b")
    route = project([merged[name].projection_center() for name in sorted(merged)])
    draw.line([tuple(xy) for xy in route], fill="#5e7166", width=1)
    for name, item in merged.items():
        x, y = project(item.projection_center())
        if name in base:
            draw.ellipse((x - 2.3, y - 2.3, x + 2.3, y + 2.3), fill="#bfc9b4")
        else:
            draw.ellipse((x - 3.1, y - 3.1, x + 3.1, y + 3.1), fill="#72dfab")
    draw.text((20, 13), "Camera positions · top view", fill="#e9f2e8")
    for x, color, label in [(20, "#bfc9b4", "Existing cameras"), (180, "#72dfab", "Added cameras"),
                            (330, "#46544b", "COLMAP points")]:
        draw.ellipse((x, 455, x + 8, 463), fill=color)
        draw.text((x + 14, 453), label, fill="#dbe4da")
    name = "cameras.webp"
    page.save(ROOM / name, quality=92)
    return {"path": name, "label": "ตำแหน่งกล้องจากมุมสูง · สีเขียวคือกล้องของเฟรมเสริม"}


def main():
    work = Path("work/room")
    baseline = pycolmap.Reconstruction("work/1080p/colmap/sparse")
    extended = pycolmap.Reconstruction(str(work / "colmap/sparse"))
    selections = json.loads((work / "selection.json").read_text())
    base = {image.name: image for image in baseline.images.values()}
    merged = {image.name: image for image in extended.images.values()}
    for name, image in base.items():
        np.testing.assert_allclose(merged[name].cam_from_world().matrix(), image.cam_from_world().matrix(),
                                   rtol=0, atol=1e-9)
        np.testing.assert_allclose(extended.cameras[merged[name].camera_id].params,
                                   baseline.cameras[image.camera_id].params, rtol=0, atol=1e-7)
    count = len(merged) - len(base)
    if count < 30:
        raise RuntimeError(f"Only {count} new frames registered")
    information = {"originalFrames": len(base), "registeredAdded": count,
                   "selectedAdded": len(selections["supplemental"]), "holdout": selections["holdout"],
                   "reprojectionError": extended.compute_mean_reprojection_error()}
    (work / "registration.json").write_text(json.dumps(information, indent=2) + "\n")
    publish("cameras", "done", "ยืนยันว่ากล้องเดิมคงพิกัดเดิม และลงทะเบียนกล้องของเฟรมเสริมแล้ว",
            current=4, total=4, images=[camera_map(base, merged, extended)],
            metrics={"กล้องเดิม": len(base), "กล้องเพิ่ม": count, "กล้องรวม": len(merged)})
    print(information)


if __name__ == "__main__":
    main()
