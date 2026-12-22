"""Paired, unretouched checkpoint renders for inspection outside published jobs."""

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image
from x4.evaluate_cleanup import trajectory_alignment
from x4.stereo_seeds import capture


@dataclass
class Shot:
    key: str
    group: str
    time: int
    eye: np.ndarray
    axes: np.ndarray
    k: np.ndarray
    size: tuple
    near: float = 0.0


def square_k(side, focal):
    return np.array([[focal, 0, side / 2], [0, focal, side / 2], [0, 0, 1.0]])


def center(view):
    return -view.viewmat[:3, :3].T @ view.viewmat[:3, 3]


def framing_views(reconstruction, cameras, test, rig):
    """Use held pose centres. Frame inferred occlusions or perturb an orbit."""
    import pycolmap
    from scene_publication import framing
    from x4.completion import viewpoints
    from x4.human_volume import locate

    poses = [c for c in cameras.values() if capture(c.image_name) in test]
    if rig:
        frame, volumes, _ = locate(
            reconstruction, json.loads((reconstruction / "stereo/metrics.json").read_text())
        )
        side = 1088
        for i, v in enumerate(volumes):
            for j, view in enumerate(viewpoints(poses, frame, v, side)[:5]):
                yield Shot(
                    f"completion-{i}-{j}",
                    f"บริเวณที่เคยถูกบัง {i + 1}",
                    view.time,
                    view.eye,
                    view.axes,
                    square_k(side, view.focal),
                    (side, side),
                )
        return
    scene = pycolmap.Reconstruction(reconstruction / "colmap/sparse")
    focus, radius, up, walk = framing(list(scene.images.values()), False)
    if walk or not poses:
        return
    w, h = 1440, 900
    for i in np.linspace(0, len(poses) - 1, min(9, len(poses))).round().astype(int):
        cam = poses[i]
        focal = 1.02 * cam.K[0, 0] * w / (cam.K[0, 2] * 2)
        k = np.array([[focal, 0, w / 2], [0, focal, h / 2], [0, 0, 1.0]])
        for key, group, distance, rise in [
            ("raised", "มุมยกสูง", 1.16, 0.31),
            ("inward", "มุมขยับเข้าด้านใน", 0.81, 0.085),
            ("close", "มุมระยะใกล้", 0.64, 0.016),
        ]:
            eye = focus + distance * (center(cam) - focus) + up * rise * radius
            forward = focus - eye
            if np.linalg.norm(forward) < 1.0e-5:
                continue
            forward /= np.linalg.norm(forward)
            right = np.cross(-up, forward)
            if np.linalg.norm(right) < 1.0e-5:
                continue
            right /= np.linalg.norm(right)
            axes = np.stack([right, np.cross(forward, right), forward])
            yield Shot(
                f"{key}-{i:02d}",
                group,
                capture(cam.image_name),
                eye,
                axes,
                k,
                (w, h),
                0.24 * radius,
            )


def reference_views(metrics, cameras, rig):
    """Prioritise area in the reference labels only, never an improvement score."""
    test = set(metrics["test"]["times"])
    rows = [r for r in metrics["views"] if capture(r["name"]) in test and "psnr" in r["baseline"]]
    selected = set()
    groups = (
        [("panes", "หน้าต่าง"), ("chairs", "เก้าอี้"), ("mirrors", "กระจกเงา"), ("tables", "โต๊ะ")]
        if rig
        else [("buildings", "อาคาร"), ("ground", "พื้น"), ("sky", "ท้องฟ้า")]
    )

    def frame(name, key, label):
        view = cameras[name]
        width = min(2048, metrics["render_size"])
        height = round(width * view.K[1, 2] / view.K[0, 2])
        k = view.K * np.array([[width / (2 * view.K[0, 2])], [height / (2 * view.K[1, 2])], [1.0]])
        return Shot(
            key, label, capture(name), center(view), view.viewmat[:3, :3], k, (width, height)
        )

    for group, label in groups:

        def pixels(row, group=group):
            return row["baseline"].get("semantic", {}).get(group, {}).get("pixels", 0)

        names = [
            r["name"]
            for r in sorted(rows, key=pixels, reverse=True)
            if pixels(r) > 1024 and r["name"] not in selected
        ]
        for i, name in enumerate(names[:3]):
            yield frame(name, f"{group}-{i}", label)
            selected.add(name)
    rest = [r["name"] for r in rows if r["name"] not in selected]
    for i in np.linspace(0, len(rest) - 1, min(5, len(rest))).round().astype(int):
        yield frame(rest[i], f"test-{i:02d}", "ตำแหน่งกล้องที่กันไว้")


def transform(shot, alignment):
    """Invert the world similarity without changing focal length or optical axis."""
    metrics, before, after, axes = alignment
    scale = metrics["depth_scale"]
    eye = (shot.eye - after) @ axes.T / scale + before
    return eye, shot.axes @ axes.T, scale


def draw(checkpoint, shots, output, label, alignment):
    import mlx.core as mx
    from refine_room import render
    from train_360_points_multiview_3dgs_mlx import load_sh_checkpoint
    from verify_scene import digest

    with np.load(checkpoint) as data:
        degree = int(data["active_sh_degree"])
    model = load_sh_checkpoint(checkpoint, degree)
    proxy = mx.zeros((1, 1, model.means.shape[1], 2))
    rows = []
    for shot in shots:
        eye, axes, scale = transform(shot, alignment) if alignment else (shot.eye, shot.axes, 1.0)
        mat = np.eye(4)
        mat[:3, :3], mat[:3, 3] = axes, -axes @ eye
        view = mx.array(mat[None, None], mx.float32)
        k = mx.array(shot.k[None, None], mx.float32)
        color, inv, alpha = render(model, view, k, *shot.size, proxy, True, degree, with_alpha=True)
        pixels = np.uint8(np.clip(np.asarray(color[0]) * 255.0 + 0.5, 0, 255))
        filename = f"{shot.key}-{label}.jpg"
        path = output / filename
        Image.fromarray(pixels).save(path, quality=98, subsampling=0)
        valid = np.asarray(alpha[0]) > 0.1
        row = dict(
            file=filename,
            sha256=digest(path),
            pose=mat.tolist(),
            transparent=float(1.0 - valid.mean()),
        )
        if shot.near:
            z = scale / np.maximum(np.asarray(inv[0]), 1.0e-6)
            row.update(earlySurface=float(np.mean(valid & (z < shot.near))))
        rows.append(row)
    return rows


def inspection(old, work, before, after, output):
    from verify_scene import digest, write_json
    from x4.human_volume import geometry_cameras

    metrics = json.loads((output / "metrics.json").read_text())
    held = set(metrics["holdout_times"])

    def indexed(root):
        return {c.image_name: c for c in geometry_cameras(root, set())}

    previous, current = indexed(old), indexed(work)
    alignment = trajectory_alignment(previous, current, held)
    rig = (work / "moving").is_dir()
    shots = list(reference_views(metrics, current, rig))
    shots.extend(framing_views(work, current, set(metrics["test"]["times"]), rig))
    if not shots:
        raise ValueError("No common review views")
    review = output / "review"
    review.mkdir()
    left = draw(before, shots, review, "before", alignment)
    right = draw(after, shots, review, "after", None)
    panels = [
        dict(
            name=s.key,
            group=s.group,
            time=s.time,
            grid=s.size,
            K=s.k.tolist(),
            near=s.near,
            before=a,
            after=b,
        )
        for s, a, b in zip(shots, left, right, strict=True)
    ]
    manifest = dict(
        before=digest(before),
        after=digest(after),
        alignment=alignment[0],
        rule="Direct MLX renders. Synthetic poses have no reference. earlySurface is the fraction with alpha > 0.1 and depth < 0.24 orbit radius. Transparent is the fraction with alpha <= 0.1.",
        panels=panels,
    )
    write_json(review / "views.json", manifest)
    template = (Path(__file__).with_name("inspection.html")).read_text()
    # Only internally generated group labels, camera indices and names are sent to the page.
    value = json.dumps(
        [
            dict(
                group=p["group"],
                time=p["time"],
                before=p["before"]["file"],
                after=p["after"]["file"],
            )
            for p in panels
        ],
        ensure_ascii=False,
    ).replace("<", "\\u003c")
    (review / "index.html").write_text(template.replace("/*PANELS*/", value))
