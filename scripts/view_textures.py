"""Build gated, depth-warped RGB keyframes for the local WebGL viewer."""

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import cv2
import mlx.core as mx
import numpy as np

from refine_room import FILE_FIELDS, camera_batch_arrays, load_colmap_scene, model_from, render
from surface_evidence import verify_training_evidence


def choose_keyframes(cameras, count, scale):
    centers = np.array([-c.viewmat[:3, :3].T @ c.viewmat[:3, 3] for c in cameras])
    directions = np.array([c.viewmat[2, :3] for c in cameras])
    distances = np.linalg.norm(centers[:, None] - centers[None], axis=2) / max(scale, 1e-5)
    distances += 0.65 * np.arccos(np.clip(directions @ directions.T, -1, 1))
    selected = [0]
    while len(selected) < min(count, len(cameras)):
        nearest = distances[:, selected].min(axis=1)
        nearest[selected] = -1
        selected.append(int(np.argmax(nearest)))
    return [cameras[i] for i in sorted(selected)]


def project(depth, cam):
    h, w = depth.shape
    y, x = np.mgrid[:h, :w].astype(np.float32)
    rays = np.stack(
        [(x - cam.K[0, 2]) / cam.K[0, 0], (y - cam.K[1, 2]) / cam.K[1, 1], np.ones_like(x)], axis=-1
    )
    return (rays * depth[..., None] - cam.viewmat[:3, 3]) @ cam.viewmat[:3, :3]


def write_assets(dataset, training, checkpoint, depth, output, count=24):
    started = perf_counter()
    summary = json.loads((training / "training_summary.json").read_text())
    if summary["normalize_world_space"] or not 1 < count <= 24:
        raise ValueError("Expected original camera coordinates and 2–24 keyframes")
    proof = json.loads((depth / "summary.json").read_text())
    w, h = proof["size"]
    mx.set_default_device(mx.gpu)
    scene = load_colmap_scene(dataset, 1, w, h, normalize_world_space=False)
    held = verify_training_evidence(scene.cameras, (w, h), summary["test_every"], depth, proof)
    train = [c for c in scene.cameras if c.image_name not in held]
    if len(train) < 2:
        raise ValueError("At least two training views are required")
    cams = choose_keyframes(train, count, summary["scene_scale"])
    with np.load(checkpoint) as data:
        model = model_from([data[key] for key in FILE_FIELDS])
        degree = int(data["active_sh_degree"])
    proxy = mx.zeros((1, 1, model.means.shape[1], 2))
    measured_sources = {r["view"] for r in proof["maps"]}
    fields, photos, anchors, corrections = [], [], [], []
    for cam in cams:
        mat, intrinsic = camera_batch_arrays([cam], [0])
        render_rgb, inverse = render(model, mat, intrinsic, w, h, proxy, True, degree)
        inv = np.asarray(inverse)[0]
        z = np.divide(1.0, inv, out=np.zeros_like(inv), where=inv > 0.001)
        anchor = np.zeros((h, w), bool)
        if cam.image_name in measured_sources:
            with np.load(depth / Path(cam.image_name).with_suffix(".npz")) as f:
                stereo = f["depth"]
            anchor = (stereo > 0) & (abs(stereo - z) < 0.075 * stereo)
            z[anchor] = stereo[anchor]
        photo = cv2.imread(str(cam.image_path))
        if photo is None:
            raise FileNotFoundError(cam.image_path)
        fields.append(z)
        photos.append(cv2.resize(photo, (w, h), interpolation=cv2.INTER_AREA))
        expected = np.asarray(render_rgb)[0, :, :, ::-1] * 255
        delta = cv2.GaussianBlur(expected - photos[-1].astype("f4"), (0, 0), 6.0)
        corrections.append(np.clip(delta, -45, 45) * 0.66)
        anchors.append(anchor)
    centers = np.array([-c.viewmat[:3, :3].T @ c.viewmat[:3, 3] for c in cams])
    gw, gh = max(2, (w + 2) // 3), max(2, (h + 2) // 3)
    xs = np.linspace(0, w - 1, gw).round().astype(int)
    ys = np.linspace(0, h - 1, gh).round().astype(int)
    views = []
    output.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output) as staging:
        staging = Path(staging)
        for i, (cam, z) in enumerate(zip(cams, fields, strict=True)):
            world = project(z, cam)
            agrees = anchors[i].copy()
            neighbors = np.argsort(np.linalg.norm(centers - centers[i], axis=1))
            for j in [
                j for j in neighbors if j != i and cams[j].viewmat[2, :3] @ cam.viewmat[2, :3] > 0.80
            ][:4]:
                peer = cams[j]
                pos = world @ peer.viewmat[:3, :3].T + peer.viewmat[:3, 3]
                uvz = pos @ peer.K.T
                u, v = (uvz[..., :2] / np.maximum(pos[..., 2:], 1e-6)).transpose(2, 0, 1).astype("f4")
                peer_depth = cv2.remap(fields[j], u, v, cv2.INTER_NEAREST)
                peer_color = cv2.remap(photos[j], u, v, cv2.INTER_LINEAR)
                match = abs(peer_depth - pos[..., 2]) < 0.045 * np.maximum(pos[..., 2], 0)
                match &= np.max(cv2.absdiff(photos[i], peer_color), axis=2) <= 28
                agrees |= match & (peer_depth > 0)
            lo = cv2.erode(z, np.ones((5, 5), "u1"))
            hi = cv2.dilate(z, np.ones((5, 5), "u1"))
            agrees &= (lo > 0) & (hi < lo * 1.12)
            # Keep only neighborhoods with multiple local votes; avoid one-pixel color coincidences.
            agrees &= cv2.boxFilter(agrees.astype("f4"), -1, (5, 5)) >= 0.55
            d = np.where(agrees, z, 0)[np.ix_(ys, xs)]
            if np.count_nonzero(d) < 32:
                continue
            max_depth = float(np.quantile(d[d > 0], 0.995))
            d[d > max_depth] = 0
            step = max_depth / 65535.0
            quant = np.rint(d / step).astype("<u2")
            key = f"k{i:02d}"
            # Confidence fades to zero at the border of each measured patch.
            # A hard on/off cut makes source exposure differences visible as facets.
            interior = cv2.copyMakeBorder((quant > 0).astype("u1"), 1, 1, 1, 1, cv2.BORDER_CONSTANT)
            distance = cv2.distanceTransform(interior, cv2.DIST_L2, 3)[1:-1, 1:-1]
            confidence = np.rint(np.clip((distance - 0.9) / 4.5, 0, 1) * 255).astype("u1")
            (staging / (key + ".bin")).write_bytes(quant.tobytes() + confidence.tobytes())
            raw = cv2.imread(str(cam.image_path))
            scale = min(1.0, 1280 / max(raw.shape[:2]))
            if scale < 1:
                raw = cv2.resize(raw, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
            # Match low-frequency shading to the adjacent splat render while
            # preserving high-frequency detail from the actual source photograph.
            correction = cv2.resize(corrections[i], raw.shape[:2][::-1], interpolation=cv2.INTER_LINEAR)
            raw = np.rint(np.clip(raw.astype("f4") + correction, 0, 255)).astype("u1")
            if not cv2.imwrite(str(staging / (key + ".webp")), raw, [cv2.IMWRITE_WEBP_QUALITY, 88]):
                raise OSError("Failed to write texture")
            views.append(
                dict(
                    key=key,
                    source=cam.image_name,
                    center=centers[i].tolist(),
                    rotation=cam.viewmat[:3, :3].tolist(),
                    K=cam.K.tolist(),
                    step=step,
                    median=float(np.median(d[d > 0])),
                    coverage=float(np.mean(d > 0)),
                )
            )
        info = dict(version=2, size=[w, h], grid=[gw, gh], xs=xs.tolist(), ys=ys.tolist(), views=views)
        (staging / "index.json").write_text(json.dumps(info, separators=(",", ":")))
        for f in sorted(staging.iterdir(), key=lambda p: p.name == "index.json"):
            f.replace(output / f.name)
    print(
        f"Exported {len(views)} verified texture keyframes in {perf_counter() - started:.1f}s",
        flush=True,
    )
    return len(views)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for field in ("dataset", "training", "depth", "output"):
        parser.add_argument("--" + field, type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--count", type=int, default=24)
    args = parser.parse_args()
    args.checkpoint = args.checkpoint or args.training / "trained_model_params.npz"
    write_assets(**vars(args))
