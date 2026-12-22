"""Recover fine surface texture with training-only stereo before detail fitting."""

import argparse
import json
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from x4.human_volume import locate, within_volumes
from x4.refine_x4 import training_evidence
from x4.stereo_seeds import capture

CHECKPOINT = "trained_model_params.npz"


def textured(depth, valid, gradient, seed, slots=2450):
    """Pick local texture peaks in a neighbourhood with consistent observed depth."""
    kernel = np.ones((3, 3), np.uint8)
    observed = valid & np.isfinite(depth) & (depth > 0)
    # Reflecting the border can count an observation more than once.
    count = cv2.boxFilter(
        observed.astype("u1"), -1, (3, 3), normalize=False, borderType=cv2.BORDER_CONSTANT
    )
    near = cv2.erode(np.where(observed, depth, np.float32(1e20)), kernel)
    far = cv2.dilate(np.where(observed, depth, 0.0), kernel)
    stable = observed & (count >= 5) & (far < near * 1.065)
    rng = np.random.default_rng(seed)
    score = np.where(stable, gradient, 0) * (
        0.85 + 0.30 * rng.random(depth.shape, dtype=np.float32)
    )
    y, x = np.nonzero((score > 4) & (score >= cv2.dilate(score, kernel)))
    if len(x) > slots:
        order = np.argpartition(score[y, x], -slots)[-slots:]
        x, y = x[order], y[order]
    return y, x


def local_normals(z, k, r, valid, y, x):
    """Fit inverse depth around each candidate. Keep uncertain patches isotropic."""
    dy, dx = np.mgrid[-4:5, -4:5].reshape(2, -1)
    u, v = x[:, None] + dx, y[:, None] + dy
    h, w = z.shape
    inside = (u >= 0) & (v >= 0) & (u < w) & (v < h)
    u, v = u.clip(0, w - 1), v.clip(0, h - 1)
    d = z[v, u]
    observed = z[y, x, None]
    good = inside & valid[v, u] & (d > 0) & (np.abs(d - observed) < 0.075 * observed)
    # Relative inverse depth removes dependence on the scale of the reconstruction.
    target = np.divide(observed, d, where=good, out=np.zeros_like(d))
    matrix = np.stack([dx, dy, np.ones_like(dx)], axis=1)
    gram = good @ np.einsum("ij,ik->ijk", matrix, matrix).reshape(len(dx), 9)
    gram = gram.reshape(-1, 3, 3)
    rhs = target @ matrix
    coefficients = np.linalg.solve(gram + 1e-6 * np.eye(3), rhs[..., None])[..., 0]
    error = np.square(coefficients @ matrix.T - target) * good
    enough = good.sum(1) >= 26
    smooth = error.sum(1) <= 0.009**2 * good.sum(1)
    consistent = np.abs(coefficients[:, 2] - 1) < 0.014
    a, b, c = coefficients.T
    normal = np.column_stack([a, b, c - a * x - b * y]) @ k @ r
    normal /= np.maximum(np.linalg.norm(normal, axis=1, keepdims=True), 1e-8)
    normal[~(enough & smooth & consistent)] = 0
    return normal


def ellipse_geometry(normal, rays, sigma):
    """Match a thin patch to its tangent plane, extending it at grazing angles."""
    count = len(normal)
    q = np.tile([1.0, 0.0, 0.0, 0.0], (count, 1))
    radii = np.repeat(sigma[:, None], 3, axis=1)
    reliable = np.linalg.norm(normal, axis=1) > 0.95
    if not reliable.any():
        return q, radii
    n = normal[reliable]
    view = rays[reliable] / np.linalg.norm(rays[reliable], axis=1, keepdims=True)
    tangent = np.cross(n, view)
    parallel = np.linalg.norm(tangent, axis=1) < 1e-5
    axis = np.eye(3)[np.argmin(abs(n[parallel]), axis=1)]
    tangent[parallel] = np.cross(n[parallel], axis)
    tangent /= np.linalg.norm(tangent, axis=1, keepdims=True)
    basis = np.stack([tangent, np.cross(n, tangent), n], axis=-1)
    q[reliable] = Rotation.from_matrix(basis).as_quat()[:, [3, 0, 1, 2]]
    cosine = np.abs((n * view).sum(axis=1))
    radii[reliable, 1] *= np.clip(1 / np.sqrt(np.maximum(cosine, 0.2)), 1, 1.75)
    radii[reliable, 2] *= 0.28
    return q, radii


def candidates(name, data, folder, width, tree):
    with np.load(folder / Path(name).with_suffix(".npz")) as field:
        z, k, r, t = (field[key] for key in ("depth", "K", "rotation", "translation"))
    h, w = z.shape
    image = cv2.imread(str(data / "images" / name))
    mask = cv2.imread(str(data / "masks" / (name + ".png")), cv2.IMREAD_GRAYSCALE)
    if image is None or mask is None or mask.shape != image.shape[:2]:
        raise ValueError(f"Missing or misaligned training mask for {name}")
    low = cv2.resize(image, (w, h), interpolation=cv2.INTER_AREA)
    valid = cv2.resize(mask, (w, h), interpolation=cv2.INTER_AREA)
    valid = cv2.erode(valid, np.ones((5, 5), np.uint8)) == 255
    gray = cv2.cvtColor(low, cv2.COLOR_BGR2GRAY)
    texture = cv2.morphologyEx(gray, cv2.MORPH_GRADIENT, np.ones((3, 3), np.uint8))
    y, x = textured(z, valid, texture, capture(name))
    if not len(x):
        return None
    rays = np.column_stack([x, y, np.ones(len(x))]) @ np.linalg.inv(k).T
    distance = z[y, x]
    xyz = (rays * distance[:, None] - t) @ r
    scale = distance / (k[0, 0] * width / w)
    nearest = tree.query(xyz)[0]
    separation = nearest / scale
    # Avoid both subpixel duplication and starting a detached surface.
    use = (separation > 3.0) & (nearest < distance * 0.074)
    if not use.any():
        return None
    # Mix the footprint average with the aligned source pixel instead of
    # initializing all colour from the downsampled stereo map.
    px = (x.astype(np.float32) + 0.5) * (image.shape[1] / w) - 0.5
    py = (y.astype(np.float32) + 0.5) * (image.shape[0] / h) - 0.5
    high = cv2.remap(image, px[:, None], py[:, None], cv2.INTER_LINEAR)
    rgb = 0.40 * low[y, x, ::-1] + 0.60 * high[:, 0, ::-1]
    score = np.clip(separation, 3, 12) ** 0.85 * np.clip(texture[y, x], 6, 64) ** 0.65
    sigma = np.clip(0.31 * separation, 1.35, 3.45) * scale
    normal = local_normals(z, k, r, valid, y[use], x[use])
    return np.column_stack(
        [np.column_stack([xyz, rgb, sigma, score, separation, scale])[use], normal, rays[use] @ r]
    )


def spatial_budget(records, limit):
    """Prefer the strongest evidence in each cell at a depth-adaptive pixel pitch."""
    if not len(records) or limit <= 0:
        return records[:0]
    scale = records[:, 9]
    typical = np.median(scale)
    levels = np.clip(np.round(2 * np.log2(scale / typical)), -5, 5)
    pitch = typical * 3.8 * 2 ** (levels * 0.5)
    keys = np.column_stack([np.floor(records[:, :3] / pitch[:, None]), levels]).astype(np.int64)
    score = records[:, 7] * np.random.default_rng(65).uniform(0.8, 1.2, len(records))
    order = np.argsort(-score)
    _, unique = np.unique(keys[order], axis=0, return_index=True)
    return records[order[np.sort(unique)[:limit]]]


def collect(work, size, points, limit):
    from refine_room import load_colmap_scene

    data = work / "colmap-stereo"
    folder = work / "stereo"
    split = json.loads((work / "training/split.json").read_text())
    scene = load_colmap_scene(data, 1, *size, normalize_world_space=False)
    cameras = {c.image_name: c for c in scene.cameras}
    checked = training_evidence(cameras, split, folder, size)
    rows = checked["maps"]
    if not rows or limit <= 0:
        return np.empty((0, 16))
    tree = cKDTree(points)

    def gather(row):
        return candidates(row["view"], data, folder, size[0], tree)

    with ThreadPoolExecutor(5) as pool:
        items = [v for v in pool.map(gather, rows) if v is not None]
    if not items:
        return np.empty((0, 16))
    records = np.concatenate(items)
    initial = json.loads((data / "initialization.json").read_text())
    if initial.get("personVolumes"):
        frame, volumes, _ = locate(work, json.loads((folder / "metrics.json").read_text()))
        if not volumes:
            return np.empty((0, 16))
        records = records[~within_volumes(records[:, :3], frame, volumes)]
    return spatial_budget(records, limit)


def extend(arrays, new):
    count = len(new)
    quats, scales = ellipse_geometry(new[:, 10:13], new[:, 13:16], new[:, 6])
    extra = (
        new[:, :3],
        quats,
        np.log(scales),
        (new[:, 3:6] / 255.0 - 0.5) / 0.2820947918,
        np.zeros((count, *arrays[4].shape[2:])),
        np.full(count, -0.65),
    )
    return [
        np.concatenate([a, b.astype("f4")[None]], axis=1)
        for a, b in zip(arrays, extra, strict=True)
    ]


def prepare(work, output, size, far_field=False):
    from refine_room import FILE_FIELDS, model_from
    from studio_checkpoint import save_checkpoint

    output.mkdir()
    cv2.setNumThreads(1)
    base = work / "training"
    with np.load(base / CHECKPOINT) as ck:
        arrays = [ck[k] for k in FILE_FIELDS]
        active, maximum = int(ck["active_sh_degree"]), int(ck["max_sh_degree"])
    initial = arrays[0].shape[1]
    sky = None
    if not (work / "moving").is_dir():
        from x4.sky_geometry import prepare_sky

        arrays, sky = prepare_sky(work, arrays, evidence=output / "sky-evidence.npz")
    points = arrays[0][0]
    # Reserve headroom for learning new detail at directions without triangulated depth.
    if (work / "moving").is_dir():
        limit = max(0, min(80000, round(0.20 * len(points)), 615000 - len(points)))
    else:
        limit = max(0, min(140000, round(0.38 * len(points)), 550000 - len(points)))
    new = collect(work, size, points, limit)
    stats = dict(normalize_world_space=False, steps=0, size=size, input=initial, added=len(new))
    if sky is not None:
        stats["sky"] = sky
        stats["removed"] = sky["removed"]
        stats["added"] += sky["added"]
    arrays = extend(arrays, new) if len(new) else arrays
    if len(new):
        stats["medianSeparationPx"] = float(np.median(new[:, 8]))
        stats["oriented"] = int((np.linalg.norm(new[:, 10:13], axis=1) > 0.95).sum())
    if far_field:
        from x4.far_field import seed_background

        budget = 180000 if max(size) > 1152 else 95000
        arrays, background = seed_background(work, arrays, size, budget)
        stats["farField"] = background
        stats["added"] += background["added"]
    stats["total"] = int(arrays[0].shape[1])
    if stats["total"] != initial + stats["added"] - stats.get("removed", 0):
        raise ValueError("Inconsistent coarse and detail point counts")
    if stats["added"]:
        model = model_from(arrays)
        save_checkpoint(output / CHECKPOINT, model, "sh", active, maximum, stats)
    (output / "summary.json").write_text(json.dumps(stats, allow_nan=False, indent=2) + "\n")
    print(json.dumps(stats), flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--work", type=Path, required=True)
    cli.add_argument("--output", type=Path, required=True)
    cli.add_argument("--size", type=int, required=True)
    cli.add_argument("--height", type=int, required=True)
    cli.add_argument("--far-field", action="store_true")
    args = cli.parse_args()
    prepare(args.work, args.output, (args.size, args.height), args.far_field)
