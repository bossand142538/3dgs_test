"""Seed only directly measured stereo pixels in the older perspective CLI."""
from functools import lru_cache
from pathlib import Path

import cv2
import mlx.core as mx
import numpy as np
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

from refine_room import camera_batch_arrays, model_from, render

# A plane in camera space has inverse depth affine in image coordinates.
OFFSETS = np.arange(-8, 9, 4)
DX, DY = [axis.ravel() for axis in np.meshgrid(OFFSETS, OFFSETS)]
DESIGN = np.stack([DX / 8, DY / 8, np.ones_like(DX)], axis=-1)


def plane_samples(depth):
    """Estimate a tangent at measured pixels. Never infer missing depths."""
    height, width = depth.shape
    y, x = np.mgrid[8:height-8:3, 8:width-8:3].reshape(2, -1)
    neighborhood = depth[y[:, None] + DY, x[:, None] + DX]
    valid = (neighborhood > 0) & np.isfinite(neighborhood)
    supported = (valid.sum(axis=1) >= 9) & (depth[y,x] > 0) & np.isfinite(depth[y,x])
    for side in (DX < 0, DX > 0, DY < 0, DY > 0):
        supported &= valid[:, side].sum(axis=1) >= 2
    x, y, z, valid = x[supported], y[supported], neighborhood[supported], valid[supported]
    inverse = np.divide(1., z, out=np.zeros_like(z), where=valid)
    basis = valid[:, :, None] * DESIGN
    normal = basis.transpose(0, 2, 1) @ basis
    # Reject collinear samples whose plane slope is undetermined.
    eig = np.linalg.eigvalsh(normal)
    conditioned = eig[:, 0] > .035 * eig[:, -1]
    rhs = (basis * inverse[:, :, None]).sum(axis=1)
    coeff = np.linalg.solve(normal + 1e-7 * np.eye(3), rhs[..., None])[..., 0]
    predicted = coeff @ DESIGN.T
    center = np.maximum(1e-8, coeff[:, 2])
    residual = np.where(valid, abs(predicted - inverse), 0)
    keep = (conditioned & (coeff[:, 2] > 0) & (residual.max(axis=1) < .045 * center)
            & (abs(coeff[:, :2]).sum(axis=1) < .18 * center))
    return x[keep], y[keep], depth[y[keep], x[keep]], coeff[keep, :2] / 8


def place_surface_seeds(arrays, active_degree, cameras, depth_dir, info, max_seeds=12000):
    model = model_from(arrays)
    proxy = mx.zeros((1, 1, model.means.shape[1], 2))
    width, height = info["size"]
    by_name = {cam.image_name: cam for cam in cameras}
    tree = cKDTree(arrays[0][0])
    budget = min(max_seeds, max(1, len(tree.data) // 15))
    seeds = []
    rows = info["maps"]
    rng = np.random.default_rng(42)

    @lru_cache(maxsize=12)
    def photo(name):
        rgb = cv2.imread(str(by_name[name].image_path))
        if rgb is None:
            raise FileNotFoundError(by_name[name].image_path)
        return cv2.cvtColor(cv2.resize(rgb, (width, height), interpolation=cv2.INTER_AREA),
                            cv2.COLOR_BGR2RGB).astype(np.float32) / 255

    for row in rows:
        name = row["view"]
        cam = by_name[name]
        with np.load(depth_dir / Path(name).with_suffix(".npz")) as file:
            depth = file["depth"]
        x, y, z, slope = plane_samples(depth)
        if not len(z):
            continue
        # Backproject the actual stereo depths. The plane supplies orientation only.
        fx, fy = cam.K[0, 0], cam.K[1, 1]
        u, v = (x - cam.K[0, 2]) / fx, (y - cam.K[1, 2]) / fy
        rays = np.column_stack((u, v, np.ones(len(x))))
        rot, trans = cam.viewmat[:3, :3], cam.viewmat[:3, 3]
        world = (rays * z[:, None] - trans) @ rot
        color = photo(name)[y, x]
        view, intr = camera_batch_arrays([cam], [0])
        rendered, inv = render(model, view, intr, width, height, proxy, True, active_degree)
        deviation = abs(np.asarray(inv)[0, y, x] * z - 1)
        rgb_error = abs(np.asarray(rendered)[0, y, x] - color).mean(axis=1)
        radius = z / np.sqrt(fx * fy)
        separation = tree.query(world)[0]
        eligible = (separation > radius * 1.6) & ((deviation > .065) | (rgb_error > .068))
        agrees = np.zeros(len(x), dtype=np.int32)
        for peer_name in sorted(set(row["peers"]) - {name}):
            peer = by_name[peer_name]
            p = world @ peer.viewmat[:3, :3].T + peer.viewmat[:3, 3]
            q = p @ peer.K.T
            px, py = np.rint(q[:, :2] / np.maximum(q[:, 2:], 1e-8)).astype(np.int64).T
            inside = (p[:, 2] > 0) & (px >= 0) & (px < width) & (py >= 0) & (py < height)
            delta = abs(photo(peer_name)[py.clip(0, height-1), px.clip(0, width-1)] - color)
            agrees += inside & (delta.max(axis=1) < .08)
        indices = np.flatnonzero(eligible & (agrees >= 2))
        if not len(indices):
            continue
        n = min(len(indices), max(1, int(np.ceil(budget / len(rows)))))
        indices = rng.choice(indices, n, replace=False)
        # Plane normal from inverse-depth coefficients, rotated back to world axes.
        a, b = (slope[indices] * [fx, fy]).T
        c = 1/z[indices] - a*u[indices] - b*v[indices]
        normals = np.stack([a, b, c], axis=1) @ rot
        normals /= np.linalg.norm(normals, axis=1, keepdims=True)
        seeds.append((world[indices], color[indices], radius[indices], normals))

    if not seeds:
        return arrays, {"stereoSeeds": 0, "interpolatedSeeds": 0}
    xyz, color, radius, normal = [np.concatenate(col) for col in zip(*seeds)]
    # Consolidate repeated observations in 3D, without favoring the first camera.
    order = rng.permutation(len(xyz))
    ordered_tree = cKDTree(xyz)
    used = np.zeros(len(xyz), dtype=bool)
    unique = []
    for i in order:
        if not used[i]:
            unique.append(i)
            used[ordered_tree.query_ball_point(xyz[i], 1.7 * radius[i])] = True
        if len(unique) >= budget:
            break
    xyz, color, radius, normal = (arr[unique] for arr in (xyz, color, radius, normal))
    # Rotate local z onto the plane normal. The two equal tangential scales
    # make the orientation about that axis irrelevant.
    axis = np.eye(3)[np.argmin(abs(normal), axis=1)]
    tangent = np.cross(normal, axis)
    tangent /= np.linalg.norm(tangent, axis=1, keepdims=True)
    basis = np.stack([tangent, np.cross(normal, tangent), normal], axis=-1)
    quat = Rotation.from_matrix(basis).as_quat()[:, [3, 0, 1, 2]]
    scales = np.log(radius[:, None] * [1.85, 1.85, .32])
    features = (color - .5) / .28209479177387814
    rest = np.zeros((len(xyz), *arrays[4].shape[2:]), dtype=np.float32)
    logits = np.full((len(xyz), *arrays[5].shape[2:]), -.5, dtype=np.float32)
    new = (xyz, quat, scales, features, rest, logits)
    result = [np.concatenate([old, addition.astype(old.dtype)[None]], axis=1)
              for old, addition in zip(arrays, new, strict=True)]
    return result, {"stereoSeeds": len(xyz), "interpolatedSeeds": 0}
