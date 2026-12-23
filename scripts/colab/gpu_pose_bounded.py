"""X4 bearing positioning with positive inverse depths and a fixed first observation.

The problem follows COLMAP 4.2.1's global positioner. Our double precision
implementation eliminates the per-ray and per-track variables on the GPU.
Only the small interpolating polynomial and convergence tests use host scalars.

Algorithm references
https://github.com/colmap/colmap/blob/4.2.1/src/colmap/estimators/global_positioning.cc
https://github.com/ceres-solver/ceres-solver/blob/2.2.0/internal/ceres/line_search.cc
"""

from __future__ import annotations

import math
import time

import numpy as np
import torch
from gpu_pose_schur import Graph, diagonal, inverse3, mv


def seeded_coordinates(frames, points, seed):
    """Match the Linux wheel's MT19937 draws and its right-to-left vector arguments."""
    if frames < 1 or points < 1 or not 0 <= seed < 2**32:
        raise ValueError("Invalid bearing initializer")
    rng = np.random.RandomState(seed)
    words = rng.randint(0, 2**32, size=(frames + points, 3, 2), dtype=np.uint32).astype(
        np.float64
    )
    uniform = (words[:, :, 0] * 2.0**-32 + words[:, :, 1]) * 2.0**-32
    coords = (100 * (2 * uniform - 1))[:, ::-1].copy()
    return coords[:frames], coords[frames:]


def initial_values(model, obs, seed):
    # Iterate the native maps when drawing, then permute into grouped track order.
    frames = np.array([fid for fid in model.frames if model.frame(fid).has_pose()])
    points = np.array(list(model.points3D))
    if not np.array_equal(np.sort(frames), obs["frame_ids"]) or not np.array_equal(
        np.sort(points), obs["point_ids"]
    ):
        raise ValueError(
            "Bearing observations do not cover the calibrated reconstruction"
        )
    centers, xyz = seeded_coordinates(len(frames), len(points), seed)
    point = int(points[0])
    first = model.points3D[point].track.elements[0]
    image = model.image(first.image_id)
    which = (
        (obs["point"] == np.searchsorted(obs["point_ids"], point))
        & (obs["cam"] == np.searchsorted(obs["frame_ids"], image.frame_id))
        & (obs["second"] == int(not image.is_ref_in_frame()))
    )
    fixed = np.flatnonzero(which)
    if len(fixed) != 1:
        raise ValueError("Ambiguous or missing fixed observation")
    return centers[np.argsort(frames)], xyz[np.argsort(points)], int(fixed[0])


def step_size(cost, slope, samples):
    """Minimize a Hermite interpolant, restricted to a contracting interval."""
    if len(samples) not in (1, 2):
        raise ValueError("Invalid line search samples")
    h = samples[-1][0]
    if h <= 0 or not np.isfinite(np.asarray(samples)).all():
        raise ValueError("Invalid line search samples")
    matrix, values = [], []
    degrees = np.arange(2, 2 * len(samples) + 2)
    # Use the latest step as a unit to avoid powers of very small numbers.
    for t, c, g in samples:
        x = t / h
        matrix.extend([x**degrees, degrees * x ** (degrees - 1)])
        values.extend([c - cost - slope * t, (g - slope) * h])
    try:
        higher = np.linalg.solve(np.asarray(matrix), values)
        coefficients = np.r_[0.0, slope * h, higher][::-1]
        roots = np.roots(np.polyder(coefficients))
    except np.linalg.LinAlgError as exc:
        raise ValueError("Ill-conditioned line search") from exc
    candidates = [0.001, 0.6, 0.3005] + [
        r.real for r in roots if 0.001 <= r.real <= 0.6 and abs(r.imag) < 1.0e-9
    ]
    return h * float(min(candidates, key=lambda u: np.polyval(coefficients, u)))


def combine_positions(rows):
    """Reject inconsistent trajectories before averaging the three central solves.

    All candidates have the same known rotations, point order and mean-centred
    world frame. The positive-depth solver sets the gauge with one observation.
    Normalize the remaining scale variation before comparing camera centres.
    """
    if len(rows) != 5:
        raise ValueError("A consensus needs five estimates")
    c = np.stack([row[0] for row in rows])
    xyz = np.stack([row[1] for row in rows])
    if (
        c.ndim != 3
        or c.shape[2] != 3
        or c.shape[1] < 6
        or xyz.ndim != 3
        or xyz.shape[2] != 3
        or not xyz.shape[1]
        or not np.isfinite(c).all()
        or not np.isfinite(xyz).all()
    ):
        raise ValueError("Invalid position ensemble")
    spans = np.linalg.norm(np.ptp(c, axis=1), axis=1)
    median = np.median(spans)
    if (
        not np.isfinite(spans).all()
        or spans.min() <= 0
        or spans.max() > 1.05 * spans.min()
    ):
        raise ValueError("Inconsistent reconstruction scale")
    factors = (median / spans)[:, None, None]
    c *= factors
    xyz *= factors
    distances = np.linalg.norm(c[:, None] - c[None, :], axis=-1)
    spread = np.percentile(distances, 95, axis=2) / median
    keep = np.argsort(spread.sum(axis=1), kind="stable")[:3]
    if spread[np.ix_(keep, keep)].max() > 0.003:
        raise ValueError("No consistent set of camera centres")
    stats = {"spans": spans.tolist(), "keep": keep.tolist(), "spread": spread.tolist()}
    return c[keep].mean(0), xyz[keep].mean(0), stats


def consensus(obs, initial, *, device="cuda"):
    """Reduce sensitivity to small perturbations in parallel accumulation order."""
    start = time.monotonic()
    # The same seed and same inputs make the point indices directly comparable.
    # Repeated CUDA reductions can follow slightly different optimization paths.
    rows = [position(obs, initial, device=device) for _ in range(5)]
    centers, xyz, profile = combine_positions(rows)
    profile.update(
        method="consensus",
        device=rows[0][2]["device"],
        seconds=time.monotonic() - start,
        trials=[row[2] for row in rows],
    )
    return centers, xyz, profile


@torch.no_grad()
def position(obs, initial_values, *, device="cuda", max_iterations=100, scale=0.1):
    """Solve a robust direction constraint for every observation in a stereo rig."""
    started = time.monotonic()
    graph = Graph(obs["point"], obs["cam"], len(obs["frame_ids"]), device)
    f, p = graph.cam, graph.point
    rays, offsets = [
        torch.as_tensor(obs[key], device=device, dtype=torch.float64)
        for key in ("bearing", "offset")
    ]
    centers, xyz = [
        torch.as_tensor(coords, dtype=rays.dtype, device=device).clone()
        for coords in initial_values[:2]
    ]
    fixed = initial_values[2]
    if not (
        scale > 0
        and max_iterations >= 1
        and 0 <= fixed < len(p)
        and centers.shape == (graph.ncam, 3)
        and xyz.shape == (graph.npoint, 3)
    ):
        raise ValueError("Invalid initial bearing problem")
    inv = torch.ones_like(rays[:, :1])
    eye = torch.eye(3, dtype=rays.dtype, device=device)[None]
    damping = 1.0e-4
    grow = 2.0
    accepted = backtracks = 0

    def residual(x, s):
        r = x * s - rays
        norm = r.square().sum(1, True).sqrt()
        cost = torch.where(
            norm <= scale, 0.5 * norm.square(), scale * (norm - 0.5 * scale)
        ).sum()
        return r, norm, cost

    x = xyz[p] - centers[f] - offsets
    r, norm, cost = residual(x, inv)
    initial = cost.item()
    for iteration in range(max_iterations):
        weights = scale / norm.clamp_min(scale)
        sq = x.square().sum(1, True).clamp_min_(1.0e-22)
        a = weights * inv.square()
        pdiag = graph.points(a)
        cdiag = graph.cameras(a)
        if iteration == 0:
            # Damping floors in original units after initial Jacobi scaling.
            min_cam = (1 + cdiag.sqrt()).square() * 1e-6
            min_point = (1 + pdiag.sqrt()).square() * 1e-6
            min_depth = (1 + (weights * sq).sqrt()).square() * 1e-6
        depth_diag = torch.maximum(weights * sq, min_depth) / weights
        q = (sq + damping * depth_diag).reciprocal()
        q[fixed] = 0.0
        # Eliminate the scalar depth for each ray and then the 3D point
        # for each track. The dense solve now has just three rows per frame.
        b = a[:, :, None] * (eye - x[:, :, None] * (x * q)[:, None, :])
        g = weights * inv * (r - x * (q * (x * r).sum(1, True)))
        ip = inverse3(
            graph.points(b)
            + damping * torch.maximum(pdiag, min_point)[:, :, None] * eye
        )
        camera_block = (
            graph.cameras(b) + damping * torch.maximum(cdiag, min_cam)[:, :, None] * eye
        )
        cross = torch.bmm(b, ip[p])
        h = diagonal(camera_block) - graph.product(cross, b)
        pg = graph.points(g)
        rhs = graph.cameras(g - mv(cross, pg[p]))
        dc = torch.linalg.solve(h, rhs.flatten()).reshape(-1, 3)
        dp = mv(ip, graph.points(mv(b, dc[f])) - pg)
        dx = dp[p] - dc[f]
        ds = -q * ((r + inv * dx) * x).sum(1, True)
        jac = inv * dx + ds * x
        predicted = (-weights * jac * (r + 0.5 * jac)).sum().item()
        slope = (weights * jac * r).sum().item()
        step = 1.0
        samples = []
        # Project to the positive half-line before evaluating the candidate.
        for trial in range(21):
            xp = x + dx * step
            sp = (inv + ds * step).clamp_min(1.0e-5)
            rp, new_norm, new_cost = residual(xp, sp)
            gain = (cost - new_cost).item()
            if gain >= -1e-4 * slope * step or trial == 20:
                break
            backtracks += 1
            grad = (
                (scale / new_norm.clamp_min(scale) * rp * (sp * dx + ds * xp))
                .sum()
                .item()
            )
            samples.append((step, new_cost.item(), grad))
            step = step_size(cost.item(), slope, samples[-2:]) if trial < 19 else 1.0
        rho = gain / max(predicted, 1e-24)
        if abs(gain) < 1.0e-5 * cost.item() and iteration > 4:
            break
        if gain > 0 and rho > 1e-3 and predicted > 0:
            centers.add_(dc, alpha=step)
            xyz.add_(dp, alpha=step)
            x, inv, r, norm, cost = xp, sp, rp, new_norm, new_cost
            accepted += 1
            damping = max(
                1.0e-16, damping * max(1.0 / 3.0, 1.0 - (2.0 * rho - 1.0) ** 3)
            )
            grow = 2.0
        else:
            damping *= grow
            grow *= 2.0
            if damping > 1.0e16:
                break
    if accepted < 1 or not math.isfinite(cost.item()) or cost.item() >= 0.5 * initial:
        raise ValueError("Bounded GPU positioning did not converge")
    origin = centers.mean(0)
    result = (centers - origin).cpu().numpy(), (xyz - origin).cpu().numpy()
    return (
        result[0],
        result[1],
        {
            "device": str(rays.device),
            "method": "bounded",
            "seconds": time.monotonic() - started,
            "iterations": iteration + 1,
            "accepted": accepted,
            "backtracks": backtracks,
            "initial": initial,
            "final": cost.item(),
            "rays": len(p),
            "minimum": int((inv <= 1.0e-5).sum().item()),
        },
    )
