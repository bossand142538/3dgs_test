"""Robust calibrated positioning from bearing tracks with a fixed camera baseline."""

import time

import torch
from gpu_pose_schur import Graph, diagonal, inverse3, mv


@torch.no_grad()
def position(
    obs, device="cuda", max_iterations=70, scale=0.1, debug=False, initial_depth=20.0
):
    """Solve bearing = inverse_depth * (point - center - rotated_lens_offset).

    Eliminate the per-ray scale exactly from each damped normal equation,
    eliminate the remaining 3D points by track, then solve only for centers.
    A positive depth bound keeps rays on the measured side of each sensor.
    """
    start = time.monotonic()
    graph = Graph(obs["point"], obs["cam"], len(obs["frame_ids"]), device)
    f, p = graph.cam, graph.point
    rays, offsets = [
        torch.as_tensor(obs[k], device=device, dtype=torch.float64)
        for k in ("bearing", "offset")
    ]
    ones = torch.ones_like(rays[:, :1])
    eye = torch.eye(3, dtype=rays.dtype, device=device)[None]
    # Seed all depths at one common distance. With fixed depth the first
    # iteration is a linear least squares problem and needs no random starts.
    centers = rays.new_zeros((graph.ncam, 3))
    xyz = graph.points(rays * initial_depth + offsets) / graph.points(ones)
    inv = ones / initial_depth
    damping = 0.0005
    accepted = 0

    def residual(x, s):
        r = x * s - rays
        length = r.square().sum(dim=1, keepdim=True).sqrt()
        loss = torch.where(
            length <= scale, 0.5 * length.square(), scale * (length - 0.5 * scale)
        )
        return r, length, loss.sum()

    x = xyz[p] - centers[f] - offsets
    r, norm, value = residual(x, inv)
    initial = value.item()
    for iteration in range(max_iterations):
        wt = scale / norm.clamp_min(scale)
        if iteration == 0:
            # Do not let an extremely bad initial ray dominate the starting geometry.
            wt = ones
        sq = x.square().sum(1, keepdim=True).clamp_min(1e-24)
        inv_h = (sq * (1 + damping)).reciprocal() if iteration else torch.zeros_like(sq)
        a = wt * inv.square()
        b = a[:, :, None] * (eye - x[:, :, None] * (x * inv_h)[:, None, :])
        g = wt * inv * (r - x * (inv_h * (x * r).sum(1, keepdim=True)))
        point_inv = inverse3(graph.points(b + (a * damping)[:, :, None] * eye))
        cross = torch.bmm(b, point_inv[p])
        camera_diagonal = graph.cameras(b + (a * damping)[:, :, None] * eye)
        h = diagonal(camera_diagonal) - graph.product(cross, b)
        pg = graph.points(g)
        cam_rhs = graph.cameras(g - mv(cross, pg[p]))
        # Damping removes the free common translation. Recenter after acceptance.
        dc = torch.linalg.solve(h, cam_rhs.flatten()).reshape(-1, 3)
        dp = mv(point_inv, graph.points(mv(b, dc[f])) - pg)
        change = dp[p] - dc[f]
        step_x = x + change
        # Minimize the scalar nuisance parameter explicitly at each proposal.
        # A wrong-way observation is retained with a bounded positive inverse depth.
        step_s = (
            (step_x * rays).sum(1, keepdim=True)
            / step_x.square().sum(1, keepdim=True).clamp_min(1e-24)
        ).clamp_min_(1e-5)
        new_r, new_norm, new_value = residual(step_x, step_s)
        reduction = (value - new_value).item()
        if debug:
            print(iteration, float(value), float(new_value), damping, flush=True)
        if reduction > 0:
            centers += dc
            xyz += dp
            x, inv = step_x, step_s
            r, norm, value = new_r, new_norm, new_value
            damping = max(damping * 0.4, 1e-9)
            accepted += 1
            if reduction < 1e-5 * value.item():
                break
        else:
            damping *= 5
            if damping > 1e4:
                break
    if not accepted or not value.isfinite().item() or value.item() >= 0.5 * initial:
        raise ValueError("The GPU positioning solver did not converge")
    origin = centers.mean(dim=0)
    result = (centers - origin).cpu().numpy(), (xyz - origin).cpu().numpy()
    return (
        result[0],
        result[1],
        {
            "device": str(rays.device),
            "seconds": time.monotonic() - start,
            "iterations": iteration + 1,
            "accepted": accepted,
            "initial": initial,
            "final": value.item(),
            "rays": len(p),
        },
    )
