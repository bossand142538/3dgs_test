"""Damped bundle adjustment for a calibrated two-lens OPENCV_FISHEYE rig.

A shared six-parameter sensor transform is optimized alongside each rig pose.
The optical model is fixed. This avoids approximating a fisheye as a pinhole.
"""

from __future__ import annotations

import time

import torch
from gpu_pose_schur import Graph, diagonal, inverse3, mv


def project(xyz, k, *, derivative=True):
    """COLMAP equidistant projection and its 2 by 3 analytic Jacobian."""
    u, v, z = xyz.unbind(-1)
    fx, fy, cx, cy, a, b, c, d = k.unbind(-1)
    r = torch.hypot(u, v).clamp_min_(1e-14)
    angle = torch.atan2(r, z)
    t = angle.square()
    dist = angle * (1 + t * (a + t * (b + t * (c + t * d))))
    g = dist / r
    pixel = torch.stack([cx + fx * u * g, cy + fy * v * g], dim=-1)
    if not derivative:
        return pixel
    slope = 1 + t * (3 * a + t * (5 * b + t * (7 * c + t * 9 * d)))
    radial = slope / (r.square() + z.square()).clamp_min_(1e-24)
    h = (radial * z - g) / r.square()
    cross = h * u * v
    jac = torch.stack(
        [
            fx * (g + h * u * u),
            fx * cross,
            -fx * radial * u,
            fy * cross,
            fy * (g + h * v * v),
            -fy * radial * v,
        ],
        dim=-1,
    ).reshape(-1, 2, 3)
    return pixel, jac


def skew(v):
    a, b, c = v.unbind(-1)
    o = torch.zeros_like(a)
    return torch.stack([o, -c, b, c, o, -a, -b, a, o], -1).reshape(-1, 3, 3)


def pose_step(pose, delta):
    """Left rotation update and an additive camera-coordinate translation."""
    if delta.shape[-1] == 3:
        out = pose.clone()
    else:
        w = delta[:, 3:]
        t = w.norm(dim=-1).view(-1, 1, 1)
        s = skew(w)
        rot = (
            torch.eye(3, device=w.device, dtype=w.dtype)[None]
            + torch.sinc(t / torch.pi) * s
            + 0.5 * torch.sinc(t / (2 * torch.pi)).square() * (s @ s)
        )
        out = rot @ pose
    out[:, :, 3] += delta[:, :3]
    return out


def damp(matrix, amount):
    values = matrix.diagonal(dim1=-2, dim2=-1)
    return matrix + torch.diag_embed(values.clamp_min(1e-10) * amount)


def pose_jacobian(j, xyz, fixed):
    if fixed:
        return j
    return torch.cat([j, torch.linalg.cross(xyz[:, None, :], j)], dim=2)


def schur_step(graph, jc, js, jp, residual, damping):
    """Eliminate all point blocks while retaining the common non-reference sensor."""
    p, f = graph.point, graph.cam
    d = jc.shape[-1]
    jt, st, pt = [j.transpose(1, 2) for j in (jc, js, jp)]
    cpoint = torch.bmm(jt, jp)
    spoint = graph.points(torch.bmm(st, jp))
    pinv = inverse3(damp(graph.points(torch.bmm(pt, jp)), damping))
    pg = graph.points(mv(pt, residual))
    bc = torch.bmm(cpoint, pinv[p])
    bs = torch.bmm(spoint, pinv)
    scc = diagonal(damp(graph.cameras(torch.bmm(jt, jc)), damping)) - graph.product(
        bc, cpoint
    )
    scs = graph.cameras(
        torch.bmm(jt, js) - torch.bmm(bc, spoint[p].transpose(1, 2))
    ).reshape(-1, d)
    sss = damp(torch.bmm(st, js).sum(0), damping) - torch.bmm(
        bs, spoint.transpose(1, 2)
    ).sum(0)
    rhs_c = graph.cameras(mv(bc, pg[p]) - mv(jt, residual)).flatten()
    rhs_s = mv(bs, pg).sum(0) - mv(st, residual).sum(0)
    matrix = torch.cat([torch.cat([scc, scs], 1), torch.cat([scs.T, sss], 1)])
    # Anchor the first camera. Damping regularizes the residual common-scale degree.
    rhs = torch.cat([rhs_c, rhs_s])
    solution = torch.linalg.solve(matrix[d:, d:], rhs[d:]).view(-1, d)
    cameras = torch.cat([solution.new_zeros(1, d), solution[:-1]], dim=0)
    sensor = solution[-1:]
    gradient = pg + graph.points(mv(cpoint.transpose(1, 2), cameras[f]))
    gradient += torch.matmul(sensor, spoint).squeeze(1)
    points = -mv(pinv, gradient)
    return cameras, sensor, points


class Problem:
    def __init__(self, obs, device="cuda"):
        self.graph = Graph(obs["point"], obs["cam"], len(obs["pose"]), device)
        self.second = torch.as_tensor(obs["second"], device=device, dtype=torch.long)
        self.pose, self.sensor, self.xyz, self.uv, intrinsics = [
            torch.as_tensor(obs[key], device=device, dtype=torch.float64)
            for key in ("pose", "sensor", "xyz", "uv", "intrinsic")
        ]
        self.sensor = self.sensor[None]
        self.k = intrinsics[self.second]
        self.eye = torch.eye(3, device=device, dtype=torch.float64)[None]

    def evaluate(self, pose, sensor, xyz, *, fixed, linearize, huber):
        f, p = self.graph.cam, self.graph.point
        body = mv(pose[:, :, :3][f], xyz[p]) + pose[:, :, 3][f]
        extra = torch.cat([self.eye, sensor[:, :, :3]], 0)[self.second]
        cam = mv(extra, body) + self.second[:, None] * sensor[:, :, 3]
        result = project(cam, self.k, derivative=linearize)
        residual = (result[0] if linearize else result) - self.uv
        length = residual.norm(dim=1)
        # Match the camera's positive-z projection domain. Suppress invalid
        # Jacobians but keep a penalty so crossing the lens cannot improve cost.
        valid = cam[:, 2] > 1e-10
        length = torch.where(valid, length, 50.0)
        cost = torch.where(
            length < huber, 0.5 * length.square(), huber * (length - 0.5 * huber)
        ).sum()
        if not linearize:
            return cost
        weight = (valid * (huber / length.clamp_min(huber)).sqrt())[:, None]
        jc = result[1] * weight[:, None]
        body_j = torch.bmm(jc, extra)
        jp = torch.bmm(body_j, pose[:, :, :3][f])
        js = pose_jacobian(jc * self.second[:, None, None], cam, fixed)
        return cost, (pose_jacobian(body_j, body, fixed), js, jp, residual * weight)

    @torch.no_grad()
    def solve(self, *, fixed=False, iterations=20, huber=1.0):
        start = time.monotonic()
        damping = 1e-4
        args = {"fixed": fixed, "huber": huber}
        state = (self.pose, self.sensor, self.xyz)
        accepted, linearization = 0, None
        for i in range(iterations):
            if linearization is None:
                cost, linearization = self.evaluate(*state, linearize=True, **args)
                if i == 0:
                    initial = float(cost)
            dc, ds, dp = schur_step(self.graph, *linearization, damping)
            step = (pose_step(state[0], dc), pose_step(state[1], ds), state[2] + dp)
            trial = self.evaluate(*step, linearize=False, **args)
            reduction = float(cost - trial)
            if reduction > 0:
                accepted += 1
                state = step
                cost = trial
                linearization = None
                if reduction < float(cost) * 1e-5:
                    break
                damping = max(1e-10, 0.4 * damping)
            else:
                damping *= 8
                if damping > 1e3:
                    break
        if not torch.isfinite(cost).item() or float(cost) > initial:
            raise ValueError("Non-finite or increasing bundle adjustment cost")
        self.pose, self.sensor, self.xyz = state
        return {
            "initial": initial,
            "final": float(cost),
            "iterations": i + 1,
            "steps": accepted,
            "fixed": fixed,
            "seconds": time.monotonic() - start,
            "device": str(self.xyz.device),
        }

    def solution(self):
        return tuple(a.cpu().numpy() for a in (self.pose, self.sensor[0], self.xyz))
