"""Initialize poorly triangulated distant backgrounds from training images only."""

from __future__ import annotations

import math

import numpy as np
import torch


@torch.no_grad()
def distant_seeds(targets, views, matrices, intrinsics, scale, *, columns=512):
    """Accumulate low-variance colors at stable far-field directions on the GPU.

    A pole-aligned, equal-area grid works even on a tilted camera rig. Require
    multiple camera times and held-out directions are never read. These are
    radiance initialization samples, never measured structure or depth targets.
    """
    rows = columns // 2
    if len(views) < 8 or columns < 8 or columns % 2 or not scale > 0:
        raise ValueError("Invalid distant seed settings")
    device = matrices.device
    ids = [v.index for v in views]
    from train_data import capture

    times = [capture(v)[0] for v in views]
    if any(t % 13 == 7 for t in times):
        raise ValueError("Distant colors must come only from training images")
    indices = torch.tensor(ids, device=device)
    clock = torch.tensor(times, device=device)
    frames = matrices[indices]
    rotation = frames[:, :3, :3]
    centers = -(rotation.transpose(1, 2) @ frames[:, :3, 3:4]).squeeze(-1)
    center = centers.median(0).values
    radius = torch.maximum(
        centers.sub(center).norm(dim=1).max() * 1.5, centers.new_tensor(6 * scale)
    )
    images = targets.storage
    _, height, width, _ = images.shape
    stride = max(1, max(height, width) // 40)
    y, x = torch.meshgrid(
        torch.arange(stride // 2, height, stride, device=device),
        torch.arange(stride // 2, width, stride, device=device),
        indexing="ij",
    )
    pixels = torch.stack(
        [x.flatten() + 0.5, y.flatten() + 0.5, torch.ones(x.numel(), device=device)], 1
    )
    # Slice before indexing so only a small, uniformly sampled subset enters VRAM.
    sampled = images[:, stride // 2 :: stride, stride // 2 :: stride]
    colors = sampled[indices.to(sampled.device)].to(device).reshape(len(ids), -1, 4)
    world = (pixels @ torch.linalg.inv(intrinsics[indices]).transpose(1, 2)) @ rotation
    directions = torch.nn.functional.normalize(world, dim=2)
    origin = (centers - center)[:, None]
    b = (directions * origin).sum(-1)
    distance = (b.square() + radius.square() - origin.square().sum(-1)).clamp_min(
        0
    ).sqrt() - b
    shell = (origin + directions * distance[..., None]) / radius
    col = (
        (torch.atan2(shell[..., 0], shell[..., 2]) / (2 * math.pi) + 0.5) * columns
    ).long() % columns
    row = ((0.5 - shell[..., 1] * 0.5) * rows).long().clamp(0, rows - 1)
    valid = colors[..., 3] > 0
    bins = (row * columns + col)[valid]
    rgb = colors[valid][:, :3].float() / 255
    time_ids = clock[:, None].expand_as(valid)[valid]
    n = columns * rows
    sums = rgb.new_zeros((n, 10))
    values = torch.cat(
        [rgb, rgb.square(), shell[valid], torch.ones_like(rgb[:, :1])], dim=1
    )
    sums.index_add_(0, bins, values)
    low = time_ids.new_full((n,), torch.iinfo(time_ids.dtype).max)
    high = time_ids.new_zeros((n,))
    low.scatter_reduce_(0, bins, time_ids, "amin")
    high.scatter_reduce_(0, bins, time_ids, "amax")
    count = sums[:, 9:]
    mean = sums[:, :9] / count.clamp_min(1)
    variance = (mean[:, 3:6] - mean[:, :3].square()).clamp_min(0).mean(1)
    selected = (count[:, 0] >= 6) & (high - low >= 5) & (variance <= 0.09**2)
    unit = torch.nn.functional.normalize(mean[selected, 6:9], dim=1)
    points = center + unit * radius
    color = (mean[selected, :3] * 255).round().clamp(0, 255)
    return (
        points.cpu().numpy().astype(np.float32),
        color.byte().cpu().numpy(),
        {
            "source": "training views only",
            "grid": [columns, rows],
            "radius": radius.item(),
            "seeds": len(points),
            "sampled_pixels": len(rgb),
            "views": len(views),
            "note": "Distant radiance initialization; not metric depth.",
        },
    )
