"""Constrain newly interpolated surfaces with the training pixels they actually affect."""

import cv2
import numpy as np
from x4.stereo_seeds import capture


def patch_views(cameras, held, positions, size, limit=32):
    """Use at most one orientation per physical exposure, spread along the path."""
    points = positions[:: max(1, len(positions) // 1024)]
    candidates = {}
    for cam in cameras:
        time = capture(cam.image_name)
        if cam.image_name in held:
            continue
        rays = points @ cam.viewmat[:3, :3].T + cam.viewmat[:3, 3]
        uvz = rays @ cam.K.T
        xy = uvz[:, :2] / np.maximum(uvz[:, 2:], 1e-6)
        inside = (rays[:, 2] > 0) & ((xy > 1) & (xy < np.array(size) - 1)).all(axis=1)
        if np.mean(inside) < 0.02:
            continue
        score = inside.sum() / np.median(rays[inside, 2])
        if time not in candidates or candidates[time][0] < score:
            candidates[time] = score, cam
    if not candidates:
        return []
    bins = np.array_split(sorted(candidates), min(limit, len(candidates)))
    return [candidates[max(group, key=lambda t: candidates[t][0])][1] for group in bins]


def supported_updates(mass, residual, opacity, directions):
    """Require independent viewpoints and consistent colour before changing a patch."""
    valid = mass > 0.035
    samples = valid.sum(0)
    weights = np.minimum(1, np.sqrt(np.maximum(mass, 0))) * valid
    weights /= np.maximum(weights.sum(0, keepdims=True), 1e-6)
    diversity = 1 - np.sum(np.sum(directions * weights[..., None], axis=0) ** 2, axis=1)
    supported = (samples >= 3) & (diversity > 0.004)
    correction = np.sum(residual * weights[..., None], axis=0)
    variance = np.sum((residual - correction) ** 2 * weights[..., None], axis=0)
    consistent = supported & (variance.max(axis=1) < 0.08**2)
    color = np.where(consistent[:, None], np.clip(0.9 * correction, -0.14, 0.14), 0)
    # Positive gradients from different unmasked views indicate an estimate
    # covering a better observed surface. Reduce only the estimated layer.
    conflict = np.sum((opacity > 0.003) * weights, axis=0) >= 0.60
    avg = np.sum(np.clip(opacity, -0.1, 0.1) * weights, axis=0)
    attenuation = np.where(supported & conflict, np.clip(55 * avg, 0, 2.2), 0)
    return color, attenuation


def tune(model, report, cameras, held, masks, size, degree, *, expected_base):
    import mlx.core as mx
    from refine_room import ScannerPointsSHModel, render
    from x4.train_x4 import image_rgb, read_mask

    patch = sum(
        report[k] for k in ("interpolatedFloor", "interpolatedSurfaces", "interpolatedBackground")
    )
    if expected_base < 1 or expected_base + patch != model.means.shape[1]:
        raise ValueError("Unexpected point order after estimated patch insertion")
    if not patch:
        return model
    positions = np.asarray(model.means[0, -patch:])
    views = patch_views(cameras, held, positions, size)
    if len(views) < 3:
        return model
    coeff = 0.2820947918
    base_dc = model.features_dc[:, :-patch]
    base_opacity = model.opacity_logits[:, :-patch]
    dc = model.features_dc[:, -patch:]
    logits = model.opacity_logits[:, -patch:]
    proxy = mx.zeros((1, 1, model.means.shape[1], 2))
    width, height = (max(1, round(d * 448 / max(size))) for d in size)

    def objective(colors, alpha, probe, view, k, target, mask):
        assembled = ScannerPointsSHModel.from_arrays(
            model.means,
            model.quats,
            model.log_scales,
            mx.concatenate([base_dc, colors], axis=1),
            model.features_rest,
            mx.concatenate([base_opacity, alpha], axis=1),
        )
        pred, coverage = render(
            assembled, view, k, width, height, proxy, False, degree, probe=probe
        )
        # The derivative of a zero-valued auxiliary colour channel equals
        # each splat's accumulated visible weight. It does not change RGB
        # or its opacity derivatives. Both measurements use one raster pass.
        return mx.sum(mask * (0.5 * mx.sum(mx.square(pred - target), axis=-1) + coverage))

    probe = mx.zeros((1, 1, model.means.shape[1]))
    gradients = mx.grad(objective, argnums=(0, 1, 2))
    weights, colors, opacity, directions = [], [], [], []
    for cam in views:
        usable = read_mask(masks / (cam.image_name + ".png"), width, height)
        valid = cv2.erode(usable.astype("u1"), np.ones((5, 5), np.uint8))
        if not valid.any():
            continue
        k = cam.K.copy()
        k[:2] *= np.array([[width / size[0]], [height / size[1]]])
        rgb, delta, mass = gradients(
            dc,
            logits,
            probe,
            mx.array(cam.viewmat[None, None], mx.float32),
            mx.array(k[None, None], mx.float32),
            mx.array(image_rgb(cam.image_path, width, height)[None]) / 255.0,
            mx.array(valid[None], mx.float32),
        )
        mx.eval(mass, rgb, delta)
        visible = np.array(mass[0, 0, -patch:])
        safe = np.maximum(visible, 0.035)
        weights.append(visible)
        colors.append(-np.asarray(rgb[0]) / (coeff * safe[:, None]))
        opacity.append(np.asarray(delta[0]).reshape(-1) / safe)
        center = -cam.viewmat[:3, :3].T @ cam.viewmat[:3, 3]
        rays = positions - center
        directions.append(rays / np.maximum(np.linalg.norm(rays, axis=1, keepdims=True), 1e-7))
    if len(weights) < 3:
        return model
    correction, attenuation = supported_updates(
        *map(np.stack, (weights, colors, opacity, directions))
    )
    report.update(
        patchViews=len(weights),
        patchColors=int(np.any(correction != 0, axis=1).sum()),
        patchAttenuated=int(np.sum(attenuation > 0)),
    )
    model.features_dc = mx.concatenate(
        [base_dc, dc + mx.array(correction[None] / coeff, mx.float32)], axis=1
    )
    model.opacity_logits = mx.concatenate(
        [base_opacity, logits - mx.array(attenuation, mx.float32).reshape(logits.shape)], axis=1
    )
    return model
