"""Supervise the entire distribution of visible splat depths on reliable stereo rays."""

import cv2
import numpy as np


def supported_ranges(depth, alpha, *, tolerance=0.055):
    """Only constrain smooth training surfaces clear of silhouettes and masks."""
    shape = depth.shape[::-1]
    usable = cv2.resize(alpha, shape, interpolation=cv2.INTER_AREA) == 255
    valid = np.isfinite(depth) & (depth > 0) & usable
    window = np.ones((3, 3), np.uint8)
    # A uint8 3x3 filter2D kernel can undercount even an all-ones patch
    # on OpenCV 5 with a constant border. Request an explicit integer sum.
    count = cv2.boxFilter(
        valid.astype("u1"), -1, (3, 3), normalize=False, borderType=cv2.BORDER_CONSTANT
    )
    near = cv2.erode(np.where(valid, depth, np.float32(1e20)), window)
    far = cv2.dilate(np.where(valid, depth, 0.0), window)
    accept = valid & (count >= 5) & (far < (1 + tolerance) * near)
    if accept.sum() < 16:
        return None
    pivot = float(np.median(depth[accept]))
    return np.where(accept, depth, 0.0).astype("f4"), pivot


def depth_code(distance, pivot):
    """Smooth bounded disparity in [0,4]. Unit log-depth derivative at the pivot."""
    return (4 * pivot) / (pivot + distance)


def thickness(moments, target, valid):
    """Average robust dispersion around a real surface including a coverage cost.

    Binary opacity is not required. The zeroth moment is accumulated opacity,
    the next two moments are premultiplied disparity and squared disparity.
    Their combination gives E[(d-target)^2] for the actual alpha weights even
    when the near and far layers cancel in the ordinary mean depth loss.
    """
    import mlx.core as mx

    alpha, first, second = (moments[..., i] for i in range(3))
    squared = mx.maximum(0.0, second - 2 * target * first + target * target * alpha)
    missing = mx.maximum(0.0, 1 - alpha)
    residual = squared + 0.36 * missing
    robust = 0.24 * mx.log1p(residual / (0.24**2))
    return mx.sum(robust * valid) / mx.maximum(mx.sum(valid), 0.025 * valid.size)


def distribution_loss(model, view, k, render_size, proxy, reference):
    import mlx.core as mx
    from refine_room import render

    measured, pivot = reference
    h, w = measured.shape
    scale = mx.array([w / render_size[0], h / render_size[1], 1.0], mx.float32)
    small = k * scale.reshape(1, 1, 3, 1)
    pose = view[0, 0, 2]
    z = mx.maximum(mx.sum(model.means * pose[:3], axis=-1) + pose[3], 0.0)
    code = depth_code(z, pivot)
    attributes = mx.stack([mx.ones_like(code), code, code * code], axis=-1)
    moments, _ = render(model, view, small, w, h, proxy, attributes=attributes[:, None])
    target = mx.array(measured)
    return thickness(moments, depth_code(target, pivot), target > 0)
