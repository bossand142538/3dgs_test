"""Propagate one observation only when local motion agrees in both directions."""

import cv2
import numpy as np


def tracked_regions(before, after, mask):
    """Return single-hop coverage. Never re-use an inferred mask as evidence."""
    result = np.zeros_like(mask)
    if before.shape != after.shape or before.shape != mask.shape:
        raise ValueError("Frame and mask dimensions must agree")
    h, w = mask.shape
    count, labels, stats, _ = cv2.connectedComponentsWithStats(mask)
    windows = {}
    samples = []
    for label in range(1, count):
        x, y, width, height, area = stats[label]
        if area < 50 or area > 0.18 * w * h or min(width, height) < 5:
            continue
        # A regular grid also samples clothing with few isolated corners.
        ys, xs = np.mgrid[y : y + height : max(2, height // 11), x : x + width : max(2, width // 9)]
        keep = labels[ys, xs] == label
        points = np.column_stack((xs[keep], ys[keep])).astype(np.float32)
        if len(points) < 8:
            continue
        windows[label] = (x, y, width, height, len(points))
        samples.append(points)
    if not samples:
        return result
    src = np.concatenate(samples)
    opts = dict(winSize=(17, 17), maxLevel=3)
    dst, ok, err = cv2.calcOpticalFlowPyrLK(before, after, src, None, **opts)
    back, valid, _ = cv2.calcOpticalFlowPyrLK(after, before, dst, None, **opts)
    matched = (
        (ok[:, 0] != 0)
        & (valid[:, 0] != 0)
        & (err[:, 0] < 18)
        & (np.linalg.norm(back - src, axis=1) < 1.6)
        & (np.min(dst, axis=1) >= 0)
        & (dst[:, 0] < w)
        & (dst[:, 1] < h)
    )
    first = 0
    for label, (x, y, width, height, n) in windows.items():
        section = slice(first, first + n)
        first += n
        motion = (dst[section] - src[section])[matched[section]]
        if len(motion) < max(5, 0.20 * n):
            continue
        delta = np.median(motion, axis=0)
        consistent = np.linalg.norm(motion - delta, axis=1) < max(2, 0.12 * min(width, height))
        if np.mean(consistent) < 0.58 or np.linalg.norm(delta) > 0.18 * max(h, w):
            continue
        dx, dy = np.rint(delta).astype(int)
        left, right = max(0, x + dx), min(w, x + dx + width)
        top, bottom = max(0, y + dy), min(h, y + dy + height)
        if left >= right or top >= bottom:
            continue
        active = labels[top - dy : bottom - dy, left - dx : right - dx] == label
        result[top:bottom, left:right][active] = 255
    return result


def with_neighbors(photos, masks, i, times=None, max_gap=None):
    current = masks[i].copy()
    for peer in (i - 1, i + 1):
        if 0 <= peer < len(photos):
            if times is not None and abs(times[peer] - times[i]) > max_gap:
                continue
            extra = tracked_regions(photos[peer], photos[i], masks[peer])
            current |= extra
    if times is None or (
        i > 0 and i + 1 < len(times) and max(times[i] - times[i - 1], times[i + 1] - times[i]) <= max_gap
    ):
        current |= transient_edges(photos, masks, i)
    return current


def inconsistent_pixels(current, peer):
    """Large photometric disagreements after compensating the dominant image motion."""
    points = cv2.goodFeaturesToTrack(current, 240, 0.012, 8)
    if points is None or len(points) < 24:
        return None
    tracked, status, error = cv2.calcOpticalFlowPyrLK(
        current, peer, points, None, winSize=(19, 19), maxLevel=3
    )
    keep = (status[:, 0] != 0) & (error[:, 0] < 24)
    if keep.sum() < 20:
        return None
    transform, inliers = cv2.findHomography(tracked[keep], points[keep], cv2.RANSAC, 4.0)
    if transform is None or not np.isfinite(transform).all() or inliers.mean() < 0.46:
        return None
    projected = cv2.warpPerspective(
        peer, transform, current.shape[::-1], borderMode=cv2.BORDER_REPLICATE
    )
    return cv2.absdiff(cv2.GaussianBlur(current, (13, 13), 3), cv2.GaussianBlur(projected, (13, 13), 3))


def transient_edges(images, masks, i):
    """Recover fast, partially visible foreground clipped at the picture boundary.

    Require semantic evidence nearby, strong residuals on both sides, and a
    coherent region attached to the border. Never infer across long gaps.
    """
    result = np.zeros_like(masks[i])
    if i == 0 or i + 1 == len(images):
        return result
    if max(cv2.countNonZero(m) for m in masks[i - 1 : i + 2]) < 0.025 * result.size:
        return result
    a = inconsistent_pixels(images[i], images[i - 1])
    b = inconsistent_pixels(images[i], images[i + 1])
    if a is None or b is None:
        return result
    residual = cv2.min(a, b)
    near = np.uint8(residual > 32)
    blobs = cv2.morphologyEx(near, cv2.MORPH_CLOSE, np.ones((13, 13), "uint8"))
    count, labels, stats, _ = cv2.connectedComponentsWithStats(blobs)
    h, w = result.shape
    for j in range(1, count):
        x, y, width, height, area = stats[j]
        border = min(x, y, w - x - width, h - y - height)
        if border > 0.018 * min(w, h) or not 0.003 < area / (w * h) < 0.14:
            continue
        if min(width, height) < 0.04 * min(w, h) or area < 0.30 * width * height:
            continue
        region = labels == j
        if near[region].mean() >= 0.45:
            result[region] = 255
    return cv2.dilate(result, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (19, 19)))
