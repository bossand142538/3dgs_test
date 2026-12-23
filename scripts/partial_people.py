"""Recover clipped people that a full-body pass misses in perspective video.

A repeat box near an edge requests a second opinion. The boxes themselves never
hide pixels. Require a current-frame semantic silhouette and corroboration.
"""

from collections import defaultdict

import cv2
import numpy as np


def sides(x, y, w, h):
    return {i for i, gap in enumerate((x, y, 1 - x - w, 1 - y - h)) if gap <= 0.035}


def broad_boxes(boxes, width, height):
    """Normalize to the sensor bounds. Ignore tiny or off-frame detections."""
    found = []
    for x, y, w, h, score in boxes:
        left, top = max(0, x / width), max(0, y / height)
        w = min(1, (x + w) / width) - left
        h = min(1, (y + h) / height) - top
        if min(w, h) < 0.065 or w * h < 0.018 or score < 0.50:
            continue
        if sides(left, top, w, h):
            found.append((left, top, w, h))
    return found


def overlaps(a, b):
    x, y, w, h = a
    i, j, u, v = b
    width = max(0, min(x + w, i + u) - max(x, i))
    height = max(0, min(y + h, j + v) - max(y, j))
    return width * height >= 0.16 * min(w * h, u * v)


def review_plan(times, boxes, masks):
    """Use actual seconds. A remote detection can never supply a mask."""
    if times is None or not boxes:
        return {}
    if (
        len(times) != len(masks)
        or not np.all(np.isfinite(times))
        or not np.all(np.diff(times) > 0)
    ):
        return {}
    repeated = set()
    for i, observations in boxes.items():
        for j in range(max(0, i - 3), i):
            if times[i] - times[j] <= 0.7:
                for a in observations:
                    for b in boxes.get(j, ()):
                        if overlaps(a, b):
                            repeated |= sides(*a) & sides(*b)
    if not repeated:
        return {}
    # Consider nearby samples even where Vision missed the person entirely.
    # A weak edge detection can start a new search on an already confirmed side.
    plan = defaultdict(set)
    for i, mask in enumerate(masks):
        if cv2.countNonZero(mask) < mask.size * 0.022:
            continue
        h, w = mask.shape
        _, _, stats, _ = cv2.connectedComponentsWithStats(mask)
        edge = set()
        for x, y, a, b, count in stats[1:]:
            if count >= 0.012 * mask.size:
                edge |= sides(x / w, y / h, a / w, b / h)
        for rect in boxes.get(i, ()):
            edge |= sides(*rect)
        if edge & repeated:
            for j in range(max(0, i - 20), min(len(times), i + 21)):
                if abs(times[j] - times[i]) <= 2.2:
                    plan[j].update(edge & repeated)
    return dict(plan)


def silhouettes(person, other, edges):
    """Return supported edge components, at the semantic network resolution."""
    if (
        person.ndim != 2
        or person.shape != other.shape
        or any(not np.isfinite(x).all() or x.min() < 0 or x.max() > 1 for x in (person, other))
    ):
        raise ValueError("Invalid clipped-person evidence")
    seed = (person >= 0.50) & (person > other)
    grown = np.uint8((person >= 0.27) & (person > other))
    h, w = person.shape
    _, labels, stats, _ = cv2.connectedComponentsWithStats(grown)
    candidates = []
    for k, (x, y, a, b, count) in enumerate(stats[1:], 1):
        rect = (x / w, y / h, a / w, b / h)
        if not sides(*rect) & edges or count < 0.002 * person.size:
            continue
        region = labels == k
        if np.count_nonzero(seed & region) < 0.32 * count or person[region].max() < 0.63:
            continue
        candidates.append((rect, region))
    return candidates


def additions(times, masks, boxes, candidates):
    """Independent evidence or a nearby second semantic detection is required."""
    result = {}
    for i, entries in candidates.items():
        if not entries:
            continue
        before = masks[i]
        shape = entries[0][1].shape
        support = cv2.resize(before, shape[::-1], interpolation=cv2.INTER_AREA) > 127
        union = np.zeros(shape, "u1")
        for rect, region in entries:
            if (
                support[region].mean() >= 0.15
                or any(overlaps(rect, b) for b in boxes.get(i, ()))
                or any(
                    overlaps(rect, other)
                    for j in (i - 2, i - 1, i + 1, i + 2)
                    if j in candidates and abs(times[j] - times[i]) <= 0.5
                    for other, _ in candidates[j]
                )
            ):
                union[region] = 255
        if union.any():
            # One low-resolution pixel of margin near the silhouette.
            large = cv2.dilate(union, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)))
            extra = cv2.resize(large, before.shape[::-1], interpolation=cv2.INTER_LINEAR)
            combined = before | (np.uint8(extra > 65) * 255)
            if cv2.countNonZero(combined) > cv2.countNonZero(before):
                result[i] = combined
    return result
