"""Cross-check broad Vision exclusions before propagating them to adjacent views.

Only release pixels with evidence of a false positive. Additional edge masks
are collected separately for stereo and training after the pose solve.
"""

import json
import subprocess

import cv2
import numpy as np

MIN_AREA = 0.022


def review_components(mask, person, other):
    if person.shape != mask.shape or other.shape != mask.shape:
        raise ValueError("Misaligned semantic evidence")
    if any(not np.isfinite(p).all() or p.min() < 0 or p.max() > 1 for p in (person, other)):
        raise ValueError("Invalid semantic evidence")
    count, labels, stats, _ = cv2.connectedComponentsWithStats(mask)
    output = mask.copy()
    evidence = []
    for i in range(1, count):
        x, y, w, h, area = map(int, stats[i])
        if area < MIN_AREA * mask.size:
            continue
        region = labels == i
        near = cv2.dilate(region.astype("u1"), np.ones((13, 13), "u1")) != 0
        peak = float(person[near].max())
        support = float((other[region] > 0.42).mean())
        border = x == 0 or y == 0 or x + w == mask.shape[1] or y + h == mask.shape[0]
        # A truncated person can be missed by a full-frame model. Require
        # stronger positive evidence for another category near the boundary.
        released = peak < (0.035 if border else 0.09) and support >= (0.83 if border else 0.65)
        if released:
            output[region] = 0
        evidence.append(
            dict(area=area, personPeak=peak, otherSupport=support, border=border, released=released)
        )
    return output, evidence


def _predictions(queries, edge_queries, summary):
    from person_edges import semantic_masks, training_edge_masks

    if queries:
        yield from semantic_masks(queries)
    if edge_queries:
        yield from training_edge_masks(edge_queries, summary)


def review_masks(work, photos, masks, times=None, training_only=None):
    from partial_people import additions, broad_boxes, review_plan, silhouettes
    from person_detector import detector, detections, SHA256
    from person_edges import REVISION
    from preview_audit import samples

    if len(photos) != len(masks) or len({photo.name for photo in photos}) != len(photos):
        raise ValueError("Missing or duplicated mask inputs")
    indices = [i for i, m in enumerate(masks) if cv2.countNonZero(m) >= MIN_AREA * m.size]
    summary = dict(candidates=len(indices), checked=0, protected=0, releasedViews=0, regions={})
    if indices:
        try:
            run, engine = detector()
        except OSError:
            summary["skipped"] = "secondary detector unavailable"
        else:
            summary.update(engine=engine, detectorSHA256=SHA256, modelRevision=REVISION)
            queries = []
            boxes = {}
            for i in indices:
                image = cv2.imread(str(photos[i]))
                if image is None:
                    raise FileNotFoundError(photos[i])
                batch, layout = samples(image, True)
                hits = detections(run(batch), layout, threshold=0.14)
                if hits:
                    if times is not None:
                        boxes[i] = broad_boxes(hits, image.shape[1], image.shape[0])
                    summary["protected"] += 1
                else:
                    queries.append((i, photos[i]))
            release = {i for i, _ in queries}
            plan = review_plan(times, boxes, masks)
            # The GPU may only add training exclusions. Any inference that
            # can release pixels or affect the camera solve stays on CPU.
            extra = sorted(set(plan) - release)
            if training_only is not None and len(extra) >= 32:
                edge_queries = [(i, photos[i]) for i in extra]
            else:
                edge_queries = []
                queries = [(i, photos[i]) for i in sorted(release.union(plan))]
            candidates = {}
            pending = {}
            try:
                predictions = _predictions(queries, edge_queries, summary)
                for (i, _, person, other), (expected, _) in zip(
                    predictions, queries + edge_queries, strict=True
                ):
                    if i != expected:
                        raise ValueError("Out-of-order semantic mask")
                    if i in plan:
                        candidates[i] = silhouettes(person, other, plan[i])
                    if i not in release:
                        continue
                    mask = masks[i]
                    size = mask.shape[::-1]
                    result, evidence = review_components(
                        mask, cv2.resize(person, size), cv2.resize(other, size)
                    )
                    summary["checked"] += 1
                    summary["regions"][photos[i].name] = evidence
                    if any(row["released"] for row in evidence):
                        pending[i] = result
            except (ImportError, OSError, subprocess.CalledProcessError) as exc:
                # Without both independent checks the original exclusions win.
                summary.update(skipped=type(exc).__name__, checked=0, regions={})
            else:
                for i, result in pending.items():
                    masks[i] = result
                summary["releasedViews"] = len(pending)
                updates = additions(times, masks, boxes, candidates)
                summary["edgeReview"] = {
                    "checked": len(plan),
                    "extended": len(updates),
                    "newPixels": {
                        photos[i].name: cv2.countNonZero(mask ^ masks[i])
                        for i, mask in updates.items()
                    },
                }
                for i, mask in updates.items():
                    if training_only is None:
                        masks[i] = mask
                    else:
                        training_only[i] = mask
    (work / "silhouette-review.json").write_text(
        json.dumps(summary, indent=2, allow_nan=False) + "\n"
    )
    return summary
