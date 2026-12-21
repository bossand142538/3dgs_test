"""Attach a disconnected component by changing its world coordinate frame once."""

from collections import defaultdict
from itertools import combinations

import numpy as np
from large_prepare_align import compose, inverse
from scipy.spatial.transform import Rotation


def valid_transform(transform):
    s = transform["scale"]
    r = np.asarray(transform["rotation"], dtype=float)
    t = np.asarray(transform["translation"], dtype=float)
    return (
        np.isscalar(s)
        and np.isfinite(s)
        and s > 0
        and r.shape == (3, 3)
        and t.shape == (3,)
        and np.isfinite(r).all()
        and np.isfinite(t).all()
        and np.allclose(r.T @ r, np.eye(3), rtol=0, atol=1e-8)
        and abs(np.linalg.det(r) - 1) <= 1e-8
    )


def difference(before, after):
    r = np.asarray(after["rotation"]) @ np.asarray(before["rotation"]).T
    scale = after["scale"] / before["scale"]
    t = np.asarray(before["translation"])
    return {
        "angle_deg": float(np.rad2deg(Rotation.from_matrix(r).magnitude())),
        "relative_scale": float(abs(scale - 1)),
        "normalized_translation": float(
            np.linalg.norm(np.asarray(after["translation"]) - t)
            / max(1.0, np.linalg.norm(t))
        ),
    }


def attach_transforms(blocks, early, late, direct, links):
    """Return candidate world_from_block transforms and a pure gauge-invariance check.

    direct maps late-block-local points to early-block-local coordinates. Endpoints
    may be block records or IDs. The caller controls fit/holdout validation and any
    relabeling of components or publication of the candidate.
    """
    old = {b["id"]: b["world_from_block"] for b in blocks}
    component = {b["id"]: b["component"] for b in blocks}
    a = early["id"] if isinstance(early, dict) else early
    b = late["id"] if isinstance(late, dict) else late
    tolerances = {
        "angle_deg": 1e-7,
        "relative_scale": 1e-9,
        "normalized_translation": 1e-8,
    }
    result = {
        "safe": False,
        "reasons": [],
        "early_id": a,
        "late_id": b,
        "original_temporal_links": len(links),
        "verified_temporal_links": 0,
        "checked_intra_component_pairs": 0,
        "tolerances": tolerances,
        "max_intra_component_error": dict.fromkeys(tolerances, 0.0),
        "translation_normalization": "max(1, norm(original relative translation in source-block coordinates))",
    }
    if (
        len(old) != len(blocks)
        or a not in old
        or b not in old
        or component[a] == component[b]
    ):
        result["reasons"].append(
            "Expected distinct components and unique block IDs containing both endpoints."
        )
        return old, result
    if not valid_transform(direct) or not all(valid_transform(t) for t in old.values()):
        result["reasons"].append(
            "The endpoint or block transform is not a finite proper similarity."
        )
        return old, result

    # A_world <- A_local <- B_local <- B_world. Apply that same gauge on the left
    # to every member of B's component, including branches and remote descendants.
    gauge = compose(compose(old[a], direct), inverse(old[b]))
    moved = [k for k in old if component[k] == component[b]]
    candidate = {**old, **{k: compose(gauge, old[k]) for k in moved}}
    result.update(
        anchor_component=component[a],
        attached_component=component[b],
        moved_blocks=moved,
        world_early_from_world_late=gauge,
    )
    if not all(valid_transform(t) for t in candidate.values()):
        result["reasons"].append(
            "The component change of frame produced an invalid transform."
        )
        return old, result

    def relative(transforms, source, target):
        return compose(inverse(transforms[source]), transforms[target])

    groups = defaultdict(list)
    for k, c in component.items():
        groups[c].append(k)
    checked = set()
    for members in groups.values():
        for left, right in combinations(members, 2):
            delta = difference(
                relative(old, left, right), relative(candidate, left, right)
            )
            for metric, value in delta.items():
                result["max_intra_component_error"][metric] = max(
                    result["max_intra_component_error"][metric], value
                )
            checked.add(frozenset((left, right)))
    result["checked_intra_component_pairs"] = len(checked)
    result["verified_temporal_links"] = sum(
        frozenset((link["from"], link["to"])) in checked for link in links
    )
    if result["verified_temporal_links"] != result["original_temporal_links"]:
        result["reasons"].append(
            "The original temporal edge list contains an unverified block pair."
        )

    endpoint = difference(direct, relative(candidate, a, b))
    result["endpoint_error"] = endpoint
    for metric, tolerance in tolerances.items():
        if (
            max(endpoint[metric], result["max_intra_component_error"][metric])
            > tolerance
        ):
            result["reasons"].append(
                f"The endpoint or within-component change exceeds the {metric} tolerance."
            )
    result["safe"] = not result["reasons"]
    return (candidate if result["safe"] else old), result
