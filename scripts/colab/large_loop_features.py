"""Build independent masked landmark tracks and find the measured plaza revisit."""

from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
import pycolmap as pc
from scipy.spatial import cKDTree

SIDE = 800
HEADINGS = ("a_left", "a_mid", "a_right")
CROSS_HEADINGS = (
    ("a_right", "a_mid"),
    ("a_mid", "a_left"),
    ("a_mid", "a_mid"),
    ("a_right", "a_right"),
    ("a_right", "a_left"),
    ("a_left", "a_left"),
)


@dataclass
class View:
    capture: int
    heading: str
    name: str
    proj: np.ndarray
    pose: np.ndarray
    center: np.ndarray
    xy: np.ndarray
    descriptors: np.ndarray
    index: object
    xyz: np.ndarray
    quality: np.ndarray
    sparse_id: np.ndarray
    offset: int = 0
    colmap_centers: dict | None = None


def extract_views(work, block, center, radius, with_parallax=False):
    root = work / block["path"]
    model = pc.Reconstruction(root / "sparse")
    times = {
        int(k): float(v)
        for k, v in block["timestamps"].items()
        if abs(v - center) <= radius
    }
    cams = {im.name: im for im in model.images.values() if im.has_pose}
    records = [
        (n, h, f"{h}/frame_{n:05d}.jpg")
        for n in sorted(times)
        for h in HEADINGS
        if f"{h}/frame_{n:05d}.jpg" in cams
    ]
    cv2.setNumThreads(1)

    def one(record):
        n, h, name = record
        image = cams[name]
        cam = model.cameras[image.camera_id]
        pose = image.cam_from_world().matrix()
        k = cam.calibration_matrix()
        factor = SIDE / cam.width
        k[:2] *= factor
        proj = k @ pose
        rgb = cv2.imread(str(root / "images" / name), cv2.IMREAD_GRAYSCALE)
        mask = cv2.imread(str(root / "masks" / (name + ".png")), cv2.IMREAD_GRAYSCALE)
        if rgb is None or mask is None:
            raise FileNotFoundError(name)
        rgb = cv2.resize(rgb, (SIDE, SIDE), interpolation=cv2.INTER_AREA)
        mask = cv2.resize(mask, (SIDE, SIDE), interpolation=cv2.INTER_NEAREST)
        mask = cv2.erode(mask, np.ones((5, 5), "uint8"))
        mask[: SIDE // 10] = 0
        mask[9 * SIDE // 10 :] = 0
        kp, desc = cv2.SIFT_create(
            nfeatures=2000, contrastThreshold=0.017
        ).detectAndCompute(rgb, mask)
        xy = np.array([point.pt for point in kp], np.float64).reshape(-1, 2)
        if desc is None:
            desc = np.empty((0, 128), "f4")
        desc = np.sqrt(desc / np.maximum(desc.sum(axis=1, keepdims=True), 1e-8))
        flann = None
        if len(desc) >= 2:
            flann = cv2.FlannBasedMatcher({"algorithm": 1, "trees": 4}, {"checks": 64})
            flann.add([desc])
            flann.train()
        xyz = np.full((len(xy), 3), np.nan)
        quality = np.zeros(len(xy))
        sparse_id = np.full(len(xy), -1, np.int64)
        obs = image.get_observation_points2D()
        if len(xy) and len(obs) > 1:
            pids = np.array([p.point3D_id for p in obs])
            pts = np.array([model.points3D[int(pid)].xyz for pid in pids])
            measured = np.array([p.xy for p in obs]) * factor
            projected = pts @ proj[:, :3].T + proj[:, 3]
            ok = (projected[:, 2] > 0) & (
                np.linalg.norm(
                    projected[:, :2] / np.maximum(projected[:, 2:], 1e-9) - measured,
                    axis=1,
                )
                < 2.0
            )
            pids, pts, measured = pids[ok], pts[ok], measured[ok]
            if len(pts) >= 2:
                dist, idx = cKDTree(measured).query(xy, k=2)
                keep = (dist[:, 0] < 2.4) & (dist[:, 0] + 0.4 < dist[:, 1])
                xyz[keep] = pts[idx[keep, 0]]
                sparse_id[keep] = pids[idx[keep, 0]]
                # Prefer a directly observed COLMAP point over two-view interpolation.
                quality[keep] = 100.0
        return View(
            n,
            h,
            name,
            proj,
            pose,
            image.projection_center(),
            xy,
            desc,
            flann,
            xyz,
            quality,
            sparse_id,
        )

    with ThreadPoolExecutor(3) as pool:
        views = list(pool.map(one, records))
    if with_parallax:
        # Ten virtual camera directions from a single capture do not supply ten baselines.
        by_image = {
            im.image_id: (
                int(Path(im.name).stem.split("_")[-1]),
                im.projection_center(),
            )
            for im in cams.values()
        }
        sparse_centers = {}
        for pid in {
            int(pid) for v in views for pid in np.unique(v.sparse_id) if pid >= 0
        }:
            pt = model.points3D[pid]
            if not 0 <= pt.error <= 2.5:
                continue
            centers_by_time = {}
            for el in pt.track.elements:
                time_id, camera_center = by_image[el.image_id]
                centers_by_time.setdefault(time_id, camera_center)
            sparse_centers[pid] = centers_by_time
        for v in views:
            v.colmap_centers = sparse_centers
    trajectory = {v.capture: v.center for v in views if v.heading == "a_mid"}
    if len(trajectory) < 4:
        return views, 0.0
    centers = np.stack(list(trajectory.values()))
    return views, float(np.linalg.norm(np.ptp(centers, axis=0)))


def matches(a, b, ratio):
    if a.index is None or b.index is None:
        return np.empty((0, 2), dtype=int)

    def accepted(src, dst):
        return {
            (u.queryIdx, u.trainIdx)
            for u, v in dst.index.knnMatch(src.descriptors, k=2)
            if u.distance < v.distance * ratio
        }

    links = accepted(a, b) & {(j, i) for i, j in accepted(b, a)}
    return np.asarray(sorted(links), dtype=int).reshape(-1, 2)


def pixels(p, xyz):
    ray = xyz @ p[:, :3].T + p[:, 3]
    return ray[:, :2] / np.maximum(ray[:, 2:], 1e-8), ray[:, 2]


class Identities:
    def __init__(self, n):
        self.parents = np.arange(n)

    def root(self, i):
        while self.parents[i] != i:
            self.parents[i] = self.parents[self.parents[i]]
            i = self.parents[i]
        return int(i)

    def join(self, i, j):
        a, b = self.root(i), self.root(j)
        if a != b:
            self.parents[max(a, b)] = min(a, b)


def local_tracks(views, span):
    total = 0
    for v in views:
        v.offset = total
        total += len(v.xy)
    groups = Identities(total)
    known = {}
    for v in views:
        for i in np.flatnonzero(v.sparse_id >= 0):
            pid = v.sparse_id[i]
            old = known.setdefault(pid, v.offset + i)
            groups.join(v.offset + i, old)
    by_heading = defaultdict(list)
    for v in views:
        by_heading[v.heading].append(v)
    accepted = 0
    for sequence in by_heading.values():
        for i, a in enumerate(sequence):
            for delta in (1, 3, 5):
                if i + delta >= len(sequence):
                    continue
                b = sequence[i + delta]
                if abs(b.capture - a.capture) > 9:
                    continue
                pair = matches(a, b, 0.76)
                if not len(pair):
                    continue
                ia, ib = pair.T
                h = cv2.triangulatePoints(a.proj, b.proj, a.xy[ia].T, b.xy[ib].T).T
                good = np.abs(h[:, 3]) > 1e-9
                x = np.divide(
                    h[:, :3], h[:, 3:], out=np.zeros_like(h[:, :3]), where=good[:, None]
                )
                pa, za = pixels(a.proj, x)
                pb, zb = pixels(b.proj, x)
                ra = x - a.center
                rb = x - b.center
                da = np.linalg.norm(ra, axis=1)
                db = np.linalg.norm(rb, axis=1)
                cos = np.einsum("ij,ij->i", ra, rb) / np.maximum(da * db, 1e-12)
                angle = np.rad2deg(np.arccos(np.clip(cos, -1, 1)))
                good &= (
                    (za > 0)
                    & (zb > 0)
                    & (np.maximum(da, db) < 8 * span)
                    & (angle > 1.1)
                )
                good &= (np.linalg.norm(pa - a.xy[ia], axis=1) < 1.35) & (
                    np.linalg.norm(pb - b.xy[ib], axis=1) < 1.35
                )
                # Two known observations may have picked adjacent structures; reject contradictory geometry.
                for view, index in ((a, ia), (b, ib)):
                    known_mask = view.quality[index] >= 100
                    dist = np.linalg.norm(view.xyz[index] - x, axis=1)
                    good &= ~known_mask | (
                        dist < np.maximum(0.008 * span, 0.05 * np.minimum(da, db))
                    )
                for j in np.flatnonzero(good):
                    groups.join(a.offset + ia[j], b.offset + ib[j])
                for view, index in ((a, ia), (b, ib)):
                    upd = good & (view.quality[index] < angle)
                    view.quality[index[upd]] = angle[upd]
                    view.xyz[index[upd]] = x[upd]
                accepted += int(good.sum())
    return groups, accepted


def parallax_evaluator(views, groups, span):
    """Measure supporting 3D baselines before looking at the proposed world transform."""
    observed = defaultdict(list)
    for v in views:
        for j in np.flatnonzero(v.quality > 0):
            observed[groups.root(v.offset + j)].append((v, j))
    cache = {}

    def evidence(identity):
        if identity in cache:
            return cache[identity]
        measurements = observed[identity]
        xyz = np.median([v.xyz[j] for v, j in measurements], axis=0)
        centers = {}
        for v, j in measurements:
            uv, z = pixels(v.proj, xyz[None])
            near = max(0.01 * span, 0.025 * np.linalg.norm(xyz - v.center))
            if (
                z[0] <= 0
                or np.linalg.norm(uv[0] - v.xy[j]) > 3.5
                or np.linalg.norm(xyz - v.xyz[j]) > near
            ):
                continue
            centers.setdefault(v.capture, v.center)
            if v.colmap_centers and v.sparse_id[j] >= 0:
                centers.update(v.colmap_centers.get(int(v.sparse_id[j]), {}))
        count = len(centers)
        angle = 0.0
        if count >= 2:
            ordered = sorted(centers)
            select = np.linspace(0, count - 1, min(32, count)).round().astype(int)
            rays = xyz - np.stack([centers[ordered[i]] for i in select])
            rays /= np.maximum(np.linalg.norm(rays, axis=1, keepdims=True), 1e-12)
            chord = (rays @ rays.T)[np.triu_indices(len(rays), 1)]
            angle = float(
                np.rad2deg(np.arccos(np.clip(np.percentile(chord, 25), -1, 1)))
            )
        cache[identity] = (angle, count)
        return cache[identity]

    return evidence


def collect(work, early, late, with_parallax=False):
    va, sa = extract_views(work, early, 10.01, 7.5, with_parallax)
    vb, sb = extract_views(work, late, 1135.134, 8.5, with_parallax)
    stats = {
        "early_images": len(va),
        "late_images": len(vb),
        "early_window_span": sa,
        "late_window_span": sb,
    }
    if min(sa, sb) <= 1e-7:
        return (
            [],
            sa,
            sb,
            {
                **stats,
                "reason": "Incomplete registered plaza views or insufficient camera motion",
            },
        )
    ga, na = local_tracks(va, sa)
    gb, nb = local_tracks(vb, sb)
    stats.update(early_local_match_count=na, late_local_match_count=nb)
    if with_parallax:
        early_support = parallax_evaluator(va, ga, sa)
        late_support = parallax_evaluator(vb, gb, sb)
    by_a = {(v.capture, v.heading): v for v in va}
    by_b = {(v.capture, v.heading): v for v in vb}
    # Alternate physical camera times on both sides independently before inspecting cross-block errors.
    # Retain one exposure per ~0.5s for cross matching; triangulation uses all registered support images.
    at = sorted(
        {v.capture for v in va if 6 <= early["timestamps"][str(v.capture)] <= 14.1}
    )
    bt = sorted(
        {v.capture for v in vb if 1129 <= late["timestamps"][str(v.capture)] <= 1140.1}
    )
    modes_a = {n: (i % 2 == 0) for i, n in enumerate(at)}
    modes_b = {n: (i % 2 == 0) for i, n in enumerate(bt)}
    counters = Counter()
    records = []
    examples = []
    for n in at:
        for m in bt:
            if modes_a[n] != modes_b[m]:
                continue
            fit = modes_a[n]
            for ah, bh in CROSS_HEADINGS:
                a, b = by_a.get((n, ah)), by_b.get((m, bh))
                if a is None or b is None:
                    continue
                counters["view_pairs"] += 1
                pair = matches(a, b, 0.76)
                if len(pair) < 15:
                    continue
                ia, ib = pair.T
                p, q = a.xy[ia], b.xy[ib]
                _, mask = cv2.findFundamentalMat(p, q, cv2.FM_RANSAC, 1.6, 0.999)
                if mask is None:
                    continue
                keep = mask.ravel() > 0
                if keep.sum() < 14 or keep.sum() < 0.43 * len(pair):
                    continue
                if (
                    min(
                        cv2.contourArea(cv2.convexHull(x[keep].astype("f4")))
                        for x in (p, q)
                    )
                    < 0.035 * SIDE**2
                ):
                    continue
                counters["geometric_view_pairs"] += 1
                before = len(records)
                ok = keep & (a.quality[ia] > 0) & (b.quality[ib] > 0)
                ok &= np.linalg.norm(a.xyz[ia] - a.center, axis=1) < 6 * sa
                ok &= np.linalg.norm(b.xyz[ib] - b.center, axis=1) < 6 * sb
                for j in np.flatnonzero(ok):
                    ida = ga.root(a.offset + ia[j])
                    idb = gb.root(b.offset + ib[j])
                    support = {}
                    if with_parallax:
                        para_a, obs_a = early_support(ida)
                        para_b, obs_b = late_support(idb)
                        support = {
                            "para_a": para_a,
                            "para_b": para_b,
                            "obs_a": obs_a,
                            "obs_b": obs_b,
                            "heading_a": ah,
                            "heading_b": bh,
                        }
                    records.append(
                        {
                            **support,
                            "a": a.xyz[ia[j]],
                            "b": b.xyz[ib[j]],
                            "uv_a": p[j],
                            "uv_b": q[j],
                            "pa": a.proj,
                            "pb": b.proj,
                            "ta": int(n),
                            "tb": int(m),
                            "ida": ida,
                            "idb": idb,
                            "train": fit,
                        }
                    )
                if len(records) > before:
                    examples.append(
                        {
                            "early": a.name,
                            "late": b.name,
                            "epipolar_inliers": int(keep.sum()),
                            "paired_landmarks": len(records) - before,
                            "fit": fit,
                        }
                    )
        print(f"Loop matching capture {n}, {len(records)} 3D pairs", flush=True)
    stats.update(counters)
    stats["correspondences"] = len(records)
    stats["examples"] = sorted(examples, key=lambda r: -r["paired_landmarks"])[:15]
    return records, sa, sb, stats
