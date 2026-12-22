"""Locate stationary occluders by intersecting training silhouettes in 3D."""

from dataclasses import dataclass
from pathlib import Path

import cv2
import mlx.core as mx
import numpy as np
import pycolmap
from x4.person_evidence import accumulate, project, training_pairs
from x4.stereo_seeds import capture


@dataclass
class FloorFrame:
    origin: np.ndarray
    axes: np.ndarray
    height: float

    @classmethod
    def create(cls, plane):
        origin, normal, height, _ = plane
        up = -normal
        axis = np.cross(np.eye(3)[np.argmin(abs(up))], up)
        axis /= np.linalg.norm(axis)
        return cls(origin, np.stack([axis, np.cross(up, axis), up]), height)

    def local(self, xyz):
        return ((xyz - self.origin) @ self.axes.T) / self.height

    def world(self, local):
        return self.origin + (local * self.height) @ self.axes


@dataclass
class Lens:
    pose: mx.array
    calib: mx.array
    mask: mx.array
    photo: Path


def load_lenses(work, times):
    """Suppress persistent operator pixels. A rig time only contributes one vote."""
    paths = [p for p in (work / "sfm/sparse").glob("*") if (p / "images.bin").is_file()]
    if not paths:
        return []
    raw = max([pycolmap.Reconstruction(p) for p in paths], key=lambda m: m.num_reg_frames())
    pairs = training_pairs(raw, times)
    if len(pairs) < 16:
        return []
    masks = {}
    for lens in "ab":
        counts = None
        for pair in pairs:
            t = capture(pair[lens].name)
            path = work / "moving" / lens / f"{t:04}.png"
            pixels = cv2.imread(str(path), 0)
            if pixels is None:
                raise FileNotFoundError(path)
            mask = np.uint8(pixels > 128)
            counts = mask.copy() if counts is None else counts + mask
            masks[lens, t] = mask
        fixed = cv2.dilate(np.uint8(counts > len(pairs) * 0.55), np.ones((25, 25), "uint8"))
        for pair in pairs:
            t = capture(pair[lens].name)
            mask = masks[lens, t]
            # 0 clear, 1 silhouette edge, 2 interior, 3 the camera operator.
            interior = cv2.erode(mask, np.ones((7, 7), "uint8"))
            label = mask + interior
            label[fixed != 0] = 3
            masks[lens, t] = label
    observations = []
    for pair in pairs:
        lenses = []
        for lens, im in pair.items():
            cam = raw.cameras[im.camera_id]
            if cam.model_name != "OPENCV_FISHEYE" or cam.width != cam.height:
                raise ValueError("Expected paired fisheye cameras")
            label = masks[lens, capture(im.name)]
            k = cam.params.copy()
            k[:4] *= label.shape[0] / cam.width
            lenses.append(
                Lens(
                    mx.array(im.cam_from_world().matrix(), mx.float32),
                    mx.array(k, mx.float32),
                    mx.array(label),
                    work / "sfm/images" / im.name,
                )
            )
        center = np.mean([im.projection_center() for im in pair.values()], axis=0)
        observations.append((center, lenses))
    return observations


@mx.compile
def perspective_project(xyz, pose, k, image):
    p = xyz @ pose[:, :3].T + pose[:, 3]
    uv = p[:, :2] / mx.maximum(p[:, 2:], 1e-6) * k[:2] + k[2:4]
    h, w = image.shape[:2]
    valid = (p[:, 2] > 0) & mx.all(uv >= 1, axis=1) & (uv[:, 0] < w - 1) & (uv[:, 1] < h - 1)
    x = mx.clip(uv[:, 0], 0, w - 1).astype(mx.int32)
    y = mx.clip(uv[:, 1], 0, h - 1).astype(mx.int32)
    return valid, image[y, x]


def votes(points, observations, scale, rgb=None):
    xyz = mx.array(points, mx.float32)
    count = len(points)
    core, seen, masked, supported = [mx.zeros(count, mx.int32) for _ in range(4)]
    rays = mx.zeros((count, 3))
    if rgb is not None:
        rgb = mx.array(rgb, mx.float32)
    for center, lenses in observations:
        eye = mx.array(center, mx.float32)
        near = mx.sum(mx.square(xyz - eye), axis=1) < (5.0 * scale) ** 2
        hit, valid, covered, match = [mx.zeros(count, mx.bool_) for _ in range(4)]
        for lens in lenses:
            sample = project if lens.calib.size == 8 else perspective_project
            if rgb is None:
                ok, label = sample(xyz, lens.pose, lens.calib, lens.mask)
            else:
                photo = cv2.imread(str(lens.photo), cv2.IMREAD_REDUCED_COLOR_2)
                if photo is None:
                    raise FileNotFoundError(lens.photo)
                if photo.shape[:2] != lens.mask.shape:
                    photo = cv2.resize(photo, lens.mask.shape[::-1], interpolation=cv2.INTER_AREA)
                packed = mx.concatenate(
                    [mx.array(photo[:, :, ::-1].copy()), lens.mask[:, :, None]], axis=-1
                )
                ok, values = sample(xyz, lens.pose, lens.calib, packed)
                label = values[:, 3]
                agreement = mx.mean(mx.abs(rgb - values[:, :3] / 255.0), axis=1) < 0.075
                match |= ok & (label == 0) & agreement
            valid |= ok & (label != 3)
            hit |= ok & (label == 2)
            covered |= ok & ((label == 1) | (label == 2))
        core, rays = accumulate(xyz, eye, hit & near, core, rays)
        seen += valid & near
        masked += covered & near
        supported += match & near
        mx.eval(core, rays, seen, masked, supported)
    core, seen, masked, supported = map(np.asarray, (core, seen, masked, supported))
    coherence = np.linalg.norm(np.asarray(rays), axis=1) / np.maximum(core, 1)
    angle = np.degrees(np.arccos(np.clip(coherence, 0, 1)))
    return core, seen, masked, supported, angle


def height_votes(frame, observations, step=0.045):
    eyes = frame.local(np.stack([eye for eye, _ in observations]))
    lo = eyes[:, :2].min(axis=0) - 3.1
    hi = eyes[:, :2].max(axis=0) + 3.1
    step = max(step, float(np.sqrt(np.prod(hi - lo) / 85000)))
    ys, xs = np.mgrid[lo[1] : hi[1] : step, lo[0] : hi[0] : step]
    levels = np.asarray([0.12, 0.25, 0.40, 0.53, 0.66, 0.78, 0.90, 1.02, 1.14])
    xx, yy, zz = np.broadcast_arrays(xs[..., None], ys[..., None], levels)
    samples = np.column_stack([q.ravel() for q in (xx, yy, zz)])
    result = votes(frame.world(samples), observations, frame.height)
    core, seen, masked, _, angle = [q.reshape(xx.shape) for q in result]
    return xs, ys, levels, core, seen, masked, angle


def confidence(core, seen, masked, angle):
    fraction = (core + 0.35 * (masked - core)) / np.maximum(seen, 1)
    return fraction * np.clip((angle - 7) / 16, 0, 1) * np.minimum(core / 12, 1)


def load_perspective(work, cameras):
    """Use full pinhole images, including clean views (negative evidence)."""
    if not cameras:
        return []
    cameras = sorted(cameras, key=lambda c: capture(c.image_name))
    samples = np.linspace(0, len(cameras) - 1, min(128, len(cameras))).round().astype(int)
    observations = []
    for index in samples:
        cam = cameras[index]
        label = cv2.imread(str(work / "colmap/masks" / (cam.image_name + ".png")), 0)
        if label is None:
            raise FileNotFoundError(cam.image_name)
        height, width = label.shape
        shrink = min(1, 800 / max(width, height))
        w, h = round(width * shrink), round(height * shrink)
        blocked = np.uint8(cv2.resize(label, (w, h), interpolation=cv2.INTER_NEAREST) < 128)
        # Never count padding from undistortion as positive human evidence.
        blocked[:2, :] = blocked[-2:, :] = blocked[:, :2] = blocked[:, -2:] = 0
        labels = blocked + cv2.erode(blocked, np.ones((5, 5), "uint8"))
        params = np.asarray(cam.K).copy()
        params[0] *= w / width
        params[1] *= h / height
        k = mx.array([params[0, 0], params[1, 1], params[0, 2], params[1, 2]], mx.float32)
        center = -cam.viewmat[:3, :3].T @ cam.viewmat[:3, 3]
        observations.append(
            (
                center,
                [
                    Lens(
                        mx.array(cam.viewmat[:3], mx.float32),
                        k,
                        mx.array(labels),
                        work / "colmap/images" / cam.image_name,
                    )
                ],
            )
        )
    return observations


@dataclass
class Volume:
    center: np.ndarray
    axes: np.ndarray
    radii: np.ndarray
    top: float
    strength: float
    profile: np.ndarray

    def distance(self, xy):
        return np.linalg.norm(((xy - self.center) @ self.axes) / self.radii, axis=-1)

    def report(self):
        return dict(
            center=self.center.tolist(),
            horizontalAxes=self.axes.tolist(),
            radii=self.radii.tolist(),
            top=float(self.top),
            confidence=float(self.strength),
            profile=self.profile.tolist(),
        )


def find_volumes(x, y, z, core, seen, masked, angle):
    """Require majority agreement across several heights AND angular diversity."""
    scores = confidence(core, seen, masked, angle)
    peak = np.mean(np.sort(scores, axis=2)[:, :, -4:], axis=2)
    step = x[0, 1] - x[0, 0]
    if step > 0.14:
        return []
    n, labels, stats, _ = cv2.connectedComponentsWithStats(np.uint8(peak > 0.50))
    volumes = []
    for label in range(1, n):
        area = stats[label, cv2.CC_STAT_AREA] * step**2
        if not 0.012 < area < 0.52:
            continue
        active = labels == label
        xy = np.column_stack([x[active], y[active]])
        weights = peak[active] ** 3
        center = np.average(xy, axis=0, weights=weights)
        eigen, axes = np.linalg.eigh(np.cov(xy.T, aweights=weights))
        if eigen[0] < 1e-6 or eigen[1] > 9 * eigen[0]:
            continue
        # The silhouette grows with distance behind an occluder. Bound the
        # footprint by camera height, then check each actual splat separately.
        radii = np.clip(2 * np.sqrt(eigen), [0.13, 0.16], [0.19, 0.26])
        profile = np.average(scores[active], axis=0, weights=weights)
        support = z[profile > 0.36]
        strength = float(peak[active].max())
        if len(support) < 3 or strength < 0.60 or support.max() < 0.50:
            continue
        top = min(1.27, float(support.max()) + 0.155)
        volumes.append(Volume(center, axes, radii, top, strength, profile))
    return volumes


def geometry_cameras(work, held):
    from types import SimpleNamespace

    raw = pycolmap.Reconstruction(work / "colmap/sparse")
    cameras = []
    for im in sorted(raw.images.values(), key=lambda im: im.name):
        if capture(im.name) in held:
            continue
        view = np.eye(4)
        view[:3] = im.cam_from_world().matrix()
        cameras.append(
            SimpleNamespace(
                viewmat=view, image_name=im.name, K=raw.cameras[im.camera_id].calibration_matrix()
            )
        )
    return cameras


def locate(work, depth):
    """Estimate all positions from the current capture. No imported areas or masks."""
    from x4.floor_support import collect_floor

    cameras = geometry_cameras(work, set(depth["holdout_times"]))
    rows = [dict(view=row["name"], capture=capture(row["name"])) for row in depth["maps"]]
    floor = collect_floor(work / "stereo", rows, cameras)
    if floor is None:
        return None, [], []
    frame = FloorFrame.create(floor)
    times = {capture(c.image_name) for c in cameras}
    rig = (work / "sfm/calibrated-rig.json").exists()
    observations = load_lenses(work, times) if rig else load_perspective(work, cameras)
    if len(observations) < 16:
        return frame, [], observations
    volumes = find_volumes(*height_votes(frame, observations))
    return frame, volumes, observations


def within_volumes(xyz, frame, volumes):
    if not volumes:
        return np.zeros(len(xyz), bool)
    local = frame.local(xyz)
    covered = np.zeros(len(xyz), bool)
    for v in volumes:
        bottom = 0.012 if v.profile[0] > 0.32 else 0.27
        covered |= (v.distance(local[:, :2]) < 0.90) & (local[:, 2] > bottom) & (local[:, 2] < v.top)
    return covered


def boundary_points(frame, v):
    """Narrow envelope of a repeatedly observed silhouette for training masks."""
    angles = np.linspace(0, 2 * np.pi, 24, endpoint=False)
    ring = np.column_stack((np.cos(angles), np.sin(angles))) * v.radii
    bottom = 0.008 if v.profile[0] > 0.32 else 0.23
    rings = []
    for z, r in (
        (bottom, 0.72),
        (0.39, 0.88),
        (0.71 * v.top, 0.92),
        (0.88 * v.top, 0.76),
        (v.top, 0.48),
    ):
        rings.append(np.column_stack([v.center + (ring * r) @ v.axes.T, np.full(len(ring), z)]))
    return frame.world(np.concatenate(rings))


def training_masks(base, output, scene, held, frame, volumes, *, approved=None):
    """Protect missed outlines. Keep original holdout masks byte-identical."""
    from concurrent.futures import ThreadPoolExecutor

    source = base / "masks"
    rig = (base.parent / "moving").is_dir()
    if not volumes:
        output.symlink_to(source, target_is_directory=True)
        return 0, 0, 0
    shapes = [boundary_points(frame, v) for v in volumes]
    if approved:
        from x4.occlusion_evidence import mask_evidence, sensor_coverage

        coverage = sensor_coverage(base.parent, scene, approved)

    def project_mask(im):
        src = source / (im.name + ".png")
        dest = output / (im.name + ".png")
        dest.parent.mkdir(parents=True, exist_ok=True)
        if capture(im.name) in held:
            dest.symlink_to(src)
            return 0, 0, 0
        cam = scene.cameras[im.camera_id]
        pose = im.cam_from_world().matrix()
        mask = None
        extended = 0
        for shape in shapes:
            pts = shape @ pose[:, :3].T + pose[:, 3]
            if (
                pts[:, 2].min() <= 0.14 * frame.height
                or np.linalg.norm(pts.mean(axis=0)) > 5 * frame.height
            ):
                continue
            xy = cam.img_from_cam(pts)
            if (
                not np.isfinite(xy).all()
                or (xy.max(axis=0) < 0).any()
                or (xy.min(axis=0) > [cam.width, cam.height]).any()
            ):
                continue
            if mask is None:
                mask = cv2.imread(str(src), 0)
                if mask is None:
                    raise FileNotFoundError(src)
            cover = np.zeros_like(mask)
            outline = cv2.convexHull(np.rint(xy - 0.5).astype(np.int32))
            cv2.fillConvexPoly(cover, outline, 1)
            count = int(cover.sum())
            added = (mask > 0) & (cover > 0)
            amount = int(added.sum())
            # A rigid object in front of an occluder should not disappear.
            # Restrict extensions to views with existing masked overlap and
            # never blank a camera or change an evaluation target.
            if not count or not amount or amount > 0.14 * mask.size or amount > count * 0.94:
                continue
            if amount > 0.65 * cv2.countNonZero(mask):
                continue
            mask[added] = 0
            extended += amount
        recovered = 0
        if approved and capture(im.name) in approved:
            permission = mask_evidence(im, cam, approved, rig)
            if permission.any():
                if mask is None:
                    mask = cv2.imread(str(src), 0)
                    if mask is None:
                        raise FileNotFoundError(src)
                # Only release locally measured pixels. Neither substitute
                # their RGB nor change evaluation masks or source masks.
                allowed = (permission > 0) & (mask == 0) & coverage(im)
                recovered = int(allowed.sum())
                mask[allowed] = 255
        if extended or recovered:
            if not cv2.imwrite(str(dest), mask):
                raise OSError(dest)
            return int(extended > 0), int(recovered > 0), recovered
        dest.symlink_to(src)
        return 0, 0, 0

    with ThreadPoolExecutor(4) as pool:
        return tuple(map(sum, zip(*pool.map(project_mask, scene.images.values()))))
