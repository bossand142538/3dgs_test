"""Render a smooth offset camera flight through the X4 Gaussian checkpoint."""

import argparse
import json
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pycolmap
from PIL import Image
from scipy.interpolate import CubicSpline
from scipy.ndimage import gaussian_filter1d
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation, Slerp

HERE = Path(__file__).resolve().parent
WORK = HERE.parent
sys.path.insert(0, str(WORK.parent / ".tools/gsplat-mlx/scripts/test"))
sys.path.insert(0, str(WORK))
from source_clock import capture_times  # noqa: E402
from x4.active_region import display_variance, render_full as render_sh_model  # noqa: E402


def render_thumbnails(checkpoint, scene, images, side=440, *, display=None):
    """Keep source photographs out of the gallery and the standalone viewer."""
    import mlx.core as mx
    from scanner_points_training_utils import image_to_u8
    from train_360_points_multiview_3dgs_mlx import load_sh_checkpoint

    mx.set_cache_limit(1024**3)
    with np.load(checkpoint) as saved:
        degree = int(saved["active_sh_degree"])
    model = load_sh_checkpoint(checkpoint, degree)
    proxy = mx.zeros((1, 1, model.means.shape[1], 2), dtype=mx.float32)
    for image in images:
        camera = scene.cameras[image.camera_id]
        k = camera.calibration_matrix()
        scale = side / max(camera.width, camera.height)
        width, height = max(1, round(camera.width * scale)), max(1, round(camera.height * scale))
        k[0] *= width / camera.width
        k[1] *= height / camera.height
        view = np.eye(4)
        view[:3] = image.cam_from_world().matrix()
        result = render_sh_model(
            model,
            proxy,
            mx.array(view[None, None], dtype=mx.float32),
            mx.array(k[None, None], dtype=mx.float32),
            width,
            height,
            16,
            degree,
            preblur=display_variance(k, display),
        )
        yield Image.fromarray(image_to_u8(np.asarray(result["render_colors"][0])))


def cameras_for_path(dataset, view):
    folder = dataset / "sparse"
    if (folder / "0" / "images.bin").exists():
        folder = folder / "0"
    scene = pycolmap.Reconstruction(folder)
    centers, rotations, indices = [], [], []
    images = sorted(scene.images.values(), key=lambda im: im.name)
    for im in images:
        path = Path(im.name)
        if path.parent.as_posix() != view:
            continue
        indices.append(int(path.stem.split("_")[-1]))
        centers.append(im.projection_center())
        rotations.append(im.cam_from_world().rotation.matrix().T)
    if len(indices) < 3:
        raise ValueError(f"The sparse model has too few camera samples for {view}.")
    return np.array(indices), np.array(centers), np.array(rotations)


def flight_path(indices, centers, rotations, start, end, frames, yaw, pitch):
    if start < indices.min() or end > indices.max() or start >= end:
        raise ValueError(
            f"Requested path exceeds registered captures {indices.min()} to {indices.max()}."
        )
    chosen = (indices >= start - 4) & (indices <= end + 4)
    ids, xyz, rotation_matrices = indices[chosen], centers[chosen], rotations[chosen]
    if len(ids) < 3 or np.diff(ids).max() > 6:
        raise ValueError("Large gap in this registered camera path. Choose a contiguous segment.")
    # Interpolate onto regular half-second capture times, and suppress walking jitter.
    knots = np.linspace(ids[0], ids[-1], max(3, round((ids[-1] - ids[0]) / 2) + 1))
    knot_xyz = np.stack([np.interp(knots, ids, x) for x in xyz.T], axis=-1)
    knot_xyz = gaussian_filter1d(knot_xyz, 0.8, axis=0, mode="nearest")
    knot_quats = Slerp(ids, Rotation.from_matrix(rotation_matrices))(knots).as_quat()
    for i in range(1, len(knot_quats)):
        if np.dot(knot_quats[i], knot_quats[i - 1]) < 0:
            knot_quats[i] *= -1
    knot_quats = gaussian_filter1d(knot_quats, 1.15, axis=0, mode="nearest")
    progress = np.linspace(0, 1, frames)
    # A very gentle ease-in/out keeps most of the route at walking speed.
    eased = 0.7 * progress + 0.3 * progress**2 * (3 - 2 * progress)
    sample = start + (end - start) * eased
    positions = CubicSpline(knots, knot_xyz, bc_type="natural")(sample)
    facing = Slerp(knots, Rotation.from_quat(knot_quats))(sample)
    travel_step = np.median(np.linalg.norm(np.diff(xyz, axis=0), axis=1) / np.diff(ids) * 2)
    offset = travel_step * (0.18 + 0.18 * np.sin(progress * np.pi))
    positions += facing.as_matrix()[:, :, 0] * offset[:, None]
    # Local camera X points right, Y points down, and Z points forward.
    orientation = (
        facing
        * Rotation.from_euler("Y", yaw, degrees=True)
        * Rotation.from_euler("X", -pitch, degrees=True)
    )
    world_to_cam = np.tile(np.eye(4), (frames, 1, 1))
    inverse = orientation.inv().as_matrix()
    world_to_cam[:, :3, :3] = inverse
    world_to_cam[:, :3, 3] = np.einsum("fij,fj->fi", -inverse, positions)
    return world_to_cam.astype("f4"), positions, offset


def automatic_path(indices, centers, rotations, times, frames):
    """Smooth the recovered trajectory and turn rate while retaining its endpoints."""
    if len(indices) < 3 or len(times) != len(indices) or np.any(np.diff(times) <= 0):
        raise ValueError("Camera times must be strictly ordered")
    # Never interpolate a flight between disconnected parts of a scan.
    jumps = np.linalg.norm(np.diff(centers, axis=0), axis=1)
    breaks = np.diff(times) > max(1.5, np.median(np.diff(times)) * 8)
    breaks |= jumps > max(1e-7, 12 * np.percentile(jumps, 70))
    groups = np.split(np.arange(len(indices)), np.flatnonzero(breaks) + 1)
    chosen = max(groups, key=len)
    if len(chosen) < 3:
        raise ValueError("Too few connected camera poses to render a flight")
    t, xyz, r = times[chosen], centers[chosen], rotations[chosen]
    knots = np.linspace(t[0], t[-1], len(chosen))
    xyz = np.stack([np.interp(knots, t, axis) for axis in xyz.T], axis=1)
    quat = Slerp(t, Rotation.from_matrix(r))(knots).as_quat()
    for i in range(1, len(quat)):
        if np.dot(quat[i], quat[i - 1]) < 0:
            quat[i] *= -1
    sigma = min(2.4, max(0.65, len(chosen) / 95))
    xyz = gaussian_filter1d(xyz, sigma, axis=0, mode="nearest")
    quat = gaussian_filter1d(quat, sigma * 1.25, axis=0, mode="nearest")
    facing = Rotation.from_quat(quat)
    travel = np.linalg.norm(np.diff(xyz, axis=0), axis=1)
    turns = (facing[1:] * facing[:-1].inv()).magnitude()
    # Slow down when turning. Retain a time component for pauses and near-stationary scans.
    duration = (
        0.2 + 0.50 * travel / max(travel.mean(), 1e-8) + 0.30 * turns / max(turns.mean(), 1e-8)
    )
    duration = gaussian_filter1d(duration, 1.2, mode="nearest")
    clock = np.r_[0, np.cumsum(duration)]
    progress = np.linspace(0, 1, frames)
    sample = (0.80 * progress + 0.20 * progress**2 * (3 - 2 * progress)) * clock[-1]
    positions = CubicSpline(clock, xyz, bc_type="natural")(sample)
    inverse = Slerp(clock, facing)(sample).inv().as_matrix()
    mats = np.tile(np.eye(4), (frames, 1, 1))
    mats[:, :3, :3] = inverse
    mats[:, :3, 3] = -np.einsum("fij,fj->fi", inverse, positions)
    return mats.astype("f4"), positions, int(indices[chosen[0]]), int(indices[chosen[-1]])


def flight_intrinsics(camera, long_edge, rig):
    aspect = 16 / 9 if rig else camera.width / camera.height
    width = max(2, round(min(aspect, 1) * long_edge / 2) * 2)
    height = max(2, round(min(1 / aspect, 1) * long_edge / 2) * 2)
    k = camera.calibration_matrix().astype("f4")
    if rig:
        focal = width / (2 * np.tan(np.deg2rad(84 / 2)))
        k = np.array([[focal, 0, width / 2], [0, focal, height / 2], [0, 0, 1]], dtype="f4")
    else:
        k[0] *= width / camera.width
        k[1] *= height / camera.height
        # Retain a small margin at the edge of the calibrated image after stabilization.
        k[0, 0] *= 1.045
        k[1, 1] *= 1.045
    return width, height, k


def stream_frames(frames, encode):
    """Overlap the next Metal render with one ordered CPU conversion and write."""
    with ThreadPoolExecutor(1) as writer:
        pending = None
        for i, frame in enumerate(frames):
            if pending is not None:
                pending.result()
            pending = writer.submit(encode, i, frame)
        if pending is not None:
            pending.result()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--view", default="a_mid")
    parser.add_argument("--start", type=int, help="Capture filename index")
    parser.add_argument("--end", type=int, help="Capture filename index")
    parser.add_argument("--yaw", type=float, default=-19, help="Degrees right of the optical axis")
    parser.add_argument("--pitch", type=float, default=4, help="Degrees down from the optical axis")
    parser.add_argument("--hfov", type=float, default=84)
    parser.add_argument("--seconds", type=float, default=7.5)
    parser.add_argument("--fps", type=int, default=24)
    parser.add_argument("--automatic", action="store_true")
    parser.add_argument("--flight-source", type=Path, help="X4 motion data for the preview only")
    parser.add_argument("--long-edge", type=int, default=1440)
    parser.add_argument("--display", type=Path)
    args = parser.parse_args()
    if args.seconds <= 0 or args.fps <= 0 or not 15 <= args.hfov <= 140:
        parser.error("Invalid duration, frame rate, or horizontal field of view.")
    args.out_dir.mkdir(parents=True, exist_ok=True)
    width, height = 960, 540
    nframes = round(args.seconds * args.fps)
    if nframes < 6:
        parser.error("At least six frames are required.")
    indices, centers, rotations = cameras_for_path(args.data, args.view)
    guidance = None
    if args.automatic:
        scene = pycolmap.Reconstruction(args.data / "sparse")
        camera = next(iter(scene.cameras.values()))
        rig = args.view != "."
        width, height, intrinsics = flight_intrinsics(camera, args.long_edge, rig)
        sampled = json.loads((args.data.parent / "sampling.json").read_text())
        by_capture = capture_times(sampled)
        times = np.array([by_capture[i] for i in indices]) if by_capture else indices.astype(float)
        if rig:
            from x4.flight_direction import guided_rotations

            down = sensor = None
            if args.flight_source and by_capture and args.view == "a_mid":
                from x4.flight_horizon import horizon

                down, sensor = horizon(args.flight_source, times, rotations)
            rotations, guidance = guided_rotations(
                scene, indices, centers, rotations, times, world_down=down
            )
            if sensor and guidance:
                guidance.update(horizon=sensor, pitch=2.0)
        mats, positions, args.start, args.end = automatic_path(
            indices, centers, rotations, times, nframes
        )
        offsets = cKDTree(centers).query(positions)[0]
        args.hfov = float(np.degrees(2 * np.arctan(width / (2 * intrinsics[0, 0]))))
        args.yaw = args.pitch = 0
    else:
        if args.start is None or args.end is None:
            segments = np.split(indices, np.flatnonzero(np.diff(indices) > 6) + 1)
            segment = max(segments, key=len)
            if len(segment) < 3:
                print("Too few contiguous captures for a camera flight")
                return
            args.start = int(segment[0])
            args.end = int(segment[min(10, len(segment) - 1)])
        mats, positions, offsets = flight_path(
            indices, centers, rotations, args.start, args.end, nframes, args.yaw, args.pitch
        )
        focal = width / (2 * np.tan(np.deg2rad(args.hfov / 2)))
        intrinsics = np.array(
            [[focal, 0, width / 2], [0, focal, height / 2], [0, 0, 1]], dtype="f4"
        )

    import mlx.core as mx
    from scanner_points_training_utils import image_to_u8
    from train_360_points_multiview_3dgs_mlx import load_sh_checkpoint

    mx.set_cache_limit(1024**3)
    with np.load(args.checkpoint) as saved:
        degree = int(saved["active_sh_degree"])
    model = load_sh_checkpoint(args.checkpoint, degree)
    filter_spec = json.loads(args.display.read_text())["settings"] if args.display else None
    variance = display_variance(intrinsics, filter_spec)
    ks = mx.array(intrinsics[None, None, ...])
    screen_points = mx.zeros((1, 1, model.means.shape[1], 2), dtype=mx.float32)
    contact_at = np.linspace(0, nframes - 1, 6).round().astype(int).tolist()
    poster_at = round((nframes - 1) * 0.40)

    # Publish after encoding completes to avoid leaving partial deliverables.
    with TemporaryDirectory(dir=args.out_dir) as temporary:
        dest = Path(temporary)
        ffmpeg = [
            "ffmpeg",
            "-nostdin",
            "-hide_banner",
            "-loglevel",
            "error",
            "-f",
            "rawvideo",
            "-pixel_format",
            "rgb24",
            "-video_size",
            f"{width}x{height}",
            "-framerate",
            str(args.fps),
            "-i",
            "pipe:0",
            "-an",
            "-vf",
            "scale=out_color_matrix=bt709,format=yuv420p",
            "-c:v",
            "libx264",
            "-preset",
            "fast",
            "-crf",
            "18",
            "-colorspace",
            "bt709",
            "-color_primaries",
            "bt709",
            "-color_trc",
            "bt709",
            "-movflags",
            "+faststart",
            str(dest / "preview.mp4"),
        ]
        ratio = 320 / max(width, height)
        tw, th = round(width * ratio), round(height * ratio)
        sheet = Image.new("RGB", (3 * tw, 2 * th))
        process = subprocess.Popen(ffmpeg, stdin=subprocess.PIPE)

        def frames():
            for mat in mats:
                render = render_sh_model(
                    model,
                    screen_points,
                    mx.array(mat[None, None, ...]),
                    ks,
                    width,
                    height,
                    16,
                    degree,
                    preblur=variance,
                )
                # Materialize on the MLX thread. Only NumPy pixels cross to the encoder.
                yield np.asarray(render["render_colors"][0])

        def encode(i, frame):
            rgb = np.ascontiguousarray(image_to_u8(frame))
            process.stdin.write(memoryview(rgb).cast("B"))
            if i == poster_at:
                Image.fromarray(rgb).save(dest / "preview.jpg", quality=95, subsampling=0)
            if i in contact_at:
                slot = contact_at.index(i)
                thumb = Image.fromarray(rgb).resize((tw, th), Image.Resampling.LANCZOS)
                sheet.paste(thumb, ((slot % 3) * tw, (slot // 3) * th))

        try:
            stream_frames(frames(), encode)
            process.stdin.close()
            if process.wait() != 0:
                raise RuntimeError("FFmpeg failed to encode the preview")
        finally:
            if process.poll() is None:
                process.kill()
                process.wait()
            if not process.stdin.closed:
                process.stdin.close()
        sheet.save(dest / "preview-contact.jpg", quality=92, subsampling=0)
        distance, _ = cKDTree(centers).query(positions)
        metadata = dict(
            source="Native Gaussian checkpoint rendered at interpolated novel poses",
            checkpoint=args.checkpoint.name,
            automatic=args.automatic,
            display=filter_spec,
            preblur=variance,
            guidance=guidance,
            frames=nframes,
            fps=args.fps,
            size=[width, height],
            view=args.view,
            start=args.start,
            end=args.end,
            hfov=args.hfov,
            yaw=args.yaw,
            pitch=args.pitch,
            minimum_offset_colmap_units=float(min(offsets)),
            maximum_offset_colmap_units=float(max(offsets)),
            median_distance_to_nearest_sampled_lens_center=float(np.median(distance)),
        )
        (dest / "preview-camera.json").write_text(json.dumps(metadata, indent=2) + "\n")
        for path in dest.iterdir():
            path.replace(args.out_dir / path.name)
        print(json.dumps(metadata), flush=True)


if __name__ == "__main__":
    main()
