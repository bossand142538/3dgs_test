"""Transfer a calibrated dual-lens COLMAP track graph to a compact bearing problem."""

from __future__ import annotations

import numpy as np


def observations(model, *, adjustment=False, minimum=0):
    """Collect only linked observations, with a separate center for each physical lens."""
    frames = sorted(model.reg_frame_ids())
    if len(frames) < 6 or len(model.rigs) != 1 or len(model.cameras) != 2:
        raise ValueError("Expected a single connected X4 rig")
    frame_index = {fid: i for i, fid in enumerate(frames)}
    rig = next(iter(model.rigs.values()))
    if len(rig.non_ref_sensors) != 1:
        raise ValueError("Missing calibrated second lens")
    sensor = rig.sensor_from_rig(next(iter(rig.non_ref_sensors))).matrix()
    poses = np.stack([model.frame(i).rig_from_world.matrix() for i in frames])
    rays, offsets, ids, indices, uvs, secondary = [], [], [], [], [], []
    cameras = [None, None]
    for _, im in sorted(model.images.items()):
        if not im.has_pose:
            continue
        cam = im.camera
        if cam.model_name != "OPENCV_FISHEYE":
            raise ValueError("Only the calibrated X4 fisheye model is supported")
        obs = im.get_observation_points2D()
        if not obs:
            continue
        xy = np.stack([o.xy for o in obs])
        pid = np.fromiter((o.point3D_id for o in obs), np.int64)
        nonref = int(not im.is_ref_in_frame())
        cameras[nonref] = np.array(cam.params)
        rot = im.cam_from_world().rotation.matrix()
        ray = cam.cam_ray_from_img(xy) @ rot if not adjustment else np.empty((0, 3))
        if not np.isfinite(ray).all():
            raise ValueError("Invalid inverse fisheye projection")
        offset = -rot.T @ sensor[:, 3] if nonref else np.zeros(3)
        rays.append(ray)
        offsets.append(np.broadcast_to(offset, ray.shape))
        ids.append(pid)
        indices.append(np.full(len(pid), frame_index[im.frame_id]))
        secondary.append(np.full(len(pid), nonref))
        uvs.append(xy)
    if any(row is None for row in cameras) or not np.isfinite(sensor).all():
        raise ValueError(
            "Both calibrated sensors must have valid poses and observations"
        )
    point_ids, p, lengths = np.unique(
        np.concatenate(ids), return_inverse=True, return_counts=True
    )
    order = np.argsort(p, kind="stable")
    if minimum > 1:
        # The native global BA excludes two-view points. They still participate
        # in the later retriangulation pass and must not be deleted here.
        keep = lengths >= minimum
        order = order[keep[p[order]]]
        point_ids = point_ids[keep]
        p = (np.cumsum(keep) - 1)[p]
    cam = np.concatenate(indices)[order]
    if len(np.unique(cam)) != len(frames) or len(point_ids) < 16:
        raise ValueError("Under-constrained track graph")
    return {
        "cam": cam,
        "point": p[order],
        "bearing": None if adjustment else np.concatenate(rays)[order],
        "offset": None if adjustment else np.concatenate(offsets)[order],
        "uv": np.concatenate(uvs)[order],
        "second": np.concatenate(secondary)[order],
        "intrinsic": np.stack(cameras),
        "pose": poses,
        "sensor": sensor,
        "frame_ids": np.array(frames),
        "point_ids": point_ids,
    }


def apply_positions(model, obs, centers, xyz):
    import pycolmap as pc

    if not np.isfinite(xyz).all() or not np.isfinite(centers).all():
        raise ValueError("Non-finite point or camera location")
    for fid, mat, center in zip(obs["frame_ids"], obs["pose"], centers, strict=True):
        rotation = mat[:, :3]
        model.frame(int(fid)).rig_from_world = pc.Rigid3d(
            np.c_[rotation, -rotation @ center]
        )
    points = model.points3D
    for pid, value in zip(obs["point_ids"], xyz, strict=True):
        points[int(pid)].xyz = value
    manager = pc.ObservationManager(model)
    # The two physical lenses have known intrinsics. Native GLOMAP also applies
    # the stricter one-degree threshold to every such observation.
    manager.filter_points3D_with_large_reprojection_error(
        1.0, model.point3D_ids(), pc.ReprojectionErrorType.ANGULAR
    )
    manager.filter_points3D_with_small_triangulation_angle(1.0, model.point3D_ids())
    manager.filter_points3D_with_large_reprojection_error(
        0.1, model.point3D_ids(), pc.ReprojectionErrorType.NORMALIZED
    )
    model.update_point_3d_errors()


def adjustment_input(model, minimum=0):
    obs = observations(model, adjustment=True, minimum=minimum)
    rows = model.points3D
    obs["xyz"] = np.stack([rows[int(pid)].xyz for pid in obs["point_ids"]])
    return obs


def apply_adjustment(model, obs, pose, sensor, xyz):
    import pycolmap as pc

    if not all(np.isfinite(data).all() for data in (pose, sensor, xyz)):
        raise ValueError("Unusable bundle adjustment output")
    rig = next(iter(model.rigs.values()))
    second = next(iter(rig.non_ref_sensors))
    rig.set_sensor_from_rig(second, pc.Rigid3d(sensor))
    for fid, mat in zip(obs["frame_ids"], pose, strict=True):
        model.frame(int(fid)).rig_from_world = pc.Rigid3d(mat)
    points = model.points3D
    for pid, value in zip(obs["point_ids"], xyz, strict=True):
        points[int(pid)].xyz = value
