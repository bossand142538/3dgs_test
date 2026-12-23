"""Calibrated global mapping with a replaceable bearing solver and measured refinement.

Uses the public PyCOLMAP 4.2.1 track/rotation, robust BA and triangulation
interfaces. The bearing solver consumes each lens independently in rig coordinates.
"""

from __future__ import annotations

import copy
import time
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pycolmap as pc
from gpu_pose_tracks import (
    adjustment_input,
    apply_adjustment,
    apply_positions,
    observations,
)


def adjust(model, options, *, fixed=False):
    if model.num_points3D() < 100:
        raise ValueError("Too few triangulated points")
    settings = copy.deepcopy(options)
    settings.constant_rig_from_world_rotation = fixed
    selection = pc.BundleAdjustmentConfig()
    for iid in sorted(model.reg_image_ids()):
        selection.add_image(iid)
    selection.fix_gauge(pc.BundleAdjustmentGauge.TWO_CAMS_FROM_WORLD)
    ba = pc.create_default_bundle_adjuster(settings, selection, model)
    result = ba.solve()
    if not result.is_solution_usable():
        raise ValueError("Bundle adjustment failed")
    return result.brief_report()


def filter_model(model, max_error=0.01, angle=None):
    manager = pc.ObservationManager(model)
    n = manager.filter_points3D_with_large_reprojection_error(
        max_error, model.point3D_ids(), pc.ReprojectionErrorType.NORMALIZED
    )
    if angle is not None:
        n += manager.filter_points3D_with_small_triangulation_angle(
            angle, model.point3D_ids()
        )
    return n


def cuda_adjust(model, settings, *, fixed=False, profile, strict=False):
    from gpu_pose_adjust import Problem

    start = time.monotonic()
    obs = adjustment_input(model, settings.min_track_length if strict else 0)
    problem = Problem(obs, device="cuda")
    calls = []
    steps = min(120, settings.ceres.solver_options.max_num_iterations) if strict else 20
    if fixed:
        calls.append(problem.solve(fixed=True, iterations=steps))
    calls.append(problem.solve(iterations=steps))
    apply_adjustment(model, obs, *problem.solution())
    profile.setdefault("bundle", []).append(
        {
            "seconds": time.monotonic() - start,
            "solves": calls,
        }
    )


def refine(model, config, solve=adjust):
    """Progress from a translation-only step to joint robust optimization."""
    settings = config.mapper.get_bundle_adjustment()
    settings.ceres.solver_options.num_threads = config.num_threads
    err = config.mapper.max_normalized_reproj_error
    angle = config.mapper.min_tri_angle_deg
    for multiplier in (3, 2, 1):
        solve(model, settings, fixed=True)
        if solve is adjust:
            solve(model, settings)
        model.normalize()
        changed = filter_model(model, max_error=err * multiplier)
        if (
            changed <= 0.001 * model.num_points3D()
            and filter_model(model, max_error=err) <= 0.001 * model.num_points3D()
        ):
            break
    filter_model(model, err, angle)


def recover_tracks(model, config, cache, solve=adjust):
    """Recover all compatible feature tracks, including ones omitted by the global initializer."""
    mapper = pc.IncrementalMapper(cache)
    tri = config.mapper.get_retriangulation()
    tri.random_seed = config.random_seed
    options = pc.IncrementalMapperOptions(random_seed=config.random_seed)
    ba = config.mapper.get_bundle_adjustment()
    ba.ceres.solver_options.num_threads = config.num_threads
    fixed = copy.deepcopy(ba)
    fixed.refine_rig_from_world = fixed.refine_sensor_from_rig = False
    fixed.min_track_length = 0
    fixed.ceres.loss_function_type = type(fixed.ceres.loss_function_type).TRIVIAL
    fixed.ceres.solver_options.gradient_tolerance = 1.0
    fixed.ceres.solver_options.function_tolerance = 0.0
    fixed.ceres.solver_options.parameter_tolerance = 0.0
    fixed.ceres.solver_options.max_num_iterations = 50
    model.delete_all_points2D_and_points3D()
    mapper.begin_reconstruction(model)
    for iid in model.reg_image_ids():
        mapper.triangulate_image(tri, iid)
    mapper.iterative_global_refinement(5, 5e-4, options, fixed, tri, False)
    mapper.end_reconstruction(False)
    for _ in range(2):
        filter_model(model, config.mapper.max_normalized_reproj_error)
        solve(model, ba)
    model.normalize()
    filter_model(
        model,
        config.mapper.max_normalized_reproj_error,
        config.mapper.min_tri_angle_deg,
    )
    model.update_point_3d_errors()


def solve_position(
    model, *, device="cuda", strict=False, bounded_seed=None, combine=False
):
    obs = observations(model)
    if bounded_seed is not None:
        from gpu_pose_bounded import consensus, initial_values, position

        centers, xyz, report = (consensus if combine else position)(
            obs, initial_values(model, obs, bounded_seed), device=device
        )
    else:
        from gpu_pose_position import position

        centers, xyz, report = position(
            obs, device=device, max_iterations=180 if strict else 70
        )
    apply_positions(model, obs, centers, xyz)
    if strict:
        model.normalize()
    return report


def mapping(
    db, images, folder, config, *, profile, position=solve_position, bundle="ceres"
):
    """Return in-memory reconstructions. Never overwrite the native retry directory."""
    if pc.__version__.split("+")[0] != "4.2.1":
        raise ValueError("Unexpected PyCOLMAP API")
    from functools import partial

    if bundle not in {
        "ceres",
        "cuda",
        "mixed",
        "strict",
        "strict_mixed",
        "strict_ba",
        "strict_bounded",
        "strict_consensus",
    }:
        raise ValueError("Unknown bundle solver")
    strict = bundle.startswith("strict")
    if strict and position is solve_position:
        combine = bundle == "strict_consensus"
        seed = config.random_seed if combine or bundle == "strict_bounded" else None
        position = partial(
            solve_position, strict=True, bounded_seed=seed, combine=combine
        )
    solve = (
        adjust
        if bundle == "ceres"
        else partial(cuda_adjust, profile=profile, strict=strict)
    )
    clock = time.monotonic()
    track_opts = copy.deepcopy(config)
    options = track_opts.mapper
    native_position = bundle == "strict_ba"
    options.skip_global_positioning = not native_position
    options.skip_bundle_adjustment = True
    options.skip_retriangulation = True
    with TemporaryDirectory(dir=folder.parent, prefix="global-tracks-") as tmp:
        models = pc.global_mapping(db, images, Path(tmp), track_opts)
    if not models:
        raise ValueError("No global camera orientations")
    key = (
        "orientation_and_position_seconds" if native_position else "orientation_seconds"
    )
    profile[key] = time.monotonic() - clock
    with pc.Database.open(db) as database:
        cache = pc.DatabaseCache.create(
            database,
            pc.DatabaseCacheOptions(
                min_num_matches=config.min_num_matches,
                ignore_watermarks=config.ignore_watermarks,
                image_names=set(config.image_names),
            ),
        )
    profile["components"] = []
    for model in models.values():
        entry = {}
        profile["components"].append(entry)
        if not native_position:
            start = time.monotonic()
            entry["positioning"] = position(model)
            entry["positioning_total_seconds"] = time.monotonic() - start
        start = time.monotonic()
        refine(model, config, solve)
        entry["adjust_seconds"] = time.monotonic() - start
        start = time.monotonic()
        recover_tracks(
            model,
            config,
            cache,
            solve
            if bundle
            in ("cuda", "strict", "strict_ba", "strict_bounded", "strict_consensus")
            else adjust,
        )
        entry["retriangulate_seconds"] = time.monotonic() - start
        if any(Path(images).glob("*/*.jpg")):
            model.extract_colors_for_all_images(images, config.num_threads)
        if not np.isfinite(model.compute_mean_reprojection_error()):
            raise ValueError("Failed to produce finite reprojections")
    profile["elapsed_seconds"] = time.monotonic() - clock
    return models
