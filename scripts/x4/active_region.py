"""Render only tiles that can affect the masked RGB and SSIM objective."""

import numpy as np

# Calibrated interior shots can see far beyond the room through a window.
# Use the same camera range for optimisation, live views and final renders.
FAR_CLIP = 1600.0


def render_full(model, proxy, view, k, width, height, tile, degree, *, preblur=0.3,
                near_plane=0.01, far_plane=FAR_CLIP, clip_xy=None):
    return training_render(
        model, proxy, view, k, width, height, tile, degree, (0, 0, width, height),
        preblur=preblur, near_plane=near_plane, far_plane=far_plane, clip_xy=clip_xy,
    )


def frustum_radii(xy, radii, width, height, clip_xy):
    """Reject out-of-frustum centres in NDC as in Spark's clipXY test."""
    import mlx.core as mx

    half_size = mx.array([0.5 * width, 0.5 * height], dtype=mx.float32)
    keep = mx.all(mx.abs(xy - half_size) <= clip_xy * half_size, axis=-1, keepdims=True)
    return mx.where(keep, radii, mx.zeros_like(radii))


def display_variance(intrinsic, settings):
    """Retain the fitted footprint in angular units up to the native grid."""
    if not settings:
        return 0.3
    focal_area = float(intrinsic[0, 0] * intrinsic[1, 1])
    ratio = focal_area / settings["focalArea"]
    return 0.3 * min(1.0, ratio) * settings["strength"]


def display_opacities(opacities, conics, preblur):
    """Compensate the extra screen-space filter area, consistent with Spark.

    For the projected covariance C including 0.3 pixels², a splat with
    unfiltered covariance C - t I contributes the fraction sqrt(det(I-t C⁻¹)).
    The conic is already C⁻¹. The colour and stored 3D parameters do not change.
    """
    if not 0.0 <= preblur <= 0.3:
        raise ValueError("Invalid projected kernel variance")
    if preblur == 0.3:
        return opacities
    import mlx.core as mx

    a, b, d = (conics[..., i] for i in range(3))
    t = 0.3 - preblur
    fraction = (1.0 - t * a) * (1.0 - t * d) - mx.square(t * b)
    return opacities * mx.sqrt(mx.clip(fraction, 0.0, 1.0))


def active_region(valid, tile=16, window=11):
    """Leave the full SSIM context and a tile-aligned raster origin."""
    h, w = valid.shape
    rows, columns = np.flatnonzero(np.any(valid, axis=1)), np.flatnonzero(np.any(valid, axis=0))
    if len(rows) == 0:
        return (0, 0, w, h)

    def limits(index, length):
        # A valid pixel affects a window of centers, and each center sees
        # another half-window of detached background pixels. Include both.
        margin = max(window - 1, tile)
        start = max(0, (int(index[0]) - margin) // tile * tile)
        end = min(length, (int(index[-1]) + 1 + margin + tile - 1) // tile * tile)
        return start, end

    left, right = limits(columns, w)
    top, bottom = limits(rows, h)
    if (right - left) * (bottom - top) > 0.94 * w * h:
        return (0, 0, w, h)
    return (left, top, right, bottom)


def training_batch(cameras, cache, ids):
    import mlx.core as mx

    if len(ids) != 1:
        raise ValueError("Studio expects a single view per step")
    i = ids[0]
    cam = cameras[i]
    pixels, region = cache.training_view(i)
    left, top, right, bottom = region
    view = mx.array(cam.viewmat[None, None], dtype=mx.float32)
    intrinsics = mx.array(cam.K[None, None], dtype=mx.float32)
    rgba = mx.array(pixels[top:bottom, left:right][None]).astype(mx.float32) / 255.0
    return rgba, view, intrinsics, region


def crop_training(source):
    """Adapt the pinned trainer only in the gradient path. Score complete views."""
    old = """        target = target_batch_array(targets, batch_ids)
        viewmats, ks = camera_batch_arrays(cameras, batch_ids)"""
    size = """                width,
                height,
                args.tile_size,
                active_sh_degree,
            )
            losses.append"""
    if (
        source.count(old) != 1
        or source.count(size) != 1
        or source.count("            render = render_sh_model(") != 1
    ):
        raise RuntimeError("Upstream training batch API changed")
    source = source.replace(
        "            render = render_sh_model(", "            render = training_render("
    )
    source = source.replace(
        old, "        target, viewmats, ks, active = training_batch(cameras, targets, batch_ids)"
    )
    return source.replace(size, size.replace("active_sh_degree,", "active_sh_degree, active,"))


def training_render(
    model, proxy, view, k, width, height, tile, degree, active, with_depth=False, *,
    preblur=0.3, near_plane=0.01, expected_depth=False, far_plane=FAR_CLIP, clip_xy=None,
):
    """Project at full FOV, then clip rasterization to fully relevant tiles.

    Cropping K before projection changes covariance clamping at the new
    frustum edge. Shift only the projected means, preserving those ellipses
    and the densification statistics of the full sensor.
    """
    import mlx.core as mx
    import scanner_points_training_utils as renderer
    from x4.raster_tiles import sorted_tiles

    left, top, right, bottom = active
    projected = renderer.projection_ewa_3dgs_fused_forward(
        dict(
            means=model.means,
            quats=model.normalized_quats,
            scales=model.scales,
            viewmats=view,
            Ks=k,
            viewspace_points=proxy,
        ),
        image_width=width,
        image_height=height,
        eps2d=0.3,
        near_plane=near_plane,
        far_plane=far_plane,
        radius_clip=0.0,
        calc_compensations=False,
        camera_model=0,
    )
    if clip_xy is not None:
        projected["radii"] = frustum_radii(
            projected["means2d"], projected["radii"], width, height, clip_xy
        )
    xy = projected["means2d"] - mx.array([left, top], dtype=mx.float32)
    w, h = right - left, bottom - top
    grid = dict(I=1, tile_width=(w + tile - 1) // tile, tile_height=(h + tile - 1) // tile)
    alpha = display_opacities(model.opacities[:, None], projected["conics"], preblur)
    keys, ids = sorted_tiles(xy, projected, alpha, tile, grid)
    offsets = renderer.intersect_offset_forward(keys, **grid)
    colors = renderer.sh_colors_for_camera(model, view, degree)
    background = mx.full((1, 3), 0.025)
    if with_depth:
        # The route benchmark supervises camera-z in the same units as COLMAP.
        depth = projected["depths"] if expected_depth else 1 / mx.maximum(projected["depths"], 0.25)
        colors = mx.concatenate([colors, depth[..., None]], axis=-1)
        background = mx.array([[0.025, 0.025, 0.025, 0.0]])
    output = renderer.rasterize_to_pixels_3dgs_forward(
        dict(
            means2d=xy,
            conics=projected["conics"],
            colors=colors,
            opacities=alpha,
            backgrounds=background,
            tile_offsets=mx.stop_gradient(offsets),
            flatten_ids=mx.stop_gradient(ids),
        ),
        image_width=w,
        image_height=h,
        tile_size=tile,
    )
    pixels = output["render_colors"]
    result = dict(render_colors=pixels[..., :3], radii=projected["radii"],
                  flatten_ids=ids)
    if with_depth:
        alpha = output["render_alphas"][..., 0]
        if expected_depth:
            result["alpha"] = alpha
            result["expected_depth"] = pixels[..., 3] / mx.maximum(alpha, 1e-10)
        else:
            result["inverse"] = pixels[..., 3] / mx.maximum(alpha, 1e-3)
    return result
