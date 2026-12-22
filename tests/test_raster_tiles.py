"""Check the tile lists against the pinned renderer and all omitted pixel centres."""

import sys
import unittest
from pathlib import Path
from unittest.mock import patch

import mlx.core as mx
import numpy as np
from gsplat_core import intersect_offset_forward, rasterize_to_pixels_3dgs_forward

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from x4.raster_tiles import sorted_tiles  # noqa: E402

GRID = dict(I=1, tile_width=7, tile_height=5)


def footprints(n=769):
    rng = np.random.default_rng(602)
    xy = rng.uniform((-10, -10), (116, 83), size=(n, 2))
    # Include half pixels on both sides of a tile boundary.
    xy[:4] = [(15.5, 15.5), (16.5, 16.5), (16, 16), (15.99999, 16.00001)]
    sizes = np.exp(rng.uniform(np.log(0.55), np.log(65), (n, 2)))
    rotations, _ = np.linalg.qr(rng.normal(size=(n, 2, 2)))
    axes = rotations * sizes[:, None]
    cov = axes @ axes.transpose(0, 2, 1)
    inv = np.linalg.inv(cov)
    conics = inv[:, (0, 0, 1), (0, 1, 1)]
    radii = np.ceil(3.33 * np.sqrt(np.diagonal(cov, axis1=1, axis2=2))).astype("i4")
    radii[::43] = 0
    opacity = rng.uniform(0, 1, n)
    opacity[:5] = [0, 1 / 255, 1 / 255 + 1e-7, 1 / 255 - 1e-7, 1]
    opacity[5::4] *= 0.01

    def view(x):
        return mx.array(x.astype("f4")[None, None])

    return (
        view(xy),
        dict(
            radii=mx.array(radii[None, None]),
            conics=view(conics),
            # Repeated depths exercise sorting when the depth bits tie.
            depths=view(rng.integers(1, 4, n)),
        ),
        view(opacity),
    )


def lists(xy, projected, alpha):
    with patch("x4.raster_tiles._eligible", return_value=False):
        reference = sorted_tiles(xy, projected, alpha, 16, GRID)
    return reference, sorted_tiles(xy, projected, alpha, 16, GRID)


def draw(xy, projected, opacity, hits, colors):
    keys, ids = hits
    params = dict(
        means2d=xy,
        conics=projected["conics"],
        colors=colors,
        opacities=opacity,
        backgrounds=mx.full((1, colors.shape[-1]), 0.025),
        tile_offsets=intersect_offset_forward(keys, **GRID),
        flatten_ids=ids,
    )
    result = rasterize_to_pixels_3dgs_forward(params, image_width=107, image_height=75, tile_size=16)
    return result["render_colors"], result["render_alphas"]


class RasterTilesTest(unittest.TestCase):
    def test_removed_tiles_have_no_contributing_pixel_and_keep_depth_order(self):
        xy, projected, alpha = footprints()
        old, new = lists(xy, projected, alpha)

        def pairs(values):
            return list(zip(*(np.asarray(a).tolist() for a in values), strict=True))

        before, after = pairs(old), pairs(new)
        self.assertLess(len(after), 0.85 * len(before))
        kept = set(after)
        self.assertEqual(after, [item for item in before if item in kept])
        dropped = sorted(set(before) - kept)
        cells, ids = np.asarray(dropped, dtype=np.int64).T
        t = cells >> 32
        yy, xx = np.indices((16, 16))
        x, y = np.asarray(xy)[0, 0, ids].T
        dx = x[:, None] - (t % GRID["tile_width"])[:, None] * 16 - xx.ravel() - 0.5
        dy = y[:, None] - (t // GRID["tile_width"])[:, None] * 16 - yy.ravel() - 0.5
        a, b, c = np.asarray(projected["conics"])[0, 0, ids].T[:, :, None]
        sigma = 0.5 * (a * dx**2 + c * dy**2) + b * dx * dy
        peak = np.asarray(alpha)[0, 0, ids, None] * np.exp(-sigma)
        self.assertLess(float(np.max(peak)), 1 / 255)

    def test_equal_color_depth_and_alpha_for_partial_tiles(self):
        xy, projected, alpha = footprints(437)
        old, new = lists(xy, projected, alpha)
        for channels in (3, 4):
            colors = mx.array(np.random.default_rng(17).uniform(size=(1, 1, 437, channels)).astype("f4"))
            ref = draw(xy, projected, alpha, old, colors)
            trial = draw(xy, projected, alpha, new, colors)
            for left, right in zip(ref, trial, strict=True):
                np.testing.assert_array_equal(np.asarray(left), np.asarray(right))

    def test_all_transparent_full_and_empty_lists(self):
        xy, projected, alpha = footprints(11)
        alpha = mx.full(alpha.shape, 0.001)
        colors = mx.ones((1, 1, 11, 3))
        for empty in (False, True):
            if empty:
                projected["radii"] = mx.zeros_like(projected["radii"])
            before, after = lists(xy, projected, alpha)
            self.assertEqual(after[0].size, 0)
            self.assertEqual(after[1].size, 0)
            for hits in (before, after):
                rgb, weights = draw(xy, projected, alpha, hits, colors)
                self.assertTrue(np.all(np.asarray(weights) == 0))
                self.assertTrue(np.all(np.asarray(rgb) == np.float32(0.025)))

    def test_gradient_flows_through_rendered_values(self):
        xy, projected, alpha = footprints(29)
        colors = mx.full((1, 1, 29, 3), 0.7)

        def render(a):
            hits = sorted_tiles(xy, projected, a, 16, GRID)
            rgb, weights = draw(xy, projected, a, hits, colors)
            return mx.mean(rgb) + 0.4 * mx.mean(weights)

        with patch("x4.raster_tiles._eligible", return_value=False):
            ref = np.asarray(mx.grad(render)(alpha))
        trial = np.asarray(mx.grad(render)(alpha))
        self.assertGreater(np.linalg.norm(trial), 0)
        # The existing Metal backward pass accumulates contributions atomically.
        np.testing.assert_allclose(ref, trial, rtol=2e-4, atol=1e-6)
