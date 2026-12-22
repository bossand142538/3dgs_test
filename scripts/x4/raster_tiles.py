"""Conservative Metal tile culling for a single projected view.

Use the opacity support from Speedy-Splat (Hanson et al., CVPR 2025).
We check a lower bound on the quadratic over pixel centres in each tile,
then sort the survivors by the original full-precision tile/depth keys.
Nothing changes the stored Gaussians or the densification radii.
"""

from functools import lru_cache

# The pinned rasterizer ignores negative sigma and alpha below 1/255.
# For C=[[a,b],[b,c]], alpha exp(-d'Cd/2) >= 1/255 bounds the two
# squared half extents by 2 log(255 alpha) diag(inv(C)). Round out
# to the nearest pixel centre. Keep ill-conditioned footprints intact.
_BOUNDS = """
    const uint i = thread_position_in_grid.x;
    int2 r = int2(radii[2*i], radii[2*i+1]);
    if (r.x > 0 && r.y > 0) {
        float alpha = opacity[i];
        if (alpha < 0.00392155f) {
            r = int2(0);
        } else {
            float a = conics[3*i], b = conics[3*i+1], c = conics[3*i+2];
            float det = a*c - b*b;
            if (a > 0 && c > 0 && det > 0.0005f*a*c) {
                float bound = 2.0f * (log(max(1.0f,255.0f*alpha)) + 0.00002f);
                float2 extent = sqrt(bound * float2(c,a) / (det - 0.00002f*a*c));
                int2 box = int2(floor(min(extent,float2(r)) + 0.501f));
                r = min(r, max(int2(1),box));
            }
        }
    }
    result[2*i] = r.x;
    result[2*i+1] = r.y;
"""

# The minimum of a positive definite centred quadratic over a box
# lies at the centre or on a face towards the centre. On each such
# face the remaining coordinate has a one-dimensional clamped minimum.
# Shrink the diagonal a little to err on the side of keeping the tile.
_COVERAGE = """
    const uint i = thread_position_in_grid.x;
    uint t = uint(keys[i] >> 32);
    uint g = uint(splats[i]);
    uint w = uint(dims[0]);
    float side = float(dims[1]);
    float2 lo = float2(t%w, t/w)*side + 0.5f - float2(means[2*g],means[2*g+1]);
    float2 hi = lo + (side-1.0f);
    float2 nearest = clamp(float2(0.0f),lo,hi);
    float a = conics[3*g], b = conics[3*g+1], c = conics[3*g+2];
    float det = a*c - b*b;
    int keep = 1;
    if (a > 0 && c > 0 && det > 0.0005f*a*c) {
        a *= 0.99997f;
        c *= 0.99997f;
        float u = nearest.x, v = nearest.y;
        float y = clamp(-b*u/c,lo.y,hi.y);
        float x = clamp(-b*v/a,lo.x,hi.x);
        float lower = min(a*u*u + c*y*y + 2*b*u*y, a*x*x + c*v*v + 2*b*x*v);
        float bound = 2.0f * (log(max(1.0f,255.0f*opacity[g])) + 0.00005f);
        keep = !(lower > bound);
    }
    flags[i] = keep;
"""

# A scan preserves the original input order even for tied depth keys.
_PACK = """
    const uint i = thread_position_in_grid.x;
    if (flags[i]) {
        uint dst = uint(offsets[i])-1;
        out_keys[dst] = keys[i];
        out_flat[dst] = splats[i];
    }
"""


@lru_cache(maxsize=1)
def _kernels():
    import mlx.core as mx

    def kernel(name, inputs, outputs, source):
        return mx.fast.metal_kernel(
            name="studio_" + name,
            input_names=inputs.split(),
            output_names=outputs.split(),
            source=source,
        )

    return (
        kernel("ellipse_bounds", "radii conics opacity", "result", _BOUNDS),
        kernel("tile_coverage", "keys splats means conics opacity dims", "flags", _COVERAGE),
        kernel("pack_tiles", "keys splats offsets flags", "out_keys out_flat", _PACK),
    )


def _run(kernel, n, values, shape, *types):
    import mlx.core as mx

    return kernel(
        inputs=[mx.stop_gradient(v) for v in values],
        grid=(n, 1, 1),
        threadgroup=(256, 1, 1),
        output_shapes=[shape] * len(types),
        output_dtypes=list(types),
    )


def _eligible(xy, radii, conics, opacity, tile):
    import mlx.core as mx

    n = opacity.size
    return (
        n > 0
        and tile == 16
        and xy.shape == radii.shape == (1, 1, n, 2)
        and conics.shape == (1, 1, n, 3)
        and opacity.shape == (1, 1, n)
        and radii.dtype == mx.int32
        and xy.dtype == conics.dtype == opacity.dtype == mx.float32
        and mx.default_device() == mx.gpu
    )


def sorted_tiles(xy, projected, opacity, tile, grid):
    """Return sorted intersection IDs only. The forward and VJP use the same list."""
    import mlx.core as mx
    from gsplat_core import intersect_tile_forward

    radii = projected["radii"]
    conics = projected["conics"]
    prune = grid["I"] == 1 and _eligible(xy, radii, conics, opacity, tile)
    if prune:
        bounds, coverage, pack = _kernels()
        (radii,) = _run(
            bounds, opacity.size, (radii, conics, opacity), radii.shape, mx.int32
        )
    hits = intersect_tile_forward(
        dict(means2d=xy, radii=radii, depths=projected["depths"]),
        **grid,
        tile_size=tile,
        sort=not prune,
        segmented=False,
    )
    keys, ids = hits["isect_ids"], hits["flatten_ids"]
    count = keys.size
    if not prune or count == 0:
        return keys, ids

    dims = mx.array([grid["tile_width"], tile], dtype=mx.int32)
    (flags,) = _run(
        coverage, count, (keys, ids, xy, conics, opacity, dims), (count,), mx.int32
    )
    offsets = mx.cumsum(flags)
    kept = int(offsets[-1].item())
    if not kept:
        return keys[:0], ids[:0]
    if kept < count:
        keys, ids = _run(
            pack, count, (keys, ids, offsets, flags), (kept,), mx.int64, mx.int32
        )
    order = mx.argsort(keys)
    return mx.take(keys, order), mx.take(ids, order)
