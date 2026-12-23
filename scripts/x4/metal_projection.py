"""OpenCV-compatible X4 lens projection, one Metal dispatch for all headings and masks."""

from functools import lru_cache

import numpy as np


@lru_cache(maxsize=1)
def _kernel():
    import mlx.core as mx

    return mx.fast.metal_kernel(
        name="x4_project_lens",
        input_names=["photo", "moving", "xy", "fraction", "maskIndex"],
        output_names=["views", "masks"],
        source="""
            int i = thread_position_in_grid.x;
            int width = photo_shape[1];
            int x = xy[2*i], y = xy[2*i+1];
            int f = fraction[i];
            int dx = f & 31, dy = f >> 5;
            // INTER_LINEAR uses a 32x32 table. These integer weights sum to 1024.
            int3 total = int3(512);
            for (int v = 0; v < 2; ++v) {
                for (int u = 0; u < 2; ++u) {
                    int a = x + u, b = y + v;
                    if (a >= 0 && a < width && b >= 0 && b < width) {
                        int j = 3 * (b * width + a);
                        int w = (u ? dx : 32-dx) * (v ? dy : 32-dy);
                        total += int3(photo[j], photo[j+1], photo[j+2]) * w;
                    }
                }
            }
            views[i*3] = total.x >> 10;
            views[i*3+1] = total.y >> 10;
            views[i*3+2] = total.z >> 10;
            int m = maskIndex[i];
            masks[i] = m == -2 || (m >= 0 && moving[m] == 0) ? 255 : 0;
        """,
    )


def plan(maps, width):
    """Upload the two OpenCV fixed-point maps once for every frame of this lens."""
    import mlx.core as mx

    if not mx.metal.is_available() or mx.default_device() != mx.gpu:
        raise RuntimeError("MLX Metal is unavailable")
    xy, fractions, indices = [], [], []
    for (coords, frac), small, valid in maps.values():
        xy.append(coords)
        fractions.append(frac)
        x, y = small[..., 0].astype(np.int32), small[..., 1].astype(np.int32)
        inside = (x >= 0) & (x < 800) & (y >= 0) & (y < 800)
        # BORDER_CONSTANT is zero for missing mask samples. Outside the lens always exclude.
        indices.append(np.where(valid, np.where(inside, 800 * y + x, -2), -1).astype(np.int32))
    fixed = [mx.array(np.stack(group)) for group in (xy, fractions, indices)]
    shape = fixed[2].shape
    if fixed[0].shape != (*shape, 2) or fixed[1].shape != shape:
        raise ValueError("Inconsistent lens maps")
    compute = _kernel()

    def render(photo, moving):
        if (
            photo.shape != (width, width, 3)
            or moving.shape != (800, 800)
            or photo.dtype != np.uint8
            or moving.dtype != np.uint8
        ):
            raise ValueError("Expected a square uint8 BGR lens image and an 800px exclusion mask")
        views, masks = compute(
            inputs=[mx.array(photo), mx.array(moving), *fixed],
            grid=(fixed[2].size, 1, 1),
            threadgroup=(256, 1, 1),
            output_shapes=[(*shape, 3), shape],
            output_dtypes=[mx.uint8, mx.uint8],
        )
        mx.eval(views, masks)
        return np.asarray(views), np.asarray(masks)

    return render


def check(result, maps, photo, moving):
    import cv2

    views, masks = result
    for i, (mapping, small, valid) in enumerate(maps.values()):
        reference = cv2.remap(photo, *mapping, cv2.INTER_LINEAR)
        static = valid & (cv2.remap(moving, small, None, cv2.INTER_NEAREST) == 0)
        if not np.array_equal(views[i], reference) or not np.array_equal(masks[i], static * 255):
            raise ValueError("Metal projection failed the OpenCV pixel check")


def pipeline(times, load, render, store, maps, readers=3, writers=3):
    """Confine MLX execution to the caller. Bound concurrent JPEG reads and pending writes."""
    from collections import deque
    from concurrent.futures import ThreadPoolExecutor

    times = iter(times)
    with ThreadPoolExecutor(readers) as src, ThreadPoolExecutor(writers) as dst:
        pending, saving = deque(), deque()

        def schedule():
            n = next(times, None)
            if n is not None:
                pending.append((n, src.submit(load, n)))

        for _ in range(readers):
            schedule()
        first = True
        while pending:
            n, item = pending.popleft()
            schedule()
            if len(saving) >= writers:
                saving.popleft().result()
            inputs = item.result()
            result = render(*inputs)
            if first:
                check(result, maps, *inputs)
                first = False
            saving.append(dst.submit(store, n, result))
        for task in saving:
            task.result()
