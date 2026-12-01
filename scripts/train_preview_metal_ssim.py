"""Run the standard preview trainer with a Metal box filter for its SSIM loss."""
from functools import lru_cache
from pathlib import Path
import sys

import mlx.core as mx


@lru_cache(maxsize=16)
def make_axis_filter(window_size, vertical):
    kernel = mx.fast.metal_kernel(
        name=f"preview_box_{window_size}_{int(vertical)}",
        input_names=["img"],
        output_names=["out"],
        source="""
        uint i = thread_position_in_grid.x;
        int height = img_shape[1], width = img_shape[2], channels = img_shape[3];
        int stride = Vertical ? width * channels : channels;
        int length = Vertical ? height : width;
        int position = int(i / stride) % length;
        float sum = 0.0f;
        for (int offset = -Radius; offset <= Radius; ++offset) {
            if (position + offset >= 0 && position + offset < length) {
                sum += img[int(i) + offset * stride];
            }
        }
        out[i] = sum * (1.0f / float(2 * Radius + 1));
        """,
    )

    @mx.custom_function
    def apply(image):
        return kernel(
            inputs=[image],
            template=[("Vertical", vertical), ("Radius", window_size // 2)],
            grid=(image.size, 1, 1),
            threadgroup=(256, 1, 1),
            output_shapes=[image.shape],
            output_dtypes=[image.dtype],
        )[0]

    @apply.vjp
    def backward(primals, cotangent, output):
        # The transpose of this symmetric, zero-padded filter is the same filter.
        return apply(cotangent)

    return apply


def metal_box_average(image, window_size):
    if image.ndim != 4 or image.dtype != mx.float32 or window_size < 1 or window_size % 2 == 0:
        raise ValueError("Metal SSIM requires float32 NHWC images and a positive odd window size")
    horizontal = make_axis_filter(window_size, False)
    vertical = make_axis_filter(window_size, True)
    return vertical(horizontal(image))


if __name__ == "__main__":
    trainer_dir = Path(__file__).resolve().parents[1] / ".tools/gsplat-mlx/scripts/test"
    sys.path.insert(0, str(trainer_dir))
    import scanner_points_training_utils
    import train_360_points_multiview_3dgs_mlx as trainer

    scanner_points_training_utils.local_average = metal_box_average
    print("SSIM backend: Metal separable box filter", flush=True)
    trainer.main()
