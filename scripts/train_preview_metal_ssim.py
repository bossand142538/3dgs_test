"""Run the standard preview trainer with the fused GPU SSIM loss."""
from functools import lru_cache
from pathlib import Path
import inspect
import sys

import mlx.core as mx
from metal_ssim import metal_ssim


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


class PreviewTargets:
    """Decode RGB targets on demand so large frame budgets fit unified memory."""

    def __init__(self, cameras, width, height):
        from scanner_dataset_utils import load_target

        self.cameras = cameras
        # Keep small datasets resident and bound larger datasets to 384 MiB.
        capacity = max(1, (384 * 1024**2) // (width * height * 12))

        @lru_cache(maxsize=capacity)
        def load(index):
            pixels = load_target(cameras[index].image_path, width, height)
            return mx.array(pixels[None, ...], dtype=mx.float32)

        self.load = load

    def __len__(self):
        return len(self.cameras)

    def __getitem__(self, index):
        return self.load(index)


if __name__ == "__main__":
    trainer_dir = Path(__file__).resolve().parents[1] / ".tools/gsplat-mlx/scripts/test"
    sys.path.insert(0, str(trainer_dir))
    import scanner_points_training_utils
    import train_360_points_multiview_3dgs_mlx as trainer

    # Unusually large windows use the original separable implementation; the
    # fused kernel stores its vertical halo in limited threadgroup memory.
    scanner_points_training_utils.local_average = metal_box_average
    standard_ssim = trainer.ssim_index
    trainer.ssim_index = lambda x, y, w: metal_ssim(x, y, w) if w <= 31 else standard_ssim(x, y, w)
    print("SSIM backend: fused Metal box-window SSIM", flush=True)
    from trainer_targets import replace_target_loaders
    source = replace_target_loaders(inspect.getsource(trainer.main), "PreviewTargets({cameras}, width, height)")
    scope = dict(vars(trainer), PreviewTargets=PreviewTargets)
    from live_preview import add_live_preview
    source = add_live_preview(source, scope)
    exec(compile(source, trainer.__file__, "exec"), scope)
    scope["main"]()
