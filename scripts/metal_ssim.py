"""Differentiable, zero-padded box-window SSIM for float32 NHWC images on Metal."""
from functools import lru_cache

import mlx.core as mx


# A group computes 32 consecutive channel values on eight adjacent scan lines.
# The horizontal results for neighboring rows are shared for the vertical pass.
_TILE = """
    constexpr int TileX = 32, TileY = 8, Window = 2 * Radius + 1;
    constexpr float invWindow = 1.0f / Window;
    int lane = thread_position_in_threadgroup.x;
    int row = thread_position_in_threadgroup.y;
    int col = thread_position_in_grid.x;
    int baseY = threadgroup_position_in_grid.y * TileY;
    int batch = thread_position_in_grid.z;
    int height = image_shape[1], width = image_shape[2], channels = image_shape[3];
    int stride = width * channels;
"""

_FORWARD = _TILE + """
    threadgroup float4 moments[TileY + 2 * Radius][TileX];
    threadgroup float cross[TileY + 2 * Radius][TileX];
    // Center the samples before computing variance. This avoids subtracting
    // nearly equal large moments on bright, featureless surfaces. Use zero
    // as the origin for images smaller than the window (mostly zero padding).
    int anchor = (batch * height + baseY) * stride + min(col, stride - 1);
    float px = width >= Window && height >= Window ? image[anchor] : 0;
    float py = width >= Window && height >= Window ? target[anchor] : 0;
    for (int r = row; r < TileY + 2 * Radius; r += TileY) {
        int sourceY = baseY + r - Radius;
        float4 sum = 0;
        float xy = 0;
        int center = (batch * height + sourceY) * stride + col;
        for (int k = -Radius; k <= Radius; ++k) {
            int c = col + k * channels;
            float x = -px, y = -py;
            if (col < stride && sourceY >= 0 && sourceY < height && c >= 0 && c < stride) {
                x += image[center + k * channels];
                y += target[center + k * channels];
            }
            sum += float4(x, y, x*x, y*y);
            xy += x*y;
        }
        moments[r][lane] = sum * invWindow;
        cross[r][lane] = xy * invWindow;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (col >= stride || baseY + row >= height) return;
    float4 mean = 0;
    float xy = 0;
    for (int k = 0; k < Window; ++k) {
        mean += moments[row + k][lane];
        xy += cross[row + k][lane];
    }
    mean *= invWindow;
    xy *= invWindow;
    float x = mean.x + px, y = mean.y + py;
    // SSIM = (a * b) / (c * d). Cache its partial derivatives with respect
    // to the two raw first moments, two second moments and cross moment.
    float a = 2 * x * y + 0.0001f;
    float b = 2 * (xy - mean.x * mean.y) + 0.0009f;
    float c = x*x + y*y + 0.0001f;
    float d = (mean.z - mean.x*mean.x) + (mean.w - mean.y*mean.y) + 0.0009f;
    float product = c * d, den = max(product, 1.0e-12f);
    float s = a * b / den;
    float dA = b / den, dB = a / den;
    float throughDen = product >= 1.0e-12f ? -s / den : 0;
    float dC = throughDen * d, dD = throughDen * c;
    int i = (batch * height + baseY + row) * stride + col;
    score[i] = s;
    dmeanX[i] = 2*(y*(dA-dB) + x*(dC-dD));
    dmeanY[i] = 2*(x*(dA-dB) + y*(dC-dD));
    dsecond[i] = dD;
    dcross[i] = 2*dB;
"""

_BACKWARD = _TILE + """
    threadgroup float3 partial[TileY + 2 * Radius][TileX];
    for (int r = row; r < TileY + 2 * Radius; r += TileY) {
        int sourceY = baseY + r - Radius;
        float3 sum = 0;
        if (col < stride && sourceY >= 0 && sourceY < height) {
            int center = (batch * height + sourceY) * stride + col;
            for (int k = -Radius; k <= Radius; ++k) {
                int c = col + k*channels;
                if (c >= 0 && c < stride) {
                    int i = center + k*channels;
                    sum += float3(dmean[i], dsecond[i], dcross[i]);
                }
            }
        }
        partial[r][lane] = sum * invWindow;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (col >= stride || baseY + row >= height) return;
    float3 grad = 0;
    for (int k = 0; k < Window; ++k) grad += partial[row+k][lane];
    int i = (batch * height + baseY + row) * stride + col;
    // The transpose of a symmetric zero-padded box average is itself.
    gradient[i] = upstream * invWindow * (grad.x + 2*image[i]*grad.y + target[i]*grad.z);
"""


@lru_cache(maxsize=16)
def _window(window):
    forward = mx.fast.metal_kernel(
        name="box_ssim_forward",
        input_names=["image", "target"],
        output_names=["score", "dmeanX", "dmeanY", "dsecond", "dcross"],
        source=_FORWARD,
    )
    backward = mx.fast.metal_kernel(
        name="box_ssim_backward",
        input_names=["image", "target", "upstream", "dmean", "dsecond", "dcross"],
        output_names=["gradient"],
        source=_BACKWARD,
    )

    def dispatch(kernel, tensors, outputs):
        image = tensors[0]
        batch, height, width, channels = image.shape
        # Dispatch whole groups so every lane participates in the barrier.
        grid = ((width * channels + 31) // 32 * 32, (height + 7) // 8 * 8, batch)
        return kernel(
            inputs=tensors, template=[("Radius", window // 2)],
            grid=grid, threadgroup=(32, 8, 1),
            output_shapes=[image.shape] * outputs, output_dtypes=[mx.float32] * outputs,
        )

    @mx.custom_function
    def compute(image, target):
        score, *coefficients = dispatch(forward, [image, target], 5)
        return mx.mean(score), *coefficients

    @compute.vjp
    def vjp(primals, cotangents, outputs):
        image, target = primals
        _, dmean_x, dmean_y, dsecond, dcross = outputs
        upstream = cotangents[0] / image.size
        # MLX only dispatches the gradients requested by the caller.
        dx, = dispatch(backward, [image, target, upstream, dmean_x, dsecond, dcross], 1)
        dy, = dispatch(backward, [target, image, upstream, dmean_y, dsecond, dcross], 1)
        return dx, dy

    return compute


def metal_ssim(image, target, window_size):
    if image.ndim != 4 or image.shape != target.shape or image.dtype != mx.float32 or target.dtype != mx.float32:
        raise ValueError("Metal SSIM needs matching float32 NHWC images")
    if image.size == 0:
        raise ValueError("Metal SSIM needs nonempty images")
    if window_size < 1 or window_size % 2 != 1 or window_size > 31:
        raise ValueError("Metal SSIM needs a positive odd window up to 31")
    if window_size == 1:
        return mx.mean((2 * image * target + 0.0001) / (image * image + target * target + 0.0001))
    return _window(window_size)(image, target)[0]
