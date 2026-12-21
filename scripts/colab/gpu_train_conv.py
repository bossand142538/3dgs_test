"""Masked SSIM with separable zero-padded depthwise convolutions."""

from functools import lru_cache

import torch
import torch.nn.functional as F


@lru_cache(maxsize=16)
def box_weights(channels, dtype, device):
    horizontal = torch.ones((channels, 1, 1, 11), dtype=dtype, device=device)
    vertical = torch.ones((channels, 1, 11, 1), dtype=dtype, device=device)
    return horizontal, vertical


def masked_moments(pred, target, mask, half_size, nchw):
    valid = mask.bool()
    fixed = pred.detach()
    x = torch.where(valid, pred, fixed).permute(0, 3, 1, 2)
    y = torch.where(valid, target, fixed).permute(0, 3, 1, 2)
    if nchw:
        x, y = x.contiguous(), y.contiguous()
    if half_size:
        x, y = F.avg_pool2d(x, 2), F.avg_pool2d(y, 2)
    return torch.cat([x, y, x.square(), y.square(), x * y], dim=1)


def score_moments(moments, valid_fraction):
    mx, my, xx, yy, xy = moments.chunk(5, dim=1)
    a = 2 * mx * my + 0.0001
    b = 2 * (xy - mx * my) + 0.0009
    c = mx.square() + my.square() + 0.0001
    d = xx - mx.square() + yy - my.square() + 0.0009
    # Retain the old reduction order. A one-pixel mask magnifies even a
    # one-ULP change in the image mean by the full number of pixels.
    field = a * b / (c * d).clamp_min(1e-12)
    score = field.contiguous(memory_format=torch.channels_last).mean()
    return 1 - (1 - score) / valid_fraction.clamp_min(1e-8)


def masked_ssim_reference(pred, target, mask, half_size=False):
    """Reference zero-padded box SSIM. Pool and differentiate contiguous NCHW inputs."""
    moments = masked_moments(pred, target, mask, half_size, nchw=True)
    moments = F.avg_pool2d(moments, (1, 11), stride=1, padding=(0, 5))
    moments = F.avg_pool2d(moments, (11, 1), stride=1, padding=(5, 0))
    return score_moments(moments, mask.mean())


def masked_ssim_conv(pred, target, mask, half_size=False):
    """Depthwise box SSIM with the caller's cuDNN precision settings.

    The training benchmark checks loss and gradients on the current device.
    This function does not change cuDNN or TF32 flags.
    """
    moments = masked_moments(pred, target, mask, half_size, nchw=False)
    channels = moments.shape[1]
    horizontal, vertical = box_weights(channels, moments.dtype, moments.device)
    # Pooling sums the 11 values and then divides, including zero padding.
    # Multiplying each value by a rounded 1/11 first perturbs local variances.
    moments = F.conv2d(moments, horizontal, padding=(0, 5), groups=channels) / 11
    moments = F.conv2d(moments, vertical, padding=(5, 0), groups=channels) / 11
    return score_moments(moments, mask.mean())
