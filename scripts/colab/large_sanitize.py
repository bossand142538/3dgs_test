"""Keep saturated gsplat split opacities finite without changing float32 alpha."""

import torch

OPAQUE_LOGIT = 20.0


@torch.no_grad()
def finite_split_opacity_(opacities):
    # gsplat 1.5.3 revised_opacity takes logit(1 - sqrt(1 - sigmoid(parent))).
    # A float32 parent can saturate to 1, making both new child logits +infinity.
    if opacities.dtype != torch.float32:
        raise ValueError("Saturated opacity handling requires float32 logits")
    opacities.masked_fill_(torch.isposinf(opacities), OPAQUE_LOGIT)


@torch.no_grad()
def validate_for_export(splats, degree):
    n = len(splats["means"])
    shape = {k: list(p.shape) for k, p in splats.items()}
    expected = {
        "means": [n, 3],
        "scales": [n, 3],
        "quats": [n, 4],
        "opacities": [n],
        "sh0": [n, 1, 3],
    }
    if (
        not n
        or set(shape) != set(expected) | {"shN"}
        or any(shape[k] != v for k, v in expected.items())
    ):
        raise ValueError(f"Invalid Gaussian parameter shapes: {shape}")
    harmonics = shape["shN"]
    if (
        len(harmonics) != 3
        or harmonics[0] != n
        or harmonics[2] != 3
        or harmonics[1] < (degree + 1) ** 2 - 1
    ):
        raise ValueError(
            f"Invalid spherical harmonic shape for degree {degree}: {harmonics}"
        )
    opa = splats["opacities"]
    if any(t.dtype != torch.float32 or t.device != opa.device for t in splats.values()):
        raise ValueError("Expected float32 Gaussian parameters on one device")
    alpha = (
        torch.tensor([float("inf"), OPAQUE_LOGIT], dtype=opa.dtype, device=opa.device)
        .sigmoid()
        .tolist()
    )
    if alpha != [1.0, 1.0]:
        raise ValueError(f"Cannot preserve opaque endpoint on {opa.device}: {alpha}")
    invalid = {}
    positive = 0
    for name, p in splats.items():
        counts = torch.zeros(2, dtype=torch.int64, device=p.device)
        for part in p.split(32768):
            counts[0] += (~torch.isfinite(part)).sum()
            if name == "opacities":
                counts[1] += torch.isposinf(part).sum()
        total, accepted = counts.tolist()
        invalid[name] = total - accepted
        positive += accepted
    if any(invalid.values()):
        raise ValueError(
            f"Unexpected nonfinite Gaussian values: {invalid}; positive infinite opacity logits: {positive}. Kept checkpoint intact."
        )
    if positive:
        finite_split_opacity_(opa)
    return {
        "rows_before": n,
        "rows_after": n,
        "shapes": shape,
        "dtype": "float32",
        "positive_infinite_opacity_logits_replaced": positive,
        "unexpected_nonfinite_per_parameter": invalid,
        "replacement_logit": OPAQUE_LOGIT,
        "sigmoid_before": alpha[0],
        "sigmoid_after": alpha[1],
    }
