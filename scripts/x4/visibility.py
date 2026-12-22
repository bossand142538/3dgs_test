"""Integrate per-pixel observations over each splat's true visible footprint."""


def integrator(model, size):
    """The adjoint of the colour channel gives alpha times transmittance."""
    import mlx.core as mx
    from refine_room import render

    n = model.means.shape[1]
    proxy = mx.zeros((1, 1, n, 2))
    channels = mx.zeros((1, 1, n, 3))

    def objective(weights, observations, pose, intrinsic):
        image, _ = render(model, pose, intrinsic, *size, proxy, attributes=weights)
        return mx.sum(image * observations)

    gradient = mx.grad(objective)

    def integrate(pose, k, values):
        if values.shape != (size[1], size[0], 3):
            raise ValueError("Observation channels must match the render grid")
        return gradient(
            channels,
            mx.array(values[None], mx.float32),
            mx.array(pose[None, None], mx.float32),
            mx.array(k[None, None], mx.float32),
        )[0, 0]

    return integrate
