"""Use training-only stereo to constrain geometry as detail splats are added."""

import numpy as np


class TrainingDepth:
    """Keep stereo at its original resolution and sample only active raster tiles."""

    def __init__(self, data, cameras, split, size, sky=None):
        from x4.refine_x4 import training_evidence

        self.size = size
        self.maps = {}
        self.sky = {}
        if sky is not None:
            from x4.sky_guard import load

            self.sky, self.minimum = load(sky, split)

        def remember(name, depth):
            self.maps[name] = depth

        views = {c.image_name: c for c in cameras}
        evidence = training_evidence(views, split, data, size, on_depth=remember)
        if len({row["capture"] for row in evidence["maps"]}) < 3:
            self.maps.clear()
        if not self.sky.keys() <= views.keys():
            raise ValueError("Sky constraint on an unknown view")

    def prior(self, camera, active):
        import mlx.core as mx

        depth = self.maps.get(camera.image_name)
        sky = self.sky.get(camera.image_name)
        if depth is None and sky is None:
            return None
        if sky is None:
            return mx.array(sample_prior(depth, self.size, active))
        visible = mx.array(sample_prior(sky, self.size, active), mx.bool_)
        prior = (
            mx.array(sample_prior(depth, self.size, active))
            if depth is not None
            else mx.zeros(visible.shape, mx.float32)
        )
        return prior, visible, self.minimum


def sample_prior(depth, size, active):
    """Map pixel centres in cropped render space to the corresponding depth samples."""
    x, y, right, bottom = active
    width, height = size
    u = ((np.arange(x, right, 3) + 0.5) * depth.shape[1] / width).astype(int)
    v = ((np.arange(y, bottom, 3) + 0.5) * depth.shape[0] / height).astype(int)
    return depth[v[:, None], u][None]


def stereo_loss(render, rgba, prior):
    """Limit pressure from sparse and inconsistent ranges and ignore all masked pixels."""
    import mlx.core as mx

    if prior is None:
        return 0.0
    image = render["inverse"]
    _, h, w = image.shape
    if min(h, w) <= 3:
        # A singleton strided dimension can broadcast its adjoint in MLX.
        rows = mx.take(image, mx.arange(0, h, 3), axis=1)
        inverse = mx.take(rows, mx.arange(0, w, 3), axis=2)
    else:
        inverse = image[:, ::3, ::3]
    allowed = rgba[:, ::3, ::3, 3] > 0.5
    free_space = 0.0
    if isinstance(prior, tuple):
        from x4.sky_guard import penalty as free_space_loss

        prior, sky, limit = prior
        free_space = 0.014 * free_space_loss(inverse, sky & allowed & (prior <= 0), limit)
    valid = (prior > 0) & allowed
    # For well-observed surfaces, positive residuals indicate a floating
    # foreground. A smooth tail retains a gradient but limits influence on
    # unreliable stereo boundaries. Near zero it behaves like a squared error.
    residual = mx.log(mx.maximum(inverse * prior, 1e-4))
    penalty = 0.30 * mx.log1p(mx.square(residual / 0.30))
    weight = mx.where(residual < -0.1, 1.3, 1.0)
    error = mx.sum(penalty * weight * valid)
    return free_space + 0.045 * error / mx.maximum(mx.sum(valid), 0.025 * prior.size)


def use_stereo(source):
    """Extend just the training objective. Validation is always purely photometric."""
    hooks = (
        (
            "        target, viewmats, ks, active = training_batch(cameras, targets, batch_ids)",
            "        target, viewmats, ks, active = training_batch(cameras, targets, batch_ids)\n"
            "        prior = depth.prior(cameras[batch_ids[0]], active)",
        ),
        (
            "                active_sh_degree, active,",
            "                active_sh_degree, active, prior is not None,",
        ),
        (
            '            radii.append(render["radii"])',
            "            losses[-1] = losses[-1] + stereo_loss(render, target, prior)\n"
            '            radii.append(render["radii"])',
        ),
    )
    for before, after in hooks:
        if source.count(before) != 1:
            raise RuntimeError("The stereo loss does not match the training loop")
        source = source.replace(before, after)
    return source
