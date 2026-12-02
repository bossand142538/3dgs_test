"""Replace eager target allocation in the pinned MLX trainer's entry point."""


def replace_target_loaders(source, expression):
    for name in ("cameras", "eval_cameras"):
        original = (
            f"[mx.array(load_target(camera.image_path, width, height)[None, ...], "
            f"dtype=mx.float32) for camera in {name}]"
        )
        if source.count(original) != 1:
            raise RuntimeError("The upstream trainer changed its target-loading implementation")
        source = source.replace(original, expression.format(cameras=name))
    return source
