"""Publish one consistent camera view while the Studio trainer is running."""
import os


def add_live_preview(source, scope):
    if not os.environ.get("SPLAT_STUDIO_PREVIEW"):
        return source
    from PIL import Image
    from live_scene import training_snapshot

    def publish(model, camera, width, height, tile_size, degree, folder, step):
        training_snapshot(model, "train" if folder.name == "training" else "detail", step)
        mx = scope["mx"]
        views, intrinsics = scope["camera_batch_arrays"]([camera], [0])
        points = mx.zeros((1, 1, model.means.shape[1], 2), dtype=mx.float32)
        result = scope["render_sh_model"](model, points, views, intrinsics, width, height, tile_size, degree)
        image = Image.fromarray(scope["image_to_u8"](scope["np"].asarray(result["render_colors"][0])))
        image.thumbnail((720, 480))
        temp = folder / "preview.tmp"
        image.save(temp, format="JPEG", quality=82)
        temp.replace(folder / f"preview-{step:06d}.jpg")

    marker = '        strategy.after_optimizer_step(step, model, optimizers, "sh")'
    if source.count(marker) != 1:
        raise RuntimeError("Studio preview requires the trainer's optimizer step")
    scope["publish_preview"] = publish
    return source.replace(marker, marker + """
        if step == 1 or step % 100 == 0 or step == args.steps:
            publish_preview(model, cameras[0], width, height, args.tile_size, active_sh_degree, args.out_dir, step)
""")
