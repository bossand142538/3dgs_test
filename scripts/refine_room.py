"""Fine-tune the full-scene MLX checkpoint with registered RGB and stereo depth."""

import argparse
from dataclasses import dataclass
import json
from pathlib import Path
import sys
from time import perf_counter

import cv2
import mlx.core as mx
from mlx.optimizers import Adam
import numpy as np
from PIL import Image, ImageDraw

from metal_ssim import metal_ssim
from room_pipeline import ROOM, publish
from room_depth import SIZE as DEPTH_SIZE

GSPLAT = Path(__file__).resolve().parents[1] / ".tools/gsplat-mlx/scripts/test"
sys.path.insert(0, str(GSPLAT))
from colmap_360_dataset import load_colmap_scene  # noqa: E402
from gsplat_core import (  # noqa: E402
    intersect_offset_forward, intersect_tile_forward, projection_ewa_3dgs_fused_forward,
    rasterize_to_pixels_3dgs_forward,
)
from scanner_points_training_utils import (  # noqa: E402
    ScannerPointsSHModel, camera_batch_arrays, image_to_u8, normalize_quats,
    save_model_parameters_npz, sh_colors_for_camera,
)

WORK = Path("work/room")
FULL = (1920, 1080)
BASE = Path("work/1080p/training/trained_model_params.npz")
FIELDS = ("means", "quats", "log_scales", "features_dc", "features_rest", "opacity_logits")
FILE_FIELDS = ("means", "quats_wxyz", "log_scales", "features_dc", "features_rest", "opacity_logits")


def render(model, view, intrinsic, width, height, proxy, with_depth=False, sh_degree=3, *,
           with_alpha=False, probe=None, attributes=None):
    from x4.active_region import FAR_CLIP
    tile = 16
    tiles_w, tiles_h = (width + tile - 1) // tile, (height + tile - 1) // tile
    pr = projection_ewa_3dgs_fused_forward(
        {"means": model.means, "quats": model.normalized_quats, "scales": model.scales,
         "viewmats": view, "Ks": intrinsic, "viewspace_points": proxy},
        width, height, eps2d=0.3, near_plane=0.01, far_plane=FAR_CLIP,
    )
    hits = intersect_tile_forward(
        {"means2d": pr["means2d"], "radii": pr["radii"], "depths": pr["depths"]},
        I=1, tile_size=tile, tile_width=tiles_w, tile_height=tiles_h, sort=True, segmented=False,
    )
    ids = mx.stop_gradient(hits["flatten_ids"])
    offsets = mx.stop_gradient(intersect_offset_forward(hits["isect_ids"], I=1, tile_width=tiles_w, tile_height=tiles_h))
    colors = sh_colors_for_camera(model, view, sh_degree) if attributes is None else attributes
    bg = [0.025]*3 if attributes is None else [0.0]*3
    if probe is not None:
        if with_depth or with_alpha or probe.shape != colors.shape[:-1]:
            raise ValueError("Visibility probes need one scalar per splat and a free channel")
        colors = mx.concatenate([colors, probe[..., None]], axis=-1)
        bg.append(0.0)
    elif with_depth:
        # Composite inverse depth in a fourth channel in the same raster pass.
        inverse_depth = 1 / mx.maximum(pr["depths"], 0.25)
        colors = mx.concatenate([colors, inverse_depth[..., None]], axis=-1)
        bg.append(0.0)
    result = rasterize_to_pixels_3dgs_forward(
        {"means2d": pr["means2d"], "conics": pr["conics"], "colors": colors,
         "opacities": model.opacities[:, None], "backgrounds": mx.array([bg]),
         "tile_offsets": offsets, "flatten_ids": ids},
        image_width=width, image_height=height, tile_size=tile,
    )
    shaded = result["render_colors"]
    if probe is not None:
        return shaded[..., :3], shaded[..., 3]
    if not with_depth:
        return shaded, None
    alpha = result["render_alphas"][..., 0]
    normalized = shaded[..., 3] / mx.maximum(alpha, 1e-3)
    if with_alpha:
        return shaded[..., :3], normalized, alpha
    return shaded[..., :3], normalized


def model_from(arrays):
    return ScannerPointsSHModel.from_arrays(*[mx.array(value, dtype=mx.float32) for value in arrays])


def find_floaters(arrays, depth_info):
    xyz, _, scales, _, _, logit = arrays
    points = xyz[0]
    large_scale = np.exp(scales[0]).max(axis=1)
    opacity = 1 / (1 + np.exp(-np.clip(logit[0].reshape(-1), -30, 30)))
    focus = np.array(json.loads((ROOM.parent.parent / "scene.json").read_text())["focus"])
    seen = np.zeros(len(points), dtype=np.uint16)
    in_front = np.zeros_like(seen)
    supported = np.zeros_like(seen)
    view_bins = np.zeros(len(points), dtype=np.uint8)
    w, h = DEPTH_SIZE
    kernel = np.ones((3, 3), np.uint8)
    for index, row in enumerate(depth_info["maps"], start=1):
        source = WORK / "depth" / Path(row["view"]).with_suffix(".npz")
        with np.load(source) as data:
            d, K = data["depth"], data["K"]
            R, t = data["rotation"], data["translation"]
        center = -R.T @ t
        offset = center - focus
        azimuth = np.arctan2(offset[2], offset[0])
        sector = int((azimuth + np.pi) / (2 * np.pi) * 8) % 8
        cam = points @ R.T + t
        z = cam[:, 2]
        xy = (cam @ K.T)[:, :2] / np.maximum(z, 1e-5)[:, None]
        x, y = np.rint(xy).astype(np.int32).T
        eligible = (z > 0.3) & (x > 0) & (x < w - 1) & (y > 0) & (y < h - 1)
        minimum = cv2.erode(d, kernel)
        maximum = cv2.dilate(d, kernel)
        ix, iy = np.clip(x, 0, w - 1), np.clip(y, 0, h - 1)
        lo, hi = minimum[iy, ix], maximum[iy, ix]
        stable = eligible & (lo > 0) & (hi - lo < np.maximum(0.08, lo * 0.055))
        margin = np.maximum(0.13, lo * 0.064) + 1.8 * large_scale
        front = stable & (z < lo - margin)
        supported += stable & (abs(z - d[iy, ix]) < np.maximum(0.13, lo * 0.065))
        in_front += front
        seen += stable
        view_bins[front] |= np.uint8(1 << sector)
        if index % 10 == 0:
            publish("refine", "running", "กำลังตรวจว่า splats ลอยอยู่หน้าผิวจริงจากหลายทิศหรือไม่",
                    current=index, total=len(depth_info["maps"]))
    directions = np.unpackbits(view_bins[:, None], axis=1).sum(axis=1)
    enough = (in_front >= 5) & (directions >= 2) & (in_front >= seen * 0.65) & (supported <= 1)
    strong = (in_front >= 10) & (directions >= 2) & (in_front >= seen * 0.85) & (supported == 0)
    remove = (enough & (opacity < 0.65)) | strong
    if np.mean(remove) > 0.12:
        raise RuntimeError("Depth filtering would remove more than 12% of the whole scene")
    print(f"Filtered {int(remove.sum()):,} of {len(remove):,} splats that occupied repeatedly observed free space", flush=True)
    return remove


@dataclass
class Target:
    name: str
    view: mx.array
    intrinsic: mx.array
    rgb: mx.array
    inverse_depth: mx.array | None
    valid: mx.array | None
    surface: tuple | None = None
    open_sky: tuple | None = None


def read_targets(cameras, size, depth_dir, depth_names=(), *, rgba_frames=None, distribution=False):
    w, h = size
    targets = []
    for i, camera in enumerate(cameras):
        view, intrinsic = camera_batch_arrays([camera], [0])
        if rgba_frames is not None:
            rgb = rgba_frames[i]
        else:
            photo = cv2.imread(str(camera.image_path))
            if photo is None:
                raise FileNotFoundError(camera.image_path)
            rgb = cv2.cvtColor(cv2.resize(photo, (w, h), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB)
        inv, valid, surface = None, None, None
        if camera.image_name in depth_names:
            with np.load(depth_dir / Path(camera.image_name).with_suffix(".npz")) as pixels:
                method = cv2.INTER_NEAREST_EXACT if rgba_frames is not None else cv2.INTER_NEAREST
                raw = pixels["depth"]
                if distribution and rgba_frames is not None:
                    from x4.distribution_loss import supported_ranges

                    surface = supported_ranges(raw, rgb[:, :, 3])
                depth = cv2.resize(raw, (w, h), interpolation=method)[::3, ::3]
            if rgba_frames is not None:
                depth[rgb[::3, ::3, 3] == 0] = 0
            valid = mx.array((depth > 0)[None])
            inv = mx.array((1 / np.maximum(depth, 0.1))[None])
        targets.append(Target(camera.image_name, view, intrinsic, mx.array(rgb[None]), inv, valid, surface))
    return targets


def depth_penalty(log_ratio, coverage_weight=0.0):
    """Robust inverse-depth loss with an optional guard against exposing far surfaces."""
    error = mx.clip(mx.sqrt(log_ratio * log_ratio + 0.0004) - 0.02, 0, 0.40)
    if coverage_weight:
        # A far surface has a negative log inverse-depth residual. Ramp up
        # outside the noise band, saturating at large mismatches/occlusions.
        far = mx.clip(-log_ratio - .06, 0, .44)
        error = error + coverage_weight * (mx.sqrt(far * far + .0025) - .05)
    return error


def training_loss(params, target, width, height, proxy, depth_weight, sh_degree=3, *, coverage_weight=0.0, distribution_weight=0.0):
    model = ScannerPointsSHModel.from_arrays(*params)
    with_depth = target.valid is not None or target.open_sky is not None
    color, inverse = render(model, target.view, target.intrinsic, width, height, proxy, with_depth, sh_degree)
    rgb = target.rgb.astype(mx.float32) / 255
    if rgb.shape[-1] == 4:
        from x4.train_x4 import masked_loss
        loss = masked_loss(color, rgb, 0.2, 11)["loss"]
    else:
        l1 = mx.mean(mx.abs(color - rgb))
        loss = 0.88 * l1 + 0.12 * (1 - metal_ssim(color, rgb, 7))
    if target.open_sky is not None:
        from x4.sky_guard import penalty

        sky, limit = target.open_sky
        use = sky & (rgb[:, ::3, ::3, 3] > 0.5)
        if target.valid is not None:
            use = use & ~target.valid
        loss = loss + 0.014 * penalty(inverse[:, ::3, ::3], use, limit)
    if target.valid is not None:
        log_ratio = mx.log(mx.maximum(inverse[:, ::3, ::3], 1e-3)) - mx.log(target.inverse_depth)
        # Clipped Huber-like robust penalty keeps the photometric objective
        # dominant where stereo is uncertain, e.g. around specular casters.
        error = depth_penalty(log_ratio, coverage_weight)
        loss = loss + depth_weight * mx.sum(error * target.valid) / mx.maximum(mx.sum(target.valid), 1)
    if distribution_weight and target.surface is not None:
        from x4.distribution_loss import distribution_loss

        loss = loss + distribution_weight * distribution_loss(
            model, target.view, target.intrinsic, (width, height), proxy, target.surface
        )
    return loss


def train(model, cameras, holdout, depth_info, phases, gallery, comparison_target, original_render):
    loss_grad = mx.value_and_grad(training_loss)
    rng = np.random.default_rng(42)
    rates = (0.000023, 0.00048, 0.0009, 0.00092, 0.000045, 0.006)
    optimizers = [Adam(learning_rate=rate) for rate in rates]
    proxy = mx.zeros((1, 1, model.means.shape[1], 2))
    depth_names = {row["view"] for row in depth_info["maps"]}
    train_cameras = [camera for camera in cameras if camera.image_name not in holdout]
    total = sum(count for _, count in phases)
    step = 0
    for size, count in phases:
        if not count:
            continue
        width, height = size
        scene = load_colmap_scene(WORK / "colmap", factor=1, width=width, height=height,
                                  normalize_world_space=False)
        names = {camera.image_name for camera in train_cameras}
        targets = read_targets([camera for camera in scene.cameras if camera.image_name in names],
                               size, WORK / "depth", depth_names)
        print(f"Training on {len(targets)} views at {width}x{height}, {count} steps", flush=True)
        order = rng.permutation(len(targets))
        for index in range(count):
            slot = index % len(targets)
            if not slot and index:
                order = rng.permutation(len(targets))
            target = targets[order[slot]]
            step += 1
            params = tuple(getattr(model, key) for key in FIELDS)
            value, grads = loss_grad(params, target, width, height, proxy, 0.09 if size == FULL else 0.13)
            for optimizer, rate, field, derivative in zip(optimizers, rates, FIELDS, grads, strict=True):
                optimizer.learning_rate = rate * 0.24 ** ((step - 1) / max(total - 1, 1))
                optimizer.update(model, {field: derivative})
            model.quats = normalize_quats(model.quats)
            mx.eval(value, *model.trainable_parameters().values())
            if step == 1 or step % 25 == 0 or step == total:
                loss = value.item()
                if not np.isfinite(loss):
                    raise RuntimeError(f"Nonfinite loss at {step}")
                print(f"step={step:04d}/{total} loss={loss:.6f} depth={'yes' if target.valid is not None else 'no'}", flush=True)
                if step % 150 == 0 or step == total:
                    compared = capture(model, comparison_target, (960, 540))[0]
                    source = np.asarray(comparison_target.rgb)[0]
                    gallery.append(panel(f"compare-{step:04d}.webp", source, original_render,
                                         compared, f"เทรน {step:,} รอบ"))
                publish("refine", "running", "กำลังปรับฉากเต็มจากเฟรมจริง โดยใช้ความลึกในบริเวณที่ยืนยันได้",
                        current=step, total=total, images=gallery,
                        metrics={"ความละเอียดที่ใช้": f"{width} × {height}", "Loss เฟรมล่าสุด": f"{loss:.5f}",
                                 "Splats": model.means.shape[1]})
        del targets
    return total


def capture(model, target, size, with_depth=False):
    proxy = mx.zeros((1, 1, model.means.shape[1], 2))
    rgb, inv = render(model, target.view, target.intrinsic, *size, proxy, with_depth)
    return np.asarray(rgb)[0], np.asarray(inv)[0] if inv is not None else None


def panel(name, target, before, after, label):
    width, height = 414, 233
    page = Image.new("RGB", (3 * width + 24, height + 32), "#202822")
    draw = ImageDraw.Draw(page)
    for index, (img, caption) in enumerate(zip([target, image_to_u8(before), image_to_u8(after)],
              ["Captured frame", "Original 1080p scene", "Depth-refined scene"], strict=True)):
        x = 6 + index * (width + 4)
        page.paste(Image.fromarray(img).resize((width, height), Image.Resampling.LANCZOS), (x, 25))
        draw.text((x, 6), caption, fill="#e9f1e9")
    page.save(ROOM / name, quality=92)
    return {"path": name, "label": label}


def depth_comparison(index, target, old_inverse, new_inverse):
    prior = np.asarray(target.inverse_depth)[0]
    valid = np.asarray(target.valid)[0]
    photo = np.asarray(target.rgb)[0, ::3, ::3].astype(np.float32)

    def overlay(inverse):
        measured = prior / np.maximum(inverse[::3, ::3], 1e-3)
        outline = valid & (measured < 0.8)
        render = np.where(valid[..., None], photo * 0.70, photo * 0.32)
        render[outline] = render[outline] * 0.34 + np.array([249, 86, 61]) * 0.66
        return np.uint8(render), outline.sum() / valid.sum()

    before, proportion_before = overlay(old_inverse)
    after, proportion_after = overlay(new_inverse)
    name = f"depth-audit-{index:02d}.webp"
    page = Image.new("RGB", (1280, 394), "#202822")
    draw = ImageDraw.Draw(page)
    for x, values, note in ((0, before, f"Original 1080p  ·  {proportion_before:.1%}"),
                            (640, after, f"Depth-refined  ·  {proportion_after:.1%}")):
        page.paste(Image.fromarray(values), (x, 25))
        draw.text((x + 9, 6), note, fill="#e9f1e9")
    page.save(ROOM / name, quality=91)
    return {"path": name, "label": f"{target.name} · สีแดงคือระยะในโมเดลใกล้เกิน 20% เทียบกับ stereo depth"}


def evaluate(original, model, cameras, holdout, depth_info, gallery):
    samples = [camera for camera in cameras if camera.image_name in holdout]
    targets = read_targets(samples, FULL, WORK / "depth/audit", set(depth_info["audit"]))
    rows = []
    for index, target in enumerate(targets):
        depth = target.valid is not None
        before, inv0 = capture(original, target, FULL, depth)
        after, inv1 = capture(model, target, FULL, depth)
        photo = np.asarray(target.rgb)[0]
        reference = photo.astype(np.float32) / 255

        def metric(prediction, reference=reference):
            return float(-10 * np.log10(np.mean(np.square(reference - prediction))))

        pair = {"image": target.name, "initialPsnr": metric(before), "finalPsnr": metric(after)}
        if depth:
            expected = np.asarray(target.inverse_depth)[0]
            mask = np.asarray(target.valid)[0]
            for prefix, inverse in [("initial", inv0), ("final", inv1)]:
                ratio = expected[mask] / np.maximum(inverse[::3, ::3][mask], 1e-3)
                pair[f"{prefix}MedianDepthError"] = float(np.median(abs(ratio - 1)))
                pair[f"{prefix}FarTooNear"] = float(np.mean(ratio < 0.80))
            if index in (1, 6, 8):
                gallery.append(depth_comparison(index, target, inv0, inv1))
        rows.append(pair)
        if index in (1, 3, 6, 8):
            gallery.append(panel(f"eval-{index:02d}.webp", photo, before, after,
                                 f"เฟรมทดสอบ {target.name} · เทียบที่มุมเดียวกัน"))
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--quick-steps", type=int, default=425)
    parser.add_argument("--full-steps", type=int, default=725)
    args = parser.parse_args()
    if min(args.quick_steps, args.full_steps) < 0 or args.quick_steps + args.full_steps <= 0:
        raise ValueError("At least one training step is required")
    start = perf_counter()
    mx.set_default_device(mx.gpu)
    mx.set_cache_limit(2 * 1024**3)
    cv2.setNumThreads(4)
    registration = json.loads((WORK / "registration.json").read_text())
    depth_info = json.loads((WORK / "depth/summary.json").read_text())
    holdout = set(registration["holdout"])
    with np.load(BASE) as data:
        arrays = [data[key] for key in FILE_FIELDS]
    publish("refine", "running", "กำลังวัดว่า splats ลอยอยู่หน้าพื้นผิวจากมุมที่ความลึกเชื่อถือได้")
    removed = find_floaters(arrays, depth_info)
    original = model_from(arrays)
    model = model_from([value[:, ~removed] for value in arrays])
    scene = load_colmap_scene(WORK / "colmap", factor=1, width=FULL[0], height=FULL[1],
                              normalize_world_space=False)
    preview_scene = load_colmap_scene(WORK / "colmap", factor=1, width=960, height=540,
                                      normalize_world_space=False)
    camera = next(camera for camera in preview_scene.cameras if camera.image_name == "frame_00091.jpg")
    target = read_targets([camera], (960, 540), WORK / "depth")[0]
    before = capture(original, target, (960, 540))[0]
    after = capture(model, target, (960, 540))[0]
    gallery = [panel("filter.webp", np.asarray(target.rgb)[0], before, after, "หลังคัดจุดลอยจากหลายมุม ก่อนเทรนเพิ่ม")]
    phases = [((1280, 720), args.quick_steps), (FULL, args.full_steps)]
    total = train(model, scene.cameras, holdout, depth_info, phases, gallery, target, before)
    publish("refine", "running", "กำลังเรนเดอร์เฟรมประเมิน 1080p เพื่อเทียบกับฉากเดิม",
            current=total, total=total, images=gallery)
    rows = evaluate(original, model, scene.cameras, holdout, depth_info, gallery)
    summary = {
        "normalize_world_space": False, "width": FULL[0], "height": FULL[1], "steps": total,
        "trainingPhases": [{"width": size[0], "height": size[1], "steps": n} for size, n in phases],
        "sourceSplats": len(removed), "prunedSplats": int(removed.sum()), "splats": int((~removed).sum()),
        "addedFrames": registration["registeredAdded"], "trainingFrames": len(scene.cameras) - len(holdout),
        "depthMaps": depth_info["count"], "auditDepthMaps": len(depth_info["audit"]), "eval": rows,
        "elapsedSeconds": perf_counter() - start,
    }
    out = WORK / "training"
    out.mkdir(exist_ok=True)
    save_model_parameters_npz(out / "trained_model_params.npz", model, "sh", 3, 3, summary)
    (out / "training_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary), flush=True)
    publish("refine", "done", "ปรับฉากเต็มจากสีในเฟรมจริงและความลึกที่ยืนยันข้ามมุมเสร็จแล้ว",
            current=total, total=total, images=gallery,
            metrics={"จุดลอยที่คัดออก": int(removed.sum()), "เฟรมที่ใช้เทรน": summary["trainingFrames"],
                     "เฟรมที่ใช้ประเมิน": len(rows)})


if __name__ == "__main__":
    try:
        main()
    except Exception as error:
        publish("refine", "error", str(error))
        raise
