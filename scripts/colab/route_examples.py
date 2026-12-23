"""Replay verified PLYs on named held-out cameras for a lossless visual comparison."""

from __future__ import annotations

import argparse
import math
import re
import tempfile
from pathlib import Path

from large_job import copy_checked, digest, put_json, read_json


def selected(quality, split, names):
    if quality["scene_sha256"] != split["scene_sha256"]:
        raise ValueError("Different scene signatures")
    if not names or len(set(names)) != len(names):
        raise ValueError("Expected unique test views")
    rows = {r["name"]: r for r in quality["evaluations"]}
    for name in names:
        if (
            not re.fullmatch(r"[ab]_(?:mid|left|right|up|down)/frame_[0-9]+\.jpg", name)
            or name not in split["scored"]
            or name not in split["withheld"]
            or name not in rows
            or rows[name]["capture"] not in split["holdout_capture_indices"]
            or rows[name]["capture"] != int(Path(name).stem.split("_")[-1])
        ):
            raise ValueError(f"Not a reserved X4 test camera: {name}")
    return [rows[name] for name in names]


def compare_metrics(psnr, ssim, row):
    if not math.isclose(psnr, row["final_psnr"], abs_tol=0.05) or not math.isclose(
        ssim, row["final_ssim"], abs_tol=0.001
    ):
        raise ValueError(f"Replayed PLY differs on {row['name']}")


def export(block, output, names, *, archive=None, scores=None):
    import torch
    from large_merge_qa import upload
    from PIL import Image
    from train import masked_ssim, pixels, render
    from train_data import load_scene
    from train_detail import EvaluationTargets

    out = block / "result"
    quality, split = [read_json(out / f"{key}.json") for key in ("quality", "split")]
    rows = selected(quality, split, names)
    size = quality["size"]
    data = block / "colmap"
    available = {v.image_name: v for v in load_scene(data, size, None)[0]}
    targets = EvaluationTargets(data, [available[n] for n in names], size)
    current = out / "scene.ply"
    identity = digest(current)
    if identity != read_json(block / "verified.json")["files"]["scene.ply"]["sha256"]:
        raise ValueError("The local PLY differs from the published model")
    report = {
        "scene_sha256": split["scene_sha256"],
        "size": size,
        "model_sha256": identity,
        "examples": [],
    }
    if (archive is None) != (scores is None):
        raise ValueError("Provide both a previous PLY and its paired evaluation")
    with tempfile.TemporaryDirectory() as tmp, torch.no_grad():
        temp = Path(tmp)
        candidates = [("cuda", current, rows)]
        if archive is not None:
            paired = read_json(scores)
            if not (
                paired["current_sha256"] == identity
                and paired["scene_sha256"] == split["scene_sha256"]
                and paired["size"] == size
                and paired["same_reserved_images"] is True
            ):
                raise ValueError("Unrelated paired evaluation")
            source = temp / "earlier.ply"
            import shutil

            shutil.copyfile(archive, source)
            if digest(source) != paired["archive_sha256"]:
                raise ValueError("Archived PLY digest mismatch")
            old = {v["name"]: v for v in paired["archive"]["evaluations"]}
            candidates.append(("archive", source, [old[n] for n in names]))
            report["archive_sha256"] = paired["archive_sha256"]

        def save(name, image):
            path = temp / name
            Image.fromarray(pixels(image)).save(path, format="PNG")
            copy_checked(path, output / name)
            return {"file": name, "sha256": digest(path)}

        for label, path, reference in candidates:
            params, degree = upload([path])
            for i, (name, expected) in enumerate(zip(names, reference, strict=True)):
                view = available[name]
                tag = Path(name).with_suffix("").as_posix().replace("/", "-")
                rgb, mask = targets.get(view)
                if (
                    abs(targets.fractions[name] - expected["valid_pixel_fraction"])
                    > 1e-7
                ):
                    raise ValueError("Different mask during replay")
                pred, _ = render(
                    params,
                    torch.from_numpy(view.matrix).cuda(),
                    torch.from_numpy(view.intrinsics).cuda(),
                    size,
                    size,
                    degree,
                )
                mse = ((pred - rgb).square() * mask).mean() / mask.mean()
                psnr = -10 * torch.log10(mse.clamp_min(1e-12)).item()
                ssim = masked_ssim(pred, rgb, mask).item()
                compare_metrics(psnr, ssim, expected)
                if label == "cuda":
                    report["examples"].append(
                        {
                            "name": name,
                            "capture": expected["capture"],
                            "reference": save(f"{tag}-reference.png", rgb * mask),
                            "valid_pixel_fraction": targets.fractions[name],
                        }
                    )
                report["examples"][i][label] = dict(
                    save(f"{tag}-{label}.png", pred), psnr=psnr, ssim=ssim
                )
            del params
        put_json(output / "examples.json", report)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--block", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--archive", type=Path)
    parser.add_argument("--scores", type=Path)
    parser.add_argument("--views", nargs="+", required=True)
    args = parser.parse_args()
    export(
        args.block, args.output, args.views, archive=args.archive, scores=args.scores
    )
    print("Replayed", len(args.views), "held-out cameras in", args.output)


if __name__ == "__main__":
    main()
