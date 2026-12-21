"""Run the 008 paired quality control in the same Colab GPU runtime as the long X4 job."""

import argparse
import math
import subprocess
import sys
import tempfile
import zipfile
from pathlib import Path

from large_job import (
    copy_checked,
    digest,
    model_report,
    publish_tree,
    put_json,
    read_json,
)

HERE = Path(__file__).resolve().parent
SOURCE = "VID_20250902_181252_00_008.insv"
PACK_SHA = "f17d53a0b701419624c49f2dbce1d078619cf54e18c3d661a36d725481168701"
METRICS = ("final_psnr", "final_ssim")


def paired(old, new):
    left = {v["name"]: v for v in old["evaluations"]}
    right = {v["name"]: v for v in new["evaluations"]}
    if (
        len(left) != 24
        or len(right) != 24
        or left.keys() != right.keys()
        or len(new["evaluations"]) != 24
    ):
        raise ValueError("Control model did not evaluate the same 24 camera views")
    if old["holdout_capture_indices"] != new["holdout_capture_indices"] or old.get(
        "eval_size", old["size"]
    ) != new.get("eval_size", new["size"]):
        raise ValueError(
            "Mismatch in held-out physical timestamps or evaluation resolution"
        )
    for name in left:
        if (
            left[name]["capture"] != right[name]["capture"]
            or abs(
                left[name]["valid_pixel_fraction"] - right[name]["valid_pixel_fraction"]
            )
            > 1e-6
        ):
            raise ValueError(
                f"Different masks/captures in the existing cloud reconstruction at {name}"
            )
    return {k: sum(right[n][k] - left[n][k] for n in left) / len(left) for k in METRICS}


def trained(directory, cap):
    try:
        q = model_report(directory)
        if (
            q["coarse_steps"] == 16000
            and q["native_steps"] == 15000
            and q["executed_steps"] == 31000
            and (cap is None or cap == q["max_splats"])
            and q["scored_views"] == 24
        ):
            return q
    except (OSError, KeyError, TypeError, ValueError):
        pass
    return None


def restore(archive, dataset):
    marker = dataset / ".verified-prepared.json"
    identity = {"bytes": archive.stat().st_size, "mtime_ns": archive.stat().st_mtime_ns}
    if (
        marker.exists()
        and read_json(marker) == identity
        and (dataset / "colmap/sparse/images.bin").is_file()
    ):
        return
    with tempfile.TemporaryDirectory(prefix="restore-", dir=dataset.parent) as folder:
        stage = Path(folder) / "prepared"
        stage.mkdir()
        with zipfile.ZipFile(archive) as z:
            for item in z.infolist():
                path = Path(item.filename)
                if path.is_absolute() or ".." in path.parts:
                    raise ValueError("Unexpected dataset member")
            z.extractall(stage)
        prep = read_json(stage / "preparation.json")
        if (
            prep["source"] != SOURCE
            or prep["projected_views"] != 1040
            or len(list((stage / "colmap/images").rglob("*.jpg"))) != 1040
            or len(list((stage / "colmap/masks").rglob("*.png"))) != 1040
            or not (stage / "colmap/sparse/images.bin").is_file()
        ):
            raise ValueError("Incomplete or incorrect original 008 dataset")
        put_json(stage / ".verified-prepared.json", identity)
        if dataset.exists():
            dataset.replace(Path(folder) / "previous")
        stage.replace(dataset)


def verified_match(folder, names, model_hash):
    try:
        result = read_json(folder / "comparison.json")
        if (
            result["all"]["view_count"] == 24
            and {x["name"] for x in result["evaluations"]} == names
            and result["local_pack_sha256"] == PACK_SHA
            and result["cloud_model_sha256"] == model_hash
            and result["input_source_checksum_verified_at_scoring"]
            and all(
                math.isfinite(x)
                for model in ("local", "colab")
                for x in result["all"][model].values()
            )
            and (folder / "contact.jpg").stat().st_size > 0
            and len(list((folder / "pairs").glob("*.jpg"))) == 24
        ):
            return result
    except (OSError, KeyError, TypeError, ValueError):
        pass
    return None


def execute(drive, work, max_splats=None):
    parent = drive.resolve().parent
    prior = parent / "X4_181252_Colab_3DGS"
    dest = prior / "quality-v2"
    dest.mkdir(parents=True, exist_ok=True)
    scratch = work.resolve() / "control-008"
    scratch.mkdir(parents=True, exist_ok=True)
    result = scratch / "result"
    dataset = scratch / "dataset"
    assets = prior / "local-008-matched-views.zip"
    state = dest / "control-status.json"
    stage = "verify prior 008"

    def progress(label, **details):
        nonlocal stage
        stage = label
        put_json(state, dict(stage=stage, **details))
        print(f"008 control: {stage}", flush=True)

    def run(label, *cmd):
        log = scratch / (label + ".log")
        with (
            log.open("a", buffering=1) as writer,
            subprocess.Popen(
                list(map(str, cmd)),
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
            ) as process,
        ):
            for line in process.stdout:
                writer.write(line)
                print(line, end="", flush=True)
            rc = process.wait()
        copy_checked(log, dest / log.name)
        if rc:
            raise RuntimeError(f"008 {label} exited {rc}; see {log.name}")

    try:
        original = read_json(prior / "quality.json")
        detail = read_json(prior / "detail/quality.json")
        names = {r["name"] for r in original["evaluations"]}
        report = trained(dest, max_splats)
        if not report:
            progress("restore prepared dataset")
            restore(prior / "prepared-dataset.zip", dataset)
            report = trained(result, max_splats)
            if not report:
                progress("train quality-v2")
                cap = (
                    ["--max-splats", str(max_splats)] if max_splats is not None else []
                )
                run(
                    "train",
                    sys.executable,
                    "-u",
                    HERE / "large_train.py",
                    "--work",
                    dataset,
                    "--out",
                    result,
                    "--checkpoint-dir",
                    dest / "checkpoints",
                    "--coarse-steps",
                    "16000",
                    "--native-steps",
                    "15000",
                    *cap,
                )
                report = trained(result, max_splats)
            if not report:
                raise ValueError("Incomplete quality-v2 training output")
            paired(original, report)
            paired(detail, report)
            progress("publish trained model")
            publish_tree(result, dest)
            report = trained(dest, max_splats)
            if not report:
                raise ValueError("Published model failed readback")
        deltas = {"base": paired(original, report), "detail": paired(detail, report)}
        put_json(
            dest / "comparison-to-existing.json",
            {
                "delta": deltas,
                "metrics": report["metrics"],
                "views": 24,
                "native_colab_base": original["metrics"],
                "native_colab_detail": detail["metrics"],
                "size": report["eval_size"],
                "holdout_capture_indices": report["holdout_capture_indices"],
            },
        )
        model = dest / "scene.ply"
        model_hash = digest(model)
        paired_dest = dest / "matched-local"
        match = verified_match(paired_dest, names, model_hash)
        if not match:
            progress("score matched MLX views")
            restore(prior / "prepared-dataset.zip", dataset)
            if digest(assets) != PACK_SHA:
                raise ValueError("Incorrect paired local input archive")
            local_pairs = scratch / "matched-local"
            local_model = result / "scene.ply"
            score_model = (
                local_model
                if local_model.is_file() and digest(local_model) == model_hash
                else model
            )
            run(
                "paired",
                sys.executable,
                "-u",
                HERE / "compare_local_008.py",
                "score",
                "--assets",
                assets,
                "--data",
                dataset / "colmap",
                "--model",
                score_model,
                "--quality",
                dest / "quality.json",
                "--source",
                parent / SOURCE,
                "--out",
                local_pairs,
                "--save-pairs",
            )
            if not verified_match(local_pairs, names, model_hash):
                raise ValueError("Incomplete local paired comparison")
            publish_tree(local_pairs, paired_dest)
            match = verified_match(paired_dest, names, model_hash)
        if not match:
            raise ValueError("Published matched comparison failed readback")
        progress(
            "complete",
            model_sha256=model_hash,
            views=24,
            metrics=report["metrics"],
            paired=match["all"],
        )
        for staged in ["coarse.pt", "latest.pt"]:
            (dest / "checkpoints" / staged).unlink(missing_ok=True)
    except Exception as exc:
        put_json(state, {"stage": stage, "state": "error", "error": str(exc)})
        raise


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--drive", required=True, type=Path, help="Drive output directory for 043"
    )
    p.add_argument("--work", required=True, type=Path, help="Working directory for 043")
    p.add_argument("--max-splats", type=int)
    args = p.parse_args()
    if args.max_splats is not None and args.max_splats < 4:
        p.error("--max-splats must be >=4")
    execute(**vars(args))
