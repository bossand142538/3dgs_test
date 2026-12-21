"""Fine-tune the completed X4 job, publish a second model and compare held-out views."""

import argparse
import json
import math
from pathlib import Path
from statistics import mean
import subprocess
import sys
import zipfile

from run_job import copy_finished

HERE = Path(__file__).resolve().parent
METRICS = ("final_psnr", "final_ssim")
SSIM_TOLERANCE = 0.002


def read(path):
    return json.loads(path.read_text())


def write(path, value):
    tmp = path.with_suffix(".partial")
    tmp.write_text(json.dumps(value, allow_nan=False, indent=2) + "\n")
    tmp.replace(path)


def scored(report):
    rows = report["evaluations"]
    indexed = {row["name"]: row for row in rows}
    if len(rows) != len(indexed) or not all(
        math.isfinite(row[key]) for row in rows for key in METRICS
    ):
        raise ValueError("Expected unique held-out views with finite metrics")
    return indexed


def compare(base, detail, split):
    first, second = scored(base), scored(detail)
    if first.keys() != second.keys() or set(split["scored"]) != first.keys():
        raise ValueError("The two versions must score the same named views")
    if base["size"] != detail["eval_size"] or base["steps"] != detail["base_steps"]:
        raise ValueError("The two reports have different evaluation sizes or base checkpoints")
    if any(first[n]["capture"] != second[n]["capture"] for n in first):
        raise ValueError("Mismatched capture identities")
    times = sorted(set(split["holdout_capture_indices"]))
    if len(times) < 2 or {row["capture"] for row in first.values()} != set(times):
        raise ValueError("Expected scored images from every reserved capture")
    if not all(t in detail["holdout_capture_indices"] for t in times):
        raise ValueError("Reserved captures differ")

    def summary(captures):
        names = [n for n in first if first[n]["capture"] in captures]
        result = {"capture_times": captures, "capture_count": len(captures), "view_count": len(names)}
        for label, rows in (("base", first), ("detail", second)):
            # Every capture receives the same weight even if its scored view count differs.
            result[label] = {key: mean(mean(rows[n][key] for n in names if rows[n]["capture"] == t)
                                       for t in captures) for key in METRICS}
        return result

    selection, reserved = summary(times[::2]), summary(times[1::2])
    a, b = selection["base"], selection["detail"]
    prefer_detail = b["final_psnr"] > a["final_psnr"] and b["final_ssim"] >= a["final_ssim"] - SSIM_TOLERANCE
    return {
        "preferred": "detail" if prefer_detail else "base",
        "rule": "Select on alternating sorted capture times starting with the first. Prefer detail when "
                "mean capture PSNR improves and mean capture SSIM drops by at most 0.002; otherwise keep base. "
                "Report the other captures separately. Each capture has equal weight.",
        "eval_size": base["size"], "selection": selection, "reserved": reserved, "all": summary(times),
        "all_view_means": {"base": base["metrics"], "detail": detail["metrics"]},
        "base_steps": base["steps"], "detail_total_steps": detail["steps"],
        "detail_additional_steps": detail["detail_steps"], "detail_training_size": detail["training_size"],
        "detail_gpu": detail["device"], "detail_training_seconds": detail["detail_training_seconds"],
    }


def outputs_exist(directory, viewer=False):
    report_path = directory / "quality.json"
    if not report_path.is_file():
        return False
    report = read(report_path)
    if not report.get("preview") or report.get("detail_steps") != 3200:
        return False
    files = ["scene.ply", "split.json", report["preview"]["file"]]
    files.extend(row["comparison"] for row in report["evaluations"])
    if viewer:
        files.append("viewer.html")
    return all((directory / f).is_file() and (directory / f).stat().st_size for f in files)


def execute(source, work, drive):
    work.mkdir(parents=True, exist_ok=True)
    target = drive / "detail"
    target.mkdir(exist_ok=True)
    base, split = read(drive / "quality.json"), read(drive / "split.json")
    status = target / "status.json"
    stage = "restore"

    def run(name, *args):
        nonlocal stage
        stage = name
        write(status, {"stage": stage, "state": "running"})
        log = work / f"detail-{name}.log"
        with log.open("a", buffering=1) as stream:
            with subprocess.Popen([sys.executable, "-u", *map(str, args)], text=True,
                                  stdout=subprocess.PIPE, stderr=subprocess.STDOUT) as proc:
                for line in proc.stdout:
                    print(line, end="", flush=True)
                    stream.write(line)
                code = proc.wait()
        copy_finished(log, target / log.name)
        if code:
            raise RuntimeError(f"{name} returned {code}. See {log.name} in Drive.")

    try:
        if not outputs_exist(target, viewer=True):
            prep = read(drive / "preparation.json")
            sparse = work / "colmap/sparse/images.bin"
            if (not sparse.is_file() or not (work / "preparation.json").is_file()
                    or len(list((work / "colmap/images").rglob("*.jpg"))) != prep["projected_views"]
                    or len(list((work / "colmap/masks").rglob("*.png"))) != prep["projected_views"]):
                print("Restoring registered views from prepared-dataset.zip", flush=True)
                with zipfile.ZipFile(drive / "prepared-dataset.zip") as archive:
                    archive.extractall(work)
            out = work / "detail"
            if not outputs_exist(out):
                run("train", HERE / "train_detail.py", "--data", work / "colmap", "--base", drive,
                    "--checkpoint", drive / "checkpoints/latest.pt", "--out", out,
                    "--steps", 3200, "--capture-fps", prep["sample_fps"])
            if not outputs_exist(out):
                raise RuntimeError("Incomplete detail worker outputs")
            detail = read(out / "quality.json")
            compare(base, detail, split)
            run("viewer", HERE / "publish.py", "--source", source, "--work", work, "--out", out,
                "--steps", detail["steps"], "--size", detail["training_size"])
            stage = "copy"
            for f in sorted(out.rglob("*")):
                if f.is_file() and f.name != "viewer.html" and not f.name.endswith(".partial"):
                    copy_finished(f, target / f.relative_to(out))
            # Write the self-contained viewer last so a resumed run can verify the complete set.
            copy_finished(out / "viewer.html", target / "viewer.html")
        stage = "compare"
        if not outputs_exist(target, viewer=True):
            raise RuntimeError("Incomplete detail export on Drive")
        comparison = compare(base, read(target / "quality.json"), split)
        write(drive / "comparison.json", comparison)
        write(status, {"state": "complete", "preferred": comparison["preferred"]})
        print(json.dumps(comparison, indent=2), flush=True)
    except Exception as exc:
        write(status, {"stage": stage, "state": "error", "error": str(exc)})
        raise


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ("source", "work", "drive"):
        cli.add_argument("--" + name, required=True, type=Path)
    args = cli.parse_args()
    execute(args.source.resolve(), args.work.resolve(), args.drive.resolve())
