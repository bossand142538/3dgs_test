"""Run the X4 worker on Colab scratch storage and save resumable results to Drive."""

import argparse
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys
import time
import zipfile

HERE = Path(__file__).resolve().parent


def copy_finished(source, target):
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = target.with_suffix(target.suffix + ".partial")
    shutil.copyfile(source, temporary)
    temporary.replace(target)


def execute(source, work, drive):
    work.mkdir(exist_ok=True, parents=True)
    drive.mkdir(exist_ok=True, parents=True)
    out = work / "result"
    out.mkdir(exist_ok=True)
    stage = "input"
    durations = {}
    status_file = drive / "status.json"

    def status(state, **extra):
        tmp = status_file.with_suffix(".partial")
        tmp.write_text(json.dumps(dict(stage=stage, state=state, seconds=durations, **extra), indent=2))
        tmp.replace(status_file)

    def run(name, *command):
        nonlocal stage
        stage = name
        status("running")
        start = time.monotonic()
        log = work / (name + ".log")
        with log.open("a", buffering=1) as output:
            with subprocess.Popen(command, text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT) as process:
                for line in process.stdout:
                    output.write(line)
                    # Keep Colab output readable during COLMAP incremental mapping.
                    if not line.startswith(("I20", "W20", "I0", "W0")):
                        print(line, end="", flush=True)
                code = process.wait()
        durations[name] = round(time.monotonic() - start, 1)
        copy_finished(log, drive / log.name)
        if code:
            raise RuntimeError(f"{name} failed with exit code {code}. See {log.name} in Drive.")

    try:
        with source.open("rb") as f:
            digest = hashlib.sha256()
            for block in iter(lambda: f.read(8 << 20), b""):
                digest.update(block)
        if digest.hexdigest() != "8e6d5a7247f85d1c0adc8ed3f3bab9fb5593241061ecfd664c2cfba1a2764259":
            raise ValueError("The source differs from the Studio recording VID_20250902_181252_00_008.insv")
        cache = drive / "prepared-dataset.zip"
        if cache.is_file() and not (work / "preparation.json").is_file():
            stage = "restore-dataset"
            status("running")
            print("Restoring the registered views from Drive", flush=True)
            with zipfile.ZipFile(cache) as archive:
                archive.extractall(work)
        if not (work / "preparation.json").is_file():
            run("prepare", sys.executable, "-u", HERE / "prepare.py", "--work", work, "--source", source)
        prep = json.loads((work / "preparation.json").read_text())
        copy_finished(work / "preparation.json", drive / "preparation.json")
        if not cache.is_file():
            stage = "save-dataset"
            status("running")
            print("Saving registered views and training seeds to Drive", flush=True)
            dataset = work / cache.name
            with zipfile.ZipFile(dataset, "w", allowZip64=True) as archive:
                for f in (work / "colmap").rglob("*"):
                    if f.is_file():
                        archive.write(f, f.relative_to(work))
                for name in ("preparation.json", "captures.json", "stereo/seeds.npz"):
                    if (work / name).is_file():
                        archive.write(work / name, name)
            copy_finished(dataset, cache)
            dataset.unlink()
        seeds = work / "stereo/seeds.npz"
        optional = ["--seeds", seeds] if seeds.is_file() else []
        steps, size = 16000, 960
        run("train", sys.executable, "-u", HERE / "train.py", "--data", work / "colmap", "--out", out,
            "--steps", str(steps), "--size", str(size), "--capture-fps", str(prep["sample_fps"]),
            "--checkpoint-dir", drive / "checkpoints", *optional)
        for path in out.rglob("*"):
            if path.is_file() and path.name != "viewer.html":
                copy_finished(path, drive / path.relative_to(out))
        run("viewer", sys.executable, "-u", HERE / "publish.py", "--source", source, "--work", work,
            "--out", out, "--steps", str(steps), "--size", str(size))
        publish_files = ["viewer.html"]
        if (out / "scene.spz").is_file():
            publish_files.append("scene.spz")
        for name in publish_files:
            copy_finished(out / name, drive / name)
        quality = json.loads((drive / "quality.json").read_text())
        artifacts = {n: (drive / n).stat().st_size for n in ["scene.ply", "preview.mp4", *publish_files]}
        stage = "complete"
        status("complete", artifacts=artifacts, metrics=quality["metrics"], gpu=quality["device"],
               gaussian_count=quality["gaussian_count"])
        print(status_file.read_text(), flush=True)
    except Exception as exc:
        status("error", error=str(exc))
        raise


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("source", "work", "drive"):
        p.add_argument("--" + name, type=Path, required=True)
    execute(**vars(p.parse_args()))
