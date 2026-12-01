"""Process one uploaded video with the existing local reconstruction tools."""

import fcntl
import json
import math
import os
from pathlib import Path
import subprocess
import sys

STEPS = 1200
ROOT = Path(__file__).resolve().parents[1]


def run(folder):
    job = json.loads((folder / "job.json").read_text())
    source = folder / "source" / job["name"]
    workspace = folder / "reconstruction"
    env = os.environ.copy()

    def status(stage, error=None):
        temp = folder / "state.tmp"
        state = {"stage": stage, "error": error}
        if stage == "train":
            state["steps"] = STEPS
        temp.write_text(json.dumps(state))
        temp.replace(folder / "state.json")

    failure = "ตรวจสอบว่าเครื่องมือนำเข้าและ MLX ติดตั้งครบ แล้วลองอีกครั้ง"
    try:
        with (folder.parent / "worker.lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            status("inspect")
            failure = "อ่านวิดีโอไม่ได้ ลองส่งออกคลิปเป็น MP4 แล้วนำเข้าอีกครั้ง"
            raw = subprocess.check_output([
                "ffprobe", "-v", "error", "-protocol_whitelist", "file", "-format_whitelist", "mov,matroska,webm",
                "-select_streams", "V:0", "-show_entries", "stream=width,height:format=duration",
                "-of", "json", str(source),
            ], timeout=40)
            probe = json.loads(raw)
            if not probe["streams"]:
                raise ValueError("Missing video stream")
            duration = float(probe["format"]["duration"])
            if not math.isfinite(duration) or not 1 <= duration <= 120:
                failure = "ใช้คลิปความยาว 1 วินาทีถึง 2 นาที แล้วนำเข้าอีกครั้ง"
                raise ValueError("Unsupported duration")
            fps = min(5, 160 / duration)
            env["SCENE_FPS"] = str(fps)
            status("reconstruct")
            failure = "หามุมกล้องจากคลิปไม่ได้ ลองใช้คลิปที่เดินถ่ายรอบวัตถุช้า ๆ และเห็นรายละเอียดเดิมต่อเนื่อง"
            subprocess.run(["bash", "scripts/reconstruct.sh", source, workspace], cwd=ROOT, env=env, check=True)
            status("train")
            failure = "เทรนโมเดลไม่สำเร็จ ตรวจสอบพื้นที่ว่างและการติดตั้ง MLX / Metal แล้วลองอีกครั้ง"
            from PIL import Image
            with Image.open(next((workspace / "colmap/images").glob("*.jpg"))) as frame:
                scale = min(1, 960 / max(frame.size))
                env["SCENE_WIDTH"], env["SCENE_HEIGHT"] = [str(max(2, 2 * round(x * scale / 2))) for x in frame.size]
            subprocess.run(["bash", "scripts/train_preview.sh", workspace, str(STEPS)], cwd=ROOT, env=env, check=True)
            status("export")
            failure = "บันทึกโมเดลไม่สำเร็จ ตรวจสอบพื้นที่ว่างและดูรายละเอียดใน worker.log"
            subprocess.run([
                sys.executable, "scripts/export_scene.py", "--dataset", workspace / "colmap",
                "--frames", workspace / "frames", "--training", workspace / "training",
                "--video", source, "--output", folder / "scene", "--fps", str(fps),
                "--model-stem", "model", "--front-frame", "1", f"--title={source.stem}",
            ], cwd=ROOT, check=True)
            status("done")
    except Exception:
        status("error", failure)
        raise


if __name__ == "__main__":
    run(Path(sys.argv[1]))
