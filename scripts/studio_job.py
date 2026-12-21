"""Process one uploaded video with the existing local reconstruction tools."""

import fcntl
import json
import math
import os
from pathlib import Path
from video_sampling import sampling_plan, rate_sampling_plan
import subprocess
import sys

STEPS = 1200
ROOT = Path(__file__).resolve().parents[1]


def run(folder):
    job = json.loads((folder / "job.json").read_text())
    source = folder / "source" / job["name"]
    workspace = folder / "reconstruction"
    os.environ["SPLAT_STUDIO_LIVE_DIR"] = str(folder.resolve() / "live")
    env = os.environ.copy()

    def status(stage, error=None, steps=STEPS):
        temp = folder / "state.tmp"
        state = {"stage": stage, "error": error}
        if stage == "train":
            state["steps"] = steps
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
                "-select_streams", "V" if source.suffix.lower()==".insv" else "V:0", "-show_entries", "stream=width,height,nb_frames,avg_frame_rate,start_time:format=duration",
                "-of", "json", str(source),
            ], timeout=40)
            probe = json.loads(raw)
            if not probe["streams"]:
                raise ValueError("Missing video stream")
            duration = float(probe["format"]["duration"])
            if not math.isfinite(duration) or duration <= 0:
                failure = "อ่านความยาวคลิปไม่ได้"
                raise ValueError("Unsupported duration")
            if source.suffix.lower() == ".insv":
                from x4.process import process
                failure = "ประมวลผล INSV ไม่สำเร็จ ตรวจสอบ worker.log และ reconstruction/logs ของงาน"
                try:
                    process(source, workspace, job.get("mode", "preview"), probe, status,
                            frame_rate=job.get("frameRate"), frame_count=job.get("frameCount"), resolution=job.get("resolution"))
                except ValueError as exc:
                    failure = str(exc)
                    raise
                status("done")
                return
            if "frameCount" in job:
                selection, maximum, fps = sampling_plan(probe["streams"][0], duration, job["frameCount"])
                env["SCENE_FRAME_FILTER"] = selection
                env["SCENE_FRAME_LIMIT"] = str(maximum)
            else:
                default_rate = {"preview": 4, "surface": 5, "detail": 8}[job.get("mode", "preview")]
                selection, fps = rate_sampling_plan(probe["streams"][0], job.get("frameRate", default_rate))
                env["SCENE_FRAME_FILTER"] = selection
                env.pop("SCENE_FRAME_LIMIT", None)
            env["SCENE_FPS"] = str(fps)
            status("reconstruct")
            failure = "หามุมกล้องจากคลิปไม่ได้ ลองใช้คลิปที่เดินถ่ายรอบวัตถุช้า ๆ และเห็นรายละเอียดเดิมต่อเนื่อง"
            subprocess.run(["bash", "scripts/reconstruct.sh", source, workspace], cwd=ROOT, env=env, check=True)
            status("train")
            failure = "เทรนโมเดลไม่สำเร็จ ตรวจสอบพื้นที่ว่างและการติดตั้ง MLX / Metal แล้วลองอีกครั้ง"
            from PIL import Image
            with Image.open(next((workspace / "colmap/images").glob("*.jpg"))) as frame:
                scale = min(1, job.get("resolution", 960) / max(frame.size))
                env["SCENE_WIDTH"], env["SCENE_HEIGHT"] = [str(max(2, 2 * round(x * scale / 2))) for x in frame.size]
            subprocess.run(["bash", "scripts/train_preview.sh", workspace, str(STEPS)], cwd=ROOT, env=env, check=True)
            mode = job.get("mode", "preview")
            surfaces = mode in ("surface", "detail")
            detail = False
            if surfaces:
                status("surface")
                failure = "ปรับพื้นผิวไม่สำเร็จ ตรวจสอบรายละเอียดใน worker.log"
                subprocess.run([
                    sys.executable, "scripts/refine_surfaces.py", "--dataset", workspace / "colmap",
                    "--training", workspace / "training", "--depth", workspace / "surface-depth",
                    "--output", workspace / "surfaces",
                ], cwd=ROOT, env=env, check=True)
                has_depth = json.loads((workspace / "surfaces/training_summary.json").read_text())["applied"]
                if mode == "detail" and has_depth:
                    status("detail")
                    subprocess.run([
                        sys.executable, "scripts/train_surface_detail.py", "--dataset", workspace / "colmap",
                        "--training", workspace / "surfaces", "--output", workspace / "detail",
                        "--long-edge", str(job.get("resolution", 1280)),
                    ], cwd=ROOT, env=env, check=True)
                    detail = True
            status("export")
            failure = "บันทึกโมเดลไม่สำเร็จ ตรวจสอบพื้นที่ว่างและดูรายละเอียดใน worker.log"
            subprocess.run([
                sys.executable, "scripts/export_scene.py", "--dataset", workspace / "colmap",
                "--frames", workspace / "frames", "--training", workspace / "training",
                "--video", source, "--output", folder / "scene", "--fps", str(fps),
                "--model-stem", "model", "--front-frame", "1", f"--title={source.stem}",
            ], cwd=ROOT, check=True)
            if surfaces:
                if has_depth:
                    subprocess.run([
                        sys.executable, "scripts/view_textures.py", "--dataset", workspace / "colmap",
                        "--training", workspace / "training", "--checkpoint", workspace / "surfaces/trained_model_params.npz",
                        "--depth", workspace / "surface-depth", "--output", folder / "scene/texture-views",
                    ], cwd=ROOT, check=True)
                subprocess.run([sys.executable, "scripts/export_scene.py", "--add-surfaces",
                                workspace / "surfaces", "--output", folder / "scene"], cwd=ROOT, check=True)
                if detail:
                    subprocess.run([sys.executable, "scripts/export_scene.py", "--add-surfaces",
                                    workspace / "detail", "--output", folder / "scene"], cwd=ROOT, check=True)
            status("done")
    except Exception:
        status("error", failure)
        raise


if __name__ == "__main__":
    run(Path(sys.argv[1]))
