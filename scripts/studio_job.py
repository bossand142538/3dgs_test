"""Process one local video with the existing local reconstruction tools."""

import fcntl
import json
import math
import os
import subprocess
import sys
from pathlib import Path

from verify_scene import finish_run, start_run


def run(folder):
    job = json.loads((folder / "job.json").read_text())
    source = folder / "source" / job["name"]
    workspace = folder / "reconstruction"
    os.environ["SPLAT_STUDIO_LIVE_DIR"] = str(folder.resolve() / "live")

    def status(stage, error=None, steps=None):
        temp = folder / "state.tmp"
        state = {"stage": stage, "error": error}
        if steps is not None:
            state["steps"] = steps
        temp.write_text(json.dumps(state))
        temp.replace(folder / "state.json")

    failure = "ตรวจสอบว่าเครื่องมือนำเข้าและ MLX ติดตั้งครบ แล้วลองอีกครั้ง"
    try:
        with (folder.parent / "worker.lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            status("inspect")
            if job.get("linked"):
                failure = "ไม่พบวิดีโอต้นฉบับหรือไฟล์เปลี่ยนไป ตรวจสอบตำแหน่งไฟล์และไดรฟ์"
                if not source.is_symlink() or source.stat().st_size != job["size"]:
                    raise ValueError("Source unavailable")
            failure = "อ่านวิดีโอไม่ได้ ลองส่งออกคลิปเป็น MP4 แล้วนำเข้าอีกครั้ง"
            raw = subprocess.check_output(
                [
                    "ffprobe",
                    "-v",
                    "error",
                    "-protocol_whitelist",
                    "file",
                    "-format_whitelist",
                    "mov,matroska,webm",
                    "-select_streams",
                    "V" if source.suffix.lower() == ".insv" else "V:0",
                    "-show_entries",
                    "stream=width,height,nb_frames,avg_frame_rate,start_time:format=duration",
                    "-of",
                    "json",
                    str(source),
                ],
                timeout=40,
            )
            probe = json.loads(raw)
            if not probe["streams"]:
                raise ValueError("Missing video stream")
            duration = float(probe["format"]["duration"])
            if not math.isfinite(duration) or duration <= 0:
                failure = "อ่านความยาวคลิปไม่ได้"
                raise ValueError("Unsupported duration")
            from scene_pipeline import process

            if job.get("mode", "detail") in ("detail", "ultra"):
                from export_scene import packing_options

                failure = "อัปเดตตัวส่งออก SPZ ด้วย scripts/setup_mlx.sh ก่อนเริ่มงาน"
                packing_options(precise=True)
            failure = "ประมวลผลฉากไม่สำเร็จ ตรวจสอบ worker.log และ reconstruction/logs ของงาน"
            record = start_run(job, source)
            try:
                process(
                    source,
                    workspace,
                    job.get("mode", "detail"),
                    probe,
                    status,
                    frame_rate=None if job.get("adaptiveSampling") else job.get("frameRate"),
                    frame_count=job.get("frameCount"),
                    resolution=job.get("resolution"),
                )
                finish_run(folder, record)
            except ValueError as exc:
                failure = str(exc)
                raise
            status("done")
    except Exception:
        status("error", failure)
        raise


if __name__ == "__main__":
    run(Path(sys.argv[1]).resolve())
