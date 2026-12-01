"""Atomically publish local pipeline status and visual evidence for the viewer."""

from datetime import datetime, timezone
import json
from pathlib import Path

PIPELINE = Path(__file__).resolve().parents[1] / "web/public/scene/pipeline"
STAGES = ("input", "masks", "carve", "refine", "export")


def start():
    scene = json.loads((PIPELINE.parent / "scene.json").read_text())
    stats = scene["stats"]
    home = next(shot for shot in scene["shots"] if shot["name"] == scene["homeView"])
    write_status({"stages": {key: {"state": "pending"} for key in STAGES}})
    update("input", "done", "ใช้เฟรมต้นฉบับและตำแหน่งกล้อง COLMAP ที่จัดได้ครบ",
           current=stats["frames"], total=stats["sampledFrames"],
           images=[{"path": f"../{home['image']}", "label": "เฟรมต้นฉบับ มุมด้านหน้า"}],
           metrics={"เฟรมที่จัดตำแหน่ง": stats["frames"], "จุด COLMAP": stats["points"]})


def write_status(data, directory=PIPELINE):
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / "status.json"
    data["updated"] = datetime.now(timezone.utc).isoformat(timespec="milliseconds")
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n")
    temporary.replace(path)


def update(stage, state, detail, *, current=None, total=None, images=None, metrics=None,
           directory=PIPELINE, stages=STAGES):
    if stage not in stages:
        raise ValueError(f"Unknown stage {stage}")
    path = directory / "status.json"
    data = json.loads(path.read_text()) if path.exists() else {"stages": {key: {"state": "pending"} for key in stages}}
    previous = data["stages"][stage]
    record = {"state": state, "detail": detail}
    for key, value in (("current", current), ("total", total), ("images", images), ("metrics", metrics)):
        if value is not None:
            record[key] = value
    if images is None and "images" in previous:
        record["images"] = previous["images"]
    data["stages"][stage] = record
    write_status(data, directory)
