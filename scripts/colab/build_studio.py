"""Build a portable Colab notebook with the CUDA worker and offline viewer embedded."""

import argparse
import base64
import hashlib
import io
import json
import tempfile
import zipfile
from pathlib import Path

from build_bundle import ROOT, SHARED, build_viewer_template

HERE = ROOT / "scripts/colab"
DEFAULT = ROOT / "output/colab/Splat Studio - NVIDIA.ipynb"
INTRO = """# Splat Studio · NVIDIA

สร้างฉาก 3D จาก **Insta360 X4** (INSV ต้นฉบับสองเลนส์ในไฟล์เดียว) หรือ **MP4, MOV, M4V, WebM, MKV** ของกล้องปกติ

1. เลือก **Runtime → Change runtime type** แล้วเลือก **A100** หรือ **L4** ตามที่มี หากเปิดงานเดิมอย่างเดียวให้เลือก **CPU**
2. กด **▶ เปิด Splat Studio** เชื่อม Google Drive แล้วเลือกคลิปจาก `My Drive / 3dgs_insta360 / 01 Input` หรืออัปโหลดจากเครื่อง สำหรับไฟล์ใหญ่แนะนำ Drive
   ถ้าจะลองหลายโหมด ให้เลือก **เก็บวิดีโอไว้ทดลองซ้ำ** เมื่อเสร็จแล้วรันเซลล์อีกครั้งและเลือก **ไฟล์ใน runtime** เพื่อข้ามการโอนไฟล์เดิม
3. เลือก **พรีวิว** เพื่อทดลองไม่เกิน 12 วินาที หรือ **สมดุล / ละเอียด** เพื่อใช้ทั้งคลิปหรือช่วงที่เลือก สำหรับ INSV ยาวให้เลือก **เส้นทาง X4** เพื่อแบ่งทั้งคลิปเป็นหลายฉาก แล้วกดสร้าง

สำหรับเส้นทางที่เทรนครบ เลือก **เดินตลอดเส้นทาง** จากเมนูรายการช่วง ตัวดูเดียวกับ Local เริ่มใน **Free Walk** ใช้ WASD และลากเพื่อมองรอบตัว ปรับความเร็วด้วย − / + ได้ถึง 32× กด Shift ค้างเพื่อเร่งอีก 3 เท่า กด 0 เพื่อกลับไป 1×

เลือก **Realistic Walk** เพื่อเดินตามพื้นและตรวจสิ่งกีดขวางโดยประมาณ หรือ **Auto Tour** เพื่อเดินตามกล้อง กด Space เพื่อหยุดหรือเล่นต่อ

ผลลัพธ์อยู่ใน `My Drive / 3dgs_insta360 / 02 Output` กด **เปิดงานเดิม** เพื่อดูผลงานรวมถึงฉากในโฟลเดอร์เก่า หากงานขัดข้องให้เลือก **retry** แล้วรันซ้ำใน runtime เดิม เมื่อดูเสร็จให้เลือก **Runtime → Disconnect and delete runtime** เพื่อหยุดใช้หน่วยประมวลผล
"""

# Keep the bootstrap readable. The payload contains source and a viewer template only.
BOOTSTRAP = '''#@title เปิด Splat Studio
retry = False #@param {type:"boolean"}
import base64, hashlib, io, sys, tempfile, zipfile
from pathlib import Path

def _open_studio(package, expected, retry):
    if hashlib.sha256(package).hexdigest() != expected:
        raise ValueError("ข้อมูลโน้ตบุ๊กไม่ครบ กรุณาเปิดไฟล์ต้นฉบับใหม่")
    if globals().get("_studio_version") != expected:
        if "studio_viewer" in sys.modules:
            sys.modules["studio_viewer"].stop()
        for name in ("studio_launcher", "studio_viewer", "large_view", "route_index", "processing_summary",
                     "route_prepare", "route_walk", "large_job", "large_job_resources"):
            sys.modules.pop(name, None)
        code = Path(tempfile.mkdtemp(prefix="studio-code-", dir="/content"))
        with zipfile.ZipFile(io.BytesIO(package)) as bundle:
            bundle.extractall(code)
        sys.path[:0] = [str(code / "scripts/colab"), str(code / "scripts")]
        globals()["_studio_version"] = expected
        globals()["_studio_state"] = {}
    from studio_launcher import launch
    launch(_studio_state, retry)

_package = base64.b64decode(b"""__PAYLOAD__""")
_open_studio(_package, "__SHA256__", retry)
'''


def package(template):
    # Include only source modules used by the worker and the offline template.
    files = [HERE.parent / (name + ".py") for name in (
        *SHARED, "x4/pair_sampling", "x4/trajectory", "source_clock",
        "x4/flight_direction", "x4/flight_horizon",
    )]
    files += [HERE / name for name in (
        "studio_picker.js", "studio_picker.html", "setup.sh", "run_linux.sh", "studio_worker.py",
        "studio_perspective.py", "studio_launcher.py", "studio_viewer.py",
        "large_view.py", "large_job.py", "large_job_resources.py", "prepare.py",
        "prepare_masks.py", "publish.py", "train.py", "train_data.py",
        "route_prepare.py", "route_train.py", "route_finish.py", "route_index.py",
        "route_index.html", "route_background.py", "route_camera.py", "route_seed_export.py",
        "route_collect.py", "route_walk.py", "route_merge.mjs", "route_merge_cli.mjs",
        "large_train_merge.py", "build_bundle.py", "large_depth.py", "large_geometry.py",
    )]
    files.extend(HERE / (name + ".py") for name in (
        "gpu_train_bench", "gpu_train_conv", "gpu_train_decode", "gpu_train_path", "gpu_train_runtime",
        "gpu_train_ssim",
    ))
    for group in ("gpu_prepare*.py", "gpu_pose*.py", "large_prepare*.py"):
        files.extend(HERE.glob(group))
    archive = io.BytesIO()
    with zipfile.ZipFile(archive, "w") as bundle:
        def add(name, data):
            # ZipInfo defaults to a fixed date, independent of checkout timestamps.
            bundle.writestr(zipfile.ZipInfo(name), data, compress_type=zipfile.ZIP_DEFLATED,
                            compresslevel=9)

        for path in sorted(files):
            if path.is_symlink() or not path.is_file():
                raise ValueError(f"Expected a regular file at {path}")
            add(path.relative_to(ROOT).as_posix(), path.read_bytes())
        add("scripts/colab/viewer-template.html", template.read_bytes())
    return archive.getvalue()


def notebook(data, gpu):
    digest = hashlib.sha256(data).hexdigest()
    raw = base64.b64encode(data).decode("ascii")
    payload = "\n".join(raw[i:i + 2048] for i in range(0, len(raw), 2048))
    code = BOOTSTRAP.replace("__PAYLOAD__", payload).replace("__SHA256__", digest)
    compile(code, "<studio>", "exec")
    return {
        "nbformat": 4, "nbformat_minor": 0,
        "metadata": {
            "accelerator": "GPU", "colab": {"gpuType": gpu, "private_outputs": True},
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python"},
        },
        "cells": [
            {"cell_type": "markdown", "metadata": {}, "source": INTRO.splitlines(True)},
            {"cell_type": "code", "metadata": {"cellView": "form"}, "execution_count": None,
             "outputs": [], "source": code.splitlines(True)},
        ],
    }


def build(destination=DEFAULT, gpu="A100", bundle=None):
    with tempfile.TemporaryDirectory() as temp:
        template = Path(temp) / "viewer.html"
        build_viewer_template(template)
        data = package(template)
    destination.parent.mkdir(parents=True, exist_ok=True)
    partial = destination.with_suffix(".part")
    partial.write_text(json.dumps(notebook(data, gpu), ensure_ascii=False, indent=1) + "\n")
    partial.replace(destination)
    if bundle is not None:
        bundle.parent.mkdir(parents=True, exist_ok=True)
        partial = bundle.with_suffix(".zip.part")
        partial.write_bytes(data)
        partial.replace(bundle)
        print(f"{bundle} · Linux worker with the offline viewer template")
    print(f"{destination} · {destination.stat().st_size:,} bytes · worker {hashlib.sha256(data).hexdigest()}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path, nargs="?", default=DEFAULT)
    parser.add_argument("--gpu", choices=["L4", "A100"], default="A100")
    parser.add_argument("--bundle", type=Path, help="Also export the same standalone Linux worker ZIP")
    args = parser.parse_args()
    build(args.output, args.gpu, args.bundle)
