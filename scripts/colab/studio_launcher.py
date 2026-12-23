"""Interactive Colab frontend. Keep CUDA and the worker venv out of the notebook kernel."""

from __future__ import annotations

import hashlib
import json
import math
import os
import re
import secrets
import shutil
import signal
import subprocess
import tempfile
import time
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
DRIVE = Path("/content/drive/MyDrive")
SCRATCH = Path("/content/splat-studio")
ENV = Path("/content/splat-env")
MEDIA = {".insv", ".mp4", ".m4v", ".mov", ".webm", ".mkv"}
SIZES = [512, 704, 768, 960, 1152, 1280, 1600]
FPS = list(range(1, 9))
DEFAULTS = {"preset": "quick", "start": 0, "duration": 0, "fps": 0, "size": 0}
PROJECT = "3dgs_insta360"
INPUT, OUTPUT, LEGACY = "01 Input", "02 Output", "Splat Studio"
SCENE_FILES = {"viewer.html", "scene.ply", "quality.json"}
PARALLEL_COPY_BYTES = 256 * 2**20


def settings(values):
    result = {key: values[key] for key in DEFAULTS}
    if result["preset"] not in ("quick", "balanced", "quality", "route"):
        raise ValueError("Unknown quality preset")
    for key, options in (("size", SIZES), ("fps", FPS)):
        if type(result[key]) is not int or result[key] not in [0, *options]:
            raise ValueError(f"Unsupported {key}")
    for key in ("start", "duration"):
        number = result[key]
        if type(number) not in (int, float) or not math.isfinite(number) or number < 0:
            raise ValueError(f"Invalid {key} in seconds")
    if result["preset"] == "route":
        if result["start"] or result["duration"]:
            raise ValueError("โหมดเส้นทาง X4 ใช้ทั้งคลิป")
        result["fps"] = result["fps"] or 2
        result["size"] = result["size"] or 960
    return result


def checked_path(path, root):
    if path.is_symlink() or not path.resolve().is_relative_to(root.resolve()):
        raise ValueError(f"Only files in {root.name} are supported")
    return path


def contents(folder, root):
    """List only the current folder. Do not scan the user's entire Drive."""
    entries = []
    for candidate in checked_path(folder, root).iterdir():
        if candidate.name.startswith(".") or candidate.is_symlink():
            continue
        try:
            if candidate.is_dir():
                entries.append({"name": candidate.name, "folder": True})
            elif candidate.suffix.lower() in MEDIA and candidate.is_file():
                size = candidate.stat().st_size / 2**20
                detail = f"{size / 1024:.1f} GiB" if size >= 1024 else f"{size:.1f} MiB"
                entries.append(
                    {"name": candidate.name, "detail": detail, "folder": False}
                )
        except FileNotFoundError:  # A synced file disappeared while browsing.
            continue
    return sorted(entries, key=lambda e: (e["folder"], e["name"].casefold()))


def complete(folder):
    return all(
        (folder / name).is_file() and not (folder / name).is_symlink()
        for name in SCENE_FILES
    )


def saved_jobs(folder):
    """Use one directory listing per job. Open a route's sections only on selection."""
    if folder.is_symlink() or not folder.is_dir():
        return []
    jobs = []
    with os.scandir(folder) as entries:
        for entry in entries:
            if entry.name.startswith(".") or not entry.is_dir(follow_symlinks=False):
                continue
            try:
                with os.scandir(entry.path) as files:
                    contents = {
                        f.name: f
                        for f in files
                        if f.name in SCENE_FILES
                        or f.name in ("sections", "report.json")
                    }
                route = "sections" in contents and contents["sections"].is_dir(
                    follow_symlinks=False
                )
                item = {"name": entry.name}
                if route:
                    # Completed routes have a manifest. During a long job the user
                    # can reopen individual verified sections before it is written.
                    report = contents.get("report.json")
                    if not report or not report.is_file(follow_symlinks=False):
                        from studio_viewer import route_sections

                        if not route_sections(entry.path, first_only=True):
                            continue
                    item["route"] = True
                elif not all(
                    k in contents and contents[k].is_file(follow_symlinks=False)
                    for k in SCENE_FILES
                ):
                    continue
                jobs.append((entry.stat(follow_symlinks=False).st_mtime, item))
            except FileNotFoundError:
                continue
    return [item for _, item in sorted(jobs, key=lambda pair: pair[0], reverse=True)]


def saved_catalog(output):
    return [
        {**entry, "origin": folder.name}
        for folder in (output, output.with_name(LEGACY))
        for entry in saved_jobs(folder)
    ]


def selection(parent, entries, index, is_folder):
    if type(index) is not int or not 0 <= index < len(entries):
        raise ValueError("Invalid file selection")
    item = entries[index]
    if item.get("folder", False) != is_folder:
        raise ValueError("Selection type changed")
    return checked_path(parent / item["name"], parent)


def choose(root, output, gpu, *, recent=None):
    from google.colab import output as colab
    from IPython.display import HTML, clear_output, display

    picker = HTML((HERE / "studio_picker.html").read_text())
    script = (HERE / "studio_picker.js").read_text()
    base = checked_path(root / PROJECT, root)
    folder = next(
        (p for p in (base / INPUT, base) if not p.is_symlink() and p.is_dir()), root
    )
    current = DEFAULTS.copy()
    # Defer all output reads on Drive FUSE until the user asks for saved models.
    mode = ("cached" if recent else "drive") if gpu else "saved"
    saved = None
    entries = None
    while True:
        if mode == "drive" and entries is None:
            entries = contents(folder, root)
        if mode == "saved" and saved is None:
            saved = saved_catalog(output)
        ui = {
            "entries": entries or [],
            "saved": saved or [],
            "cached": [
                {
                    "name": recent.name,
                    "detail": f"{recent.stat().st_size / 2**20:,.1f} MiB",
                }
            ]
            if recent
            else [],
            "mode": mode,
            "gpu": gpu,
            "savedLoaded": saved is not None,
            "driveLoaded": entries is not None,
            "isRoot": folder == root,
            "path": str(folder.relative_to(root.parent)),
            "settings": current,
            "size": SIZES,
            "fps": FPS,
        }
        clear_output(wait=True)
        display(picker)
        # Drive names travel as data only and are rendered via textContent.
        choice = colab.eval_js(f"({script})({json.dumps(ui)})")
        if not choice or choice["action"] == "cancel":
            return "cancel", None, current
        action = choice["action"]
        index = choice.get("index")
        if action == "forget" and recent:
            return action, None, current
        if action in ("browse_saved", "browse_drive"):
            mode = action.removeprefix("browse_")
            current = settings(choice)
            continue
        if action == "saved":
            if saved is None or type(index) is not int or not 0 <= index < len(saved):
                raise ValueError("Invalid job selection")
            parent = checked_path(output.parent / saved[index]["origin"], root)
            return action, selection(parent, saved, index, False), current
        if not gpu:
            raise RuntimeError(
                "เลือก A100 หรือ L4 ใน Runtime → Change runtime type แล้วรันใหม่"
            )
        current = settings(choice)
        if choice.get("keepVideo") is True:
            current["keepVideo"] = True
        if action == "up":
            folder = checked_path(folder.parent, root)
        elif action == "folder":
            folder = selection(folder, entries, index, True)
        elif action == "drive":
            source = selection(folder, entries, index, False)
            check_preset(source, current)
            return action, source, current
        elif action == "upload":
            return action, None, current
        elif action == "cached" and recent and type(index) is int and index == 0:
            check_preset(recent, current)
            return action, recent, current
        else:
            raise ValueError("Unknown action")
        mode, entries = "drive", None


def gpu_name():
    try:
        output = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"],
            stderr=subprocess.DEVNULL,
            text=True,
            timeout=15,
        )
        return output.strip().splitlines()[0]
    except (OSError, IndexError, subprocess.SubprocessError):
        return ""


def validate(source):
    if (
        not source.is_file()
        or source.suffix.lower() not in MEDIA
        or not source.stat().st_size
    ):
        raise ValueError(
            "เลือกไฟล์ MP4, MOV, M4V, MKV, WebM หรือ INSV สองเลนส์ของ X4 ที่มีข้อมูล"
        )


def check_preset(source, config):
    if config["preset"] == "route" and Path(source).suffix.lower() != ".insv":
        raise ValueError("โหมดเส้นทาง X4 ต้องใช้วิดีโอ INSV สองเลนส์ของ X4")


def stage_video(source, folder, receipt=None):
    if source is None:
        from google.colab import files

        # Colab may append a suffix to an existing upload. Use a fresh directory.
        paths = list(files.upload(target_dir=str(folder)))
        if len(paths) != 1:
            raise ValueError("กรุณาอัปโหลดวิดีโอหนึ่งไฟล์ต่อครั้ง")
        local = checked_path(folder / Path(paths[0]).name, folder)
        validate(local)
        return local

    validate(source)
    local = folder / source.name
    initial = source.stat()
    expected = initial.st_size
    if shutil.disk_usage(folder).free < expected + 4 * 2**30:
        raise OSError("พื้นที่ Colab ไม่พอสำหรับวิดีโอนี้ ลองใช้คลิปสั้นลง")
    print(f"คัดลอกจาก Drive · {source.name} · {expected / 2**20:.1f} MiB", flush=True)
    total = 0
    hasher = hashlib.sha256() if receipt is not None else None
    with source.open("rb") as src, local.open("xb") as dst:
        while data := src.read(8 << 20):
            dst.write(data)
            if hasher is not None:
                hasher.update(data)
            total += len(data)
            if total // 2**30 != (total - len(data)) // 2**30:
                print(f"  {total / 2**30:.1f} / {expected / 2**30:.1f} GiB", flush=True)
    final = source.stat()
    if (
        total != expected
        or local.stat().st_size != expected
        or final.st_size != expected
        or final.st_mtime_ns != initial.st_mtime_ns
    ):
        raise OSError("ขนาดไฟล์เปลี่ยนระหว่างการคัดลอก กรุณาลองใหม่")
    if hasher is not None:
        from route_prepare import stat_key

        receipt.update(name=local.name, sha256=hasher.hexdigest(), stat=stat_key(local))
    return local


def timed_install(scratch):
    begin = time.monotonic()
    python = install(scratch)
    return python, round(time.monotonic() - begin, 3)


def recent_video(state):
    """A single opt-in snapshot from this kernel, independent of live Drive files."""
    from route_prepare import stat_key

    record = state.get("recent")
    if not record:
        return None
    path = record["path"]
    try:
        if (
            path.parent.parent == SCRATCH
            and path.parent.name.startswith("video-")
            and not path.parent.is_symlink()
            and not path.is_symlink()
            and path.is_file()
            and stat_key(path) == record["stat"]
        ):
            return path
    except OSError:
        pass
    state.pop("recent", None)
    print("สำเนาใน runtime เปลี่ยนไปหรือหายไป โปรดเลือกวิดีโอต้นฉบับอีกครั้ง")
    return None


def forget_video(state):
    path = recent_video(state)
    if path:
        path.unlink()
        state.pop("recent", None)
        if not any(path.parent.iterdir()):
            path.parent.rmdir()


def finish_video(state, local, scratch, keep):
    from route_prepare import stat_key

    recent = recent_video(state)
    if state.get("reused"):
        if not keep:
            forget_video(state)
    elif keep:
        receipt = state.get("staged_input")
        if (
            local.parent != scratch / "source"
            or local.is_symlink()
            or (receipt and stat_key(local) != receipt["stat"])
        ):
            raise ValueError("วิดีโอเปลี่ยนไป จึงไม่เก็บเป็นสำเนา")
        if recent:
            forget_video(state)
        saved = Path(tempfile.mkdtemp(dir=SCRATCH, prefix="video-")) / local.name
        local.rename(saved)
        state["recent"] = {
            "path": saved,
            "stat": stat_key(saved),
            "sha256": receipt["sha256"] if receipt else None,
        }


def prepare_input(source, incoming, scratch, state):
    """Overlap the first GPU installation with a large Drive read, never a user upload."""
    started = time.time()
    before = time.monotonic()
    if source is None or source.stat().st_size < PARALLEL_COPY_BYTES:
        local = stage_video(source, incoming)
        return local, round(time.monotonic() - before, 3), None
    receipt = {}
    with ThreadPoolExecutor(max_workers=1) as pool:
        setup = pool.submit(timed_install, scratch)
        local = stage_video(source, incoming, receipt)
        elapsed = round(time.monotonic() - before, 3)
    # Defer any installer error until the notebook can retry with the staged file.
    state.update(staged_input=receipt, wall_start=started)
    return local, elapsed, setup


def make_output(parent, source, preset):
    stamp = datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%SZ")
    # Stay below Drive/FUSE's filename byte limit even for multi-byte names.
    stem = source.stem.encode()[:155].decode(errors="ignore").lstrip(".") or "video"
    destination = parent / f"{stem}-{preset}-{stamp}-{secrets.token_hex(3)}"
    destination.mkdir(exist_ok=False, parents=True)
    return destination


def run_logged(command, logfile, *, quiet=False, extra_env=None):
    """Forward progress, keep diagnostics, and stop the worker tree on interrupt."""
    tail = deque(maxlen=16)
    with logfile.open("a", buffering=1) as log:
        proc = subprocess.Popen(
            command,
            cwd=ROOT,
            text=True,
            errors="replace",
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            start_new_session=True,
            env={**os.environ, **extra_env} if extra_env else None,
        )
        try:
            for line in proc.stdout:
                log.write(line)
                tail.append(line)
                # Many downloads report percentages using carriage returns. Colab
                # renders them as thousands of new lines, obscuring the 3D viewer.
                if re.fullmatch(r"\s*[0-9.]+%\s*", line) or line.startswith(
                    ("I20", "W20", "I0", "W0")
                ):
                    continue
                if quiet and line.startswith("Downloading "):
                    print(line.split(" (", 1)[0].strip(), flush=True)
                elif not quiet or "preflight" in line or "CUDA rasterization" in line:
                    print(line.rstrip(), flush=True)
            code = proc.wait()
        except BaseException:
            try:
                os.killpg(proc.pid, signal.SIGTERM)
                proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                os.killpg(proc.pid, signal.SIGKILL)
                proc.wait()
            except ProcessLookupError:
                pass
            raise
        finally:
            proc.stdout.close()
    if code:
        if quiet:
            print("".join(tail))
        raise RuntimeError(
            f"ขั้นตอน {logfile.stem} หยุดด้วยรหัส {code} ดูรายละเอียดใน {logfile}"
        )


def install(work):
    fingerprint = hashlib.sha256((HERE / "setup.sh").read_bytes()).hexdigest()
    marker = ENV / ".studio-setup"
    python = ENV / "bin/python"
    if not (python.exists() and marker.exists() and marker.read_text() == fingerprint):
        print("ติดตั้งและทดสอบ CUDA, PyCOLMAP และ gsplat ครั้งแรกใน runtime นี้", flush=True)
        run_logged(["bash", HERE / "setup.sh"], work / "setup.log", quiet=True)
        marker.write_text(fingerprint)
    return python


def worker_args(python, source, scratch, output, params):
    check_preset(source, params)
    args = [
        python,
        "-u",
        HERE / "studio_worker.py",
        "--source",
        source,
        "--work",
        scratch / "work",
        "--drive",
        output,
    ]
    for key, value in settings(params).items():
        if value or key in ("duration", "start"):
            args.extend(["--" + key, str(value)])
    return args


def summary_lines(output):
    """Use the measured profile, including fallbacks, when a saved run is reopened."""
    prep = json.loads((output / "preparation.json").read_text())
    model = json.loads((output / "quality.json").read_text())
    metrics = model["metrics"]
    profile = prep.get("gpu_profile", {})
    accel = model.get("acceleration", {})
    lines = [
        (
            f"ตำแหน่งกล้อง {prep['registered_captures']}/{prep['sampled_captures']} · "
            f"คลาดเคลื่อนเมื่อฉายกลับ {prep['reprojection_error_px']:.3f} px · "
            f"{model['gaussian_count']:,} Gaussians"
        ),
        (
            f"ภาพทดสอบ {model['scored_views']} มุม · PSNR {metrics['final_psnr']:.2f} dB · "
            f"SSIM {metrics['final_ssim']:.4f} · {model['width']} × {model['height']} px"
        ),
    ]
    if prep["registered_captures"] < 0.8 * prep["sampled_captures"]:
        lines.append(
            "ตำแหน่งกล้องที่ใช้ได้ต่ำกว่า 80% ลองเลือกช่วงที่กล้องเคลื่อนต่อเนื่องหรือเพิ่มความถี่เฟรม"
        )
    if (output / "launcher.json").is_file():
        timing = json.loads((output / "launcher.json").read_text())
        if timing.get("reused_runtime_input"):
            lines.append("ใช้สำเนาวิดีโอใน runtime เดิม ไม่มีการโอนวิดีโอซ้ำ")
        lines.append(
            f"เตรียมไฟล์ {timing['input_seconds']:.1f} วินาที · ติดตั้ง {timing['setup_seconds']:.1f} วินาที · "
            f"ประมวลผล {timing['processing_seconds']:.1f} วินาที"
        )
    stages = [f"{stage} {s:.2f}s" for stage, s in prep.get("stage_seconds", {}).items()]
    if stages:
        lines.append("  ·  ".join(stages))
    projection = profile.get("projection", [])
    if isinstance(projection, dict):
        projection = [projection]
    selected = [item.get("selected", "?") for item in projection]
    lines.append(
        "  ·  ".join(
            [
                model["device"],
                f"Decode {prep.get('video_decoder', '?')}",
                *[
                    f"{name} {sift['backend']}"
                    for name, sift in profile.get("sift", {}).items()
                ],
                f"Projection {', '.join(selected)}",
                f"SSIM {accel.get('ssim', '?')}",
            ]
        )
    )
    return lines


def view(output, *, sections=None):
    from studio_viewer import show

    if sections is None and (output / "sections").is_dir():
        from studio_viewer import route_sections

        sections = route_sections(output)
    if sections is not None:
        if not sections:
            raise RuntimeError("ยังไม่มีช่วงที่ตรวจสอบเสร็จในเส้นทางนี้")
        print(
            f"เปิดเส้นทาง X4 ได้ {len(sections)} ช่วง · {output.relative_to(DRIVE.parent)}"
        )
        print("เลือกช่วงจากเมนูเหนือฉาก หรือดาวน์โหลดโฟลเดอร์ทั้งชุดแล้วเปิด index.html เพื่อดูออฟไลน์")
        show(output, height=734, sections=sections)
        return
    if not complete(output):
        raise RuntimeError(f"ไฟล์ฉากยังไม่ครบใน {output}")
    try:
        lines = summary_lines(output)
    except (KeyError, OSError, ValueError, TypeError, AttributeError):
        lines = ["เปิดดูข้อมูลการประเมินฉากใน quality.json"]
    for line in lines:
        print(line)
    print(f"บันทึกผลแล้ว · {output.relative_to(DRIVE.parent)}", flush=True)
    print(
        "ดาวน์โหลด viewer.html เพื่อเปิดดูออฟไลน์ • scene.ply คือไฟล์ 3DGS • preview.mp4 คือวิดีโอตัวอย่าง"
    )
    show(output)


def launch(state, retry=False):
    from google.colab import drive
    from IPython.display import clear_output
    from studio_viewer import stop

    if not DRIVE.is_dir():
        drive.mount(str(DRIVE.parent), timeout_ms=600000)
    if not DRIVE.is_dir():
        raise OSError("เชื่อม Google Drive ไม่สำเร็จ")
    stop()
    gpu = gpu_name()
    setup = None
    if retry:
        if "job" not in state:
            raise ValueError(
                "ไม่มีงานค้างใน runtime นี้ ให้ยกเลิกการเลือก retry แล้วเปิด Splat Studio ใหม่"
            )
        local, scratch, output, config, copy_seconds = state["job"]
        if state.get("reused") and recent_video(state) != local:
            raise ValueError("สำเนาวิดีโอเปลี่ยนไป ให้เลือกไฟล์ต้นฉบับแล้วสร้างงานใหม่")
        if not gpu or not local.is_file():
            raise RuntimeError(
                "ไม่พบ GPU หรือไฟล์งานชั่วคราว เลือก runtime แบบ GPU แล้วสร้างงานใหม่"
            )
    else:
        parent = checked_path(DRIVE / PROJECT / OUTPUT, DRIVE)
        while True:
            recent = recent_video(state)
            action, source, config = choose(DRIVE, parent, gpu, recent=recent)
            if action != "forget":
                break
            forget_video(state)
        clear_output(wait=True)
        if action == "cancel":
            print("ยกเลิกแล้ว หากเลิกใช้ให้เลือก Runtime → Disconnect and delete runtime")
            return
        if action == "saved":
            view(source)
            return
        SCRATCH.mkdir(parents=True, exist_ok=True)
        scratch = Path(tempfile.mkdtemp(dir=SCRATCH, prefix="job-"))
        incoming = scratch / "source"
        incoming.mkdir()
        staged = {"recent": state["recent"]} if recent else {}
        try:
            if action == "cached":
                if recent is None or source != recent or recent_video(state) != source:
                    raise ValueError("โปรดเลือกไฟล์ต้นฉบับใหม่")
                local, copy_seconds = source, 0.0
                staged.update(reused=True, wall_start=time.time())
                record = state["recent"]
                if record.get("sha256"):
                    staged["staged_input"] = {
                        "name": source.name,
                        "sha256": record["sha256"],
                        "stat": record["stat"],
                    }
                print("ใช้สำเนาวิดีโอใน runtime เดิม ข้ามการคัดลอกจาก Drive")
            else:
                local, copy_seconds, setup = prepare_input(
                    source, incoming, scratch, staged
                )
            check_preset(local, config)
            output = make_output(parent, local, config["preset"])
        except BaseException:
            shutil.rmtree(scratch, ignore_errors=True)
            raise
        state.clear()
        state.update(staged, job=(local, scratch, output, config, copy_seconds))

    print(f"{gpu} · {config['preset']} · {local.name}", flush=True)
    print(f"ผลลัพธ์ · {output.relative_to(DRIVE.parent)}", flush=True)
    sections = None
    try:
        python, setup_seconds = setup.result() if setup else timed_install(scratch)
        setup_seconds = state.setdefault("setup_seconds", setup_seconds)
        environment = {
            "SPLAT_INPUT_SECONDS": str(copy_seconds),
            "SPLAT_SETUP_SECONDS": str(setup_seconds),
        }
        if "staged_input" in state:
            environment["SPLAT_STAGED_INPUT"] = json.dumps(state["staged_input"])
        if "wall_start" in state:
            environment["SPLAT_WALL_START"] = str(state["wall_start"])
        started = time.monotonic()
        run_logged(
            worker_args(python, local, scratch, output, config),
            scratch / "studio.log",
            extra_env=environment,
        )
        processing_seconds = round(time.monotonic() - started, 2)
        if config["preset"] == "route":
            from studio_viewer import route_sections

            sections = route_sections(output)
            if not sections or not (output / "index.html").is_file():
                raise RuntimeError(f"ข้อมูลเส้นทางยังไม่ครบใน {output}")
        elif not complete(output):
            raise RuntimeError(f"ไฟล์ฉากยังไม่ครบใน {output}")
        timing = {
            "input_seconds": copy_seconds,
            "setup_seconds": setup_seconds,
            "processing_seconds": processing_seconds,
            "concurrent_setup": "staged_input" in state and not state.get("reused"),
            "reused_runtime_input": bool(state.get("reused")),
            "wall_seconds": round(time.time() - state["wall_start"], 3)
            if "wall_start" in state
            else round(copy_seconds + setup_seconds + processing_seconds, 3),
            "gpu": gpu,
            "options": config,
            "retry": retry,
        }
        (output / "launcher.json").write_text(json.dumps(timing, indent=2) + "\n")
    except BaseException:
        print("ลองต่อใน runtime เดิมได้โดยเลือก retry แล้วรันเซลล์เดิมอีกครั้ง", flush=True)
        raise
    finally:
        for name in ("setup.log", "studio.log"):
            if (scratch / name).is_file():
                try:
                    shutil.copyfile(scratch / name, output / name)
                except OSError as exc:
                    print(f"ไม่สามารถคัดลอก {name} ลง Drive ได้ · {exc}")
    try:
        finish_video(state, local, scratch, config.get("keepVideo") is True)
    except (OSError, ValueError) as exc:
        print(f"จัดการสำเนาใน runtime ไม่สำเร็จ · {exc}")
    recent = state.get("recent")
    state.clear()
    if recent:
        state["recent"] = recent
    shutil.rmtree(scratch, ignore_errors=True)
    clear_output(wait=True)
    view(output, sections=sections)
