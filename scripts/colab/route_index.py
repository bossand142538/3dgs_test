"""Small standalone Thai indexes for verified X4 routes. No server or JS required."""

from __future__ import annotations

import json
import math
import re
from html import escape
from pathlib import Path
from string import Template
from urllib.parse import urlparse

STAGES = {
    "train_coarse": "ฝึกความละเอียดเริ่มต้น",
    "train_native": "ฝึกความละเอียดเต็ม",
    "process_overhead": "เริ่มและปิดโปรแกรมฝึก",
    "load_prepared": "โหลดชุดภาพและตำแหน่งกล้องเดิม",
    "decode": "ถอดรหัสวิดีโอ",
    "sharp_selection": "เลือกภาพคมชัด",
    "decode_and_sharp_selection": "ถอดรหัสและเลือกภาพ",
    "sfm_images": "เตรียมภาพสำหรับ SfM",
    "factory_rig": "อ่านค่าปรับเทียบกล้อง",
    "person_masks": "สร้างหน้ากากคน",
    "feature_extraction": "หาจุดเด่นในภาพ",
    "rig_configuration": "ตั้งค่าชุดกล้อง",
    "feature_matching": "จับคู่ภาพ",
    "ceres_probe": "ทดสอบตัวแก้สมการ",
    "mapping": "หาตำแหน่งกล้อง · SfM",
    "pose_rotation": "ประมาณมุมกล้อง",
    "pose_tracks": "เชื่อมจุดระหว่างภาพ",
    "pose_position": "คำนวณตำแหน่งเริ่มต้น",
    "pose_adjustment": "ปรับกล้องและจุด 3D",
    "pose_retriangulation": "คำนวณจุดและปรับละเอียด",
    "incremental_cpu": "กู้ตำแหน่งกล้องด้วย CPU",
    "rescue_matching": "จับคู่ภาพเพิ่มเติม",
    "rescue_mapping": "กู้ตำแหน่งกล้อง",
    "projection": "ฉายภาพหลายทิศ",
    "stereo": "คำนวณความลึก",
    "stereo_seeds": "วัดความลึกด้วยภาพคู่",
    "load": "โหลดและถอดรหัสภาพฝึก",
    "train": "เทรนโมเดล",
    "export": "ส่งออกโมเดล",
    "evaluate": "วัดคุณภาพ",
    "render": "เรนเดอร์พรีวิว",
    "save_model": "บันทึกโมเดล",
    "viewer": "สร้างตัวดู 3D",
    "save_viewer": "บันทึกตัวดู 3D",
    "reframe": "ปรับมุมกล้องและเรนเดอร์ใหม่",
    "save_reframe": "สร้างและบันทึกพรีวิวใหม่",
    "assemble_video": "รวมวิดีโอทุกช่วง",
}


def _id(value):
    if not re.fullmatch(r"[A-Za-z0-9_-]+", value):
        raise ValueError("Invalid route or section identifier")
    return value


def _number(value, digits=0):
    return f"{value:,.{digits}f}" if _finite(value) else "—"


def _finite(value):
    return type(value) in (int, float) and math.isfinite(value)


def _duration(value):
    if not _finite(value) or value < 0:
        return "—"
    if 0 < value < 0.01:
        return "&lt;0.01 วิ"
    if value < 59.995:
        return f"{value:.2f}".rstrip("0").rstrip(".") + " วิ"
    h, rest = divmod(math.floor(value + 0.5), 3600)
    m, s = divmod(rest, 60)
    return " ".join(f"{n} {u}" for n, u in ((h, "ชม."), (m, "นาที"), (s, "วิ")) if n)


def _stamp(seconds):
    h, remainder = divmod(math.floor(seconds + 0.5), 3600)
    m, s = divmod(remainder, 60)
    return (f"{h}:" if h else "") + f"{m:02}:{s:02}"


def _cover(directory, sections):
    """Only sample one pre-rendered WebP. Never read the full embedded model."""
    for row in sections:
        folder = directory / "sections" / _id(row["id"])
        for name in ("viewer-stream.html", "viewer.html"):
            try:
                with (folder / name).open("rb") as f:
                    head = f.read(256 * 1024)
            except FileNotFoundError:
                continue
            header, separator, assets = head.partition(b'"assets":')
            if not separator:
                continue
            try:
                payload = (
                    header.split(b'id="embedded-scene">', 1)[1]
                    .rstrip()
                    .removesuffix(b",")
                )
                scene = json.loads(payload + b"}")["scene"]
            except (KeyError, IndexError, ValueError):
                continue
            if scene.get("automatic", {}).get("renderedViewsOnly") is not True:
                continue
            match = re.search(
                rb'"(data:image/webp;base64,[a-zA-Z0-9/+]+={0,2})"', assets
            )
            if match:
                return match[1].decode("ascii")
    return ""


def _media(directory, report):
    cover = _cover(directory, report["sections"])
    if report.get("video") == "preview.mp4":
        poster = f' poster="{cover}"' if cover else ""
        return f'<video controls playsinline preload="none" src="preview.mp4"{poster}></video>'
    if cover:
        return f'<img src="{cover}" alt="ภาพเรนเดอร์จากโมเดล 3 มิติ">'
    return ""


def _drive(report):
    url = report.get("drive_url")
    if (
        url
        and urlparse(url).scheme == "https"
        and urlparse(url).netloc == "drive.google.com"
    ):
        return (
            f'<a class="drive" rel="noreferrer" href="{escape(url)}">เปิดใน Drive ↗</a>'
        )
    return ""


def _metrics(rows):
    cells = "".join(
        f"<div><dt>{label}</dt><dd>{value}</dd></div>" for label, value in rows
    )
    return f'<dl class="metrics">{cells}</dl>'


def _overview(report):
    info, summary = report["source"], report["summary"]
    registered = _number(summary.get("registered_captures"))
    expected = _number(summary.get("expected_captures"))
    metrics = summary.get("metrics", {})
    return _metrics(
        [
            ("จัดตำแหน่งได้ · จังหวะ", f"{registered} / {expected}"),
            ("ภาพฝึกทั้งหมด", _number(summary.get("train_views"))),
            ("เวลาทำงานจริง", _duration(summary.get("active_seconds")))
            if report.get("partial")
            else ("เวลาตั้งแต่เริ่ม", _duration(summary.get("wall_seconds"))),
            ("ความยาวคลิป", _stamp(info["duration_seconds"])),
            ("PSNR · dB", _number(metrics.get("final_psnr"), 2)),
            ("SSIM", _number(metrics.get("final_ssim"), 4)),
        ]
    )


def _stages(values, devices=None):
    devices = devices or {}
    rows = [(name, v) for name, v in values.items() if _finite(v) and v >= 0]
    if not rows:
        return "<p>ไม่มีเวลารายขั้นที่บันทึกไว้</p>"
    longest = max(v for _, v in rows) or 1
    bars = "".join(
        f"<li><span>{escape(STAGES.get(k, k.replace('_', ' ')))}"
        + (f" <em>{escape(devices[k])}</em>" if devices.get(k) else "")
        + "</span>"
        f'<i><b style="width:{100 * v / longest:.2f}%"></b></i>'
        f'<strong title="{v:,.3f} วินาที">{_duration(v)}</strong></li>'
        for k, v in rows
    )
    return f'<ul class="times">{bars}</ul>'


def _stage_table(stages):
    return _stages(
        {r["id"]: r["seconds"] for r in stages},
        {r["id"]: r.get("device") for r in stages},
    )


def _details(row, index, *, archive=False):
    processing = row["processing"]
    if not processing.get("stages"):
        return ""
    counts = processing["counts"]
    meta = _metrics(
        [
            ("ภาพทั้งหมด", _number(counts.get("totalViews"))),
            ("ภาพฝึก", _number(counts.get("trainViews"))),
            ("กันไว้ทดสอบ", _number(counts.get("withheldViews"))),
            ("ภาพที่วัดผล", _number(counts.get("scoredViews"))),
            ("จำนวนรอบฝึก", _number(row.get("steps"))),
            ("ขนาดภาพ · px", _number(row.get("size"))),
            ("จำนวน Gaussian", _number(row.get("gaussians"))),
            ("ค่าคลาดเคลื่อน SfM · px", _number(row.get("reprojection_error_px"), 3)),
        ]
    )
    phases = ""
    if processing.get("details"):
        phases = (
            "<h3>เวลาในขั้น SfM</h3><p>เวลาส่วนนี้รวมอยู่ในขั้นหาตำแหน่งกล้องแล้ว</p>"
            + _stage_table(processing["details"])
        )
    title = "เวลาที่บันทึกไว้ของรุ่นละเอียดเดิม" if archive else "เวลาแต่ละขั้นและอุปกรณ์"
    if archive:
        phases += "<p>งานเดิมมีเวลาแยกตามขั้น แต่ไม่มีเวลารวมตั้งแต่เริ่มจนบันทึกเสร็จ</p>"
    return (
        f"<details><summary>{title} · ช่วง {index:02}</summary>"
        f'<div class="breakdown"><div>{_stage_table(processing["stages"])}</div>'
        f"<div><h3>{escape(processing.get('device') or 'ข้อมูลการฝึก')}</h3>"
        f"{meta}{phases}</div></div></details>"
    )


def _section(row, index, alternate=None):
    label = _id(row["id"])
    p = row["processing"]
    counts, metrics = p["counts"], row["metrics"]
    span = " – ".join(_stamp(n) for n in row["preview_range"])
    actual = len(row["core_indices"])
    total = row["core_range"][1] - row["core_range"][0] + 1
    cells = [
        ("จังหวะหลัก", f"{actual:,} / {total:,}"),
        ("ภาพฝึก", _number(counts.get("trainViews"))),
        ("ภาพที่วัดผล", _number(counts.get("scoredViews"))),
        ("PSNR · dB", _number(metrics.get("final_psnr"), 2)),
        ("SSIM", _number(metrics.get("final_ssim"), 4)),
        ("เวลาที่ใช้", _duration(p.get("elapsedSeconds"))),
    ]
    data = "".join(f'<span data-label="{k}">{v}</span>' for k, v in cells)
    detail = ""
    if alternate:
        measures = alternate["metrics"]
        prior = alternate["processing"]
        higher = all(
            measures[key] > metrics[key] for key in ("final_psnr", "final_ssim")
        )
        status = "<span>คะแนนสูงกว่าทั้งสองค่า</span>" if higher else ""
        detail = (
            '<div class="alternative">'
            f'<a href="sections/{label}/detail/viewer.html">เปิดรุ่นละเอียดเดิม ↗</a>'
            f"<span>ฝึก {_number(prior['counts'].get('trainViews'))} ภาพ · {_number(alternate['size'])} px · {_number(alternate['steps'])} รอบ</span>"
            f"<span>เวลาฝึก {_duration(prior.get('recordedTrainingSeconds'))}</span>"
            f"<span>PSNR {_number(measures['final_psnr'], 2)} dB · SSIM {_number(measures['final_ssim'], 4)}</span>"
            f"{status}</div>"
        )
    return (
        f'<div class="row" id="section-{label}">'
        f"<div><strong>ช่วง {index:02}</strong><small>{span}</small></div>{data}"
        f'<a class="button" aria-label="เปิด 3D ช่วง {index:02}" href="sections/{label}/viewer.html">'
        f"เปิด 3D ↗</a>{_details(row, index)}{detail}"
        + (_details(alternate, index, archive=True) if alternate else "")
        + "</div>"
    )


def _progress(report):
    if not report.get("partial"):
        return ""
    finished = len({r["index"] for r in report["sections"]})
    total = report["source"]["count"]
    return f'<p class="reuse">ผลระหว่างทาง · ตรวจแล้ว {finished} จาก {total} ช่วง ข้อมูลด้านล่างนับเฉพาะส่วนที่ตรวจแล้ว</p>'


def _intro(info):
    reuse = ' <span class="reuse">ใช้ค่ากล้องเดิม</span>' if info.get("cached") else ""
    return f'<p class="name">{escape(Path(info["source"]).name)}{reuse}</p>'


def _write(directory, title, body, action=""):
    template = Template(Path(__file__).with_suffix(".html").read_text(encoding="utf-8"))
    page = template.substitute(title=title, action=action, body=body)
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / "index.html"
    path.write_text(page, encoding="utf-8")
    return path


def write_route(directory: Path, report: dict):
    info, summary, sections = report["source"], report["summary"], report["sections"]
    route = escape(Path(info["source"]).stem.split("_")[-1])
    title = f"เส้นทาง {route}"
    media = _media(directory, report)
    alternatives = report.get("alternatives", {})
    rows = "".join(
        _section(section, i, alternatives.get(section["id"]))
        for i, section in enumerate(sections, 1)
    )
    paired = (
        "<p>รุ่นละเอียดเดิมประเมินซ้ำด้วยมุมกล้อง หน้ากาก และขนาดภาพเดียวกับรุ่นใหม่ "
        "คะแนนรวมด้านบนใช้ผลของรุ่นใหม่เท่านั้น</p>"
        if alternatives
        else ""
    )
    reuse = (
        "<p>รอบนี้โหลดภาพและตำแหน่งกล้องที่คำนวณไว้แล้ว จึงไม่รวมเวลาหาตำแหน่งกล้อง (SfM) ครั้งก่อน</p>"
        if info.get("cached")
        else ""
    )
    counts = _metrics(
        [
            ("ภาพจากกล้องเสมือน", _number(summary.get("total_views"))),
            ("กันไว้ทดสอบ", _number(summary.get("withheld_views"))),
            ("ภาพที่วัดผล", _number(summary.get("scored_views"))),
        ]
    )
    clocks = _metrics(
        [
            ("ตั้งค่าระบบ", _duration(summary.get("setup_seconds"))),
            ("เตรียมไฟล์", _duration(summary.get("input_seconds"))),
            (
                "ทำงานจริง",
                _duration(summary.get("active_seconds", summary.get("run_seconds"))),
            ),
        ]
    )
    body = f"""
    <section class="card hero">
      <div><h1>{title}</h1>{_intro(info)}{_progress(report)}{_overview(report)}
        <nav><a class="button primary" href="#sections">เลือกช่วงเพื่อดู 3D ↓</a>
        <a class="link" href="#timing">เวลาแต่ละขั้นตอน</a></nav>
      </div>{media}
    </section>
    <section id="sections"><h2>โมเดลรายช่วง <em>{len(sections)}</em></h2>
      {paired}
      <div class="card table">
        <div class="row head"><span>เวลาในคลิป</span><span>จังหวะหลัก</span><span>ภาพฝึก</span>
          <span>ภาพที่วัดผล</span><span>PSNR · dB</span><span>SSIM</span><span>เวลาที่ใช้</span><span></span></div>
        {rows}
      </div>
      <p>แต่ละช่วงเปิดเป็นโมเดลแยกกัน เลือก “ข้อมูลโมเดล” ในหน้า 3D เพื่อดูจำนวนภาพและเวลาของช่วงนั้น</p>
    </section>
    <section class="columns" id="timing">
      <div class="card"><h2>เวลาแต่ละขั้นตอน</h2>{clocks}
        <p>เวลาตั้งแต่เริ่มรวมการเตรียมไฟล์ การรอคิวและการทดลองซ้ำ เวลาทำงานจริงนับเฉพาะงานของโมเดลที่แสดง
        ตั้งแต่เตรียมภาพจนบันทึกผลและรวมวิดีโอ โดยนับเวลาที่ซ้อนกันครั้งเดียว</p>
        <p>แถบแสดงเวลาสะสมของแต่ละขั้น บางงานทำพร้อมกัน จึงไม่ควรบวกเวลารายขั้นเป็นเวลารวม</p>
        {_stages(summary.get("stage_seconds", {}))}
      </div>
      <div class="card"><h2>จำนวนภาพและการวัดผล</h2>{counts}
        <p>คัดภาพ {info["fps"]:g} จังหวะต่อวินาที กล้อง 360° หนึ่งจังหวะฉายเป็นภาพได้หลายทิศ</p>
        <p>จังหวะหลักนับแต่ละเวลาครั้งเดียว จำนวนภาพฝึกรวมภาพบริเวณรอยต่อที่อาจใช้ในหลายช่วง
        ภาพทดสอบมีส่วนในการหาตำแหน่งกล้อง แต่กันออกจากการฝึกสีและการคำนวณความลึกจากภาพคู่</p>
        <p>PSNR และ SSIM ยิ่งสูงยิ่งใกล้ภาพทดสอบ ควรเทียบเมื่อใช้ชุดภาพและความละเอียดเดียวกัน</p>{reuse}
      </div>
    </section>"""
    back = (
        '<a class="link" href="../index.html">ทุกเส้นทาง</a>'
        if report.get("library")
        else ""
    )
    return _write(directory, title, body, back + _drive(report))


def write_library(directory: Path, clips: list[dict]):
    cards = []
    for clip in clips:
        key, report = _id(clip["id"]), clip["report"]
        cover = _cover(directory / key, report["sections"])
        url = f"{key}/index.html"
        image = (
            f'<a class="cover" tabindex="-1" aria-hidden="true" href="{url}">'
            f'<img alt="" src="{cover}"></a>'
            if cover
            else ""
        )
        cards.append(f"""<article class="card">{image}<div>
          <h2>เส้นทาง {key} <em>{len(report["sections"])} ช่วง</em></h2>
          {_intro(report["source"])}{_progress(report)}{_overview(report)}
          <nav><a class="button primary" href="{url}">ดูเส้นทาง {key} →</a>{_drive(report)}</nav>
          </div></article>""")
    title = "เส้นทาง 3 มิติ"
    body = f'<h1>{title}</h1><section class="library">{"".join(cards)}</section>'
    if any(clip["report"]["source"].get("cached") for clip in clips):
        body += "<p>เส้นทางที่ใช้ค่ากล้องเดิมไม่รวมเวลาปรับเทียบครั้งก่อน จึงเทียบเวลาทั้งกระบวนการโดยตรงไม่ได้</p>"
    compare = ""
    if (directory / "comparison.html").is_file():
        compare = '<a class="link" href="comparison.html">เทียบ Mac และ Colab →</a>'
    return _write(directory, title, body, compare)
