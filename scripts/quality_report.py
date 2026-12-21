"""Create an inspection report from measured evidence during publication."""

import html
import json


def number(value, places=2, unit=""):
    if value is None:
        return "ไม่มีข้อมูล"
    return f"{value:,.{places}f}{unit}"


def flagged(observation):
    return observation.get("bodies", 0) > 0 or observation.get("tilePeople", 0) > 0


def assessment(metric, test, after_repair=None):
    """Display absence of a metric explicitly on short clips."""
    keys = {
        "psnr": ("PSNR", 3, " dB"),
        "ssim": ("SSIM", 5, ""),
        "aligned_edge_fraction": ("ความสอดคล้องของขอบ", 4, ""),
        "too_near_percent": ("ผิวใกล้เกิน 20%", 3, "%"),
        "too_far_or_missing_percent": ("ผิวไกลเกิน 20% หรือหาย", 3, "%"),
    }
    label, prec, unit = keys[metric]
    scores = [number(test[stage].get(metric), prec, unit) for stage in ("baseline", "enhanced")]
    if after_repair is not None:
        scores.insert(1, number(after_repair.get(metric), prec, unit))
    return "| " + " | ".join([label, *scores]) + " |"


def distance_table(test):
    before = test["baseline"].get("region_psnr", {})
    after = test["enhanced"].get("region_psnr", {})
    rows = []
    for key, text in (("near", "ใกล้"), ("middle", "กลาง"), ("far", "ไกล")):
        if key in before and key in after:
            item = after[key]
            rows.append(
                f"| {text} | {item['views']} | {item['pixels']:,} | "
                f"{before[key]['psnr']:.3f} | {item['psnr']:.3f} |"
            )
    if not rows:
        return ""
    header = [
        "### รายละเอียดตามระยะในภาพ",
        "",
        "วัด PSNR จากพิกเซลที่ใช้วัดทั้งสีและความลึกได้ แบ่งระยะในแต่ละมุมที่เปอร์เซ็นไทล์ 20 และ 60 จากนั้นรวมความคลาดเคลื่อนกำลังสองตามจำนวนพิกเซลในแต่ละกลุ่ม ใช้เพื่อรายงานเท่านั้น",
        "",
        "| ระยะ | มุม | พิกเซล | ก่อนปรับผิว (dB) | รุ่นที่ส่งออก (dB) |",
        "|---|---:|---:|---:|---:|",
    ]
    return "\n".join(header + rows) + "\n"


def quality_report(work, record, meta):
    def read(name):
        return json.loads((work / name).read_text())

    times = read("timings.json")
    selection = read("selection.json")
    test = selection["test"]
    # For scenes with occlusion repair, report both changes, from the raw
    # trained model to its repaired version, then from there to the depth refit.
    after_repair = None
    header = "| ตัวชี้วัด | หลังเทรน | รุ่นที่ส่งออก |\n|---|---:|---:|"
    scored = test
    if selection.get("repairMetrics") and selection["checkpoint"] != "repaired":
        repair = read(selection["repairMetrics"] + "/metrics.json")["test"]
        if repair["times"] != test["times"] or repair["rgb_views"] != test["rgb_views"]:
            raise ValueError("Inconsistent holdout times in the repair and depth evaluations")
        scored = dict(test, baseline=repair["baseline"])
        after_repair = test["baseline"]
        header = "| ตัวชี้วัด | หลังเทรน | หลังซ่อมส่วนบัง | รุ่นที่ส่งออก |\n|---|---:|---:|---:|"
    comparison = read(selection["metrics"] + "/metrics.json")
    audit = read("render-audit.json")
    sampling = read("sampling.json")
    initial = read("colmap-stereo/initialization.json")
    seed_report = "detail-seeds/summary.json"
    detail = read(seed_report) if (work / seed_report).is_file() else {}
    detail_seeds = detail.get("added", 0)
    filter_report = "filtered-features.json"
    prep = []
    if (work / filter_report).is_file():
        sift = read(filter_report)
        prep.append(
            f"- สกัดจุดเด่นพร้อมกับการตรวจคน ตัดจุดตามหน้ากาก {sift['excluded']:,} จุด "
            f"เหลือ {sift['retained']:,} จุดก่อนจับคู่ภาพ"
        )
    if (work / "detail/split.json").exists():
        split = read("detail/split.json")
        if "stereoTrainingViews" in split:
            prep.append(
                f"- ในช่วงเก็บรายละเอียด ใช้ความลึกจากภาพฝึก {split['stereoTrainingViews']:,} มุม "
                "โดยกันจังหวะตัดสินใจและรายงานออก"
            )
    prepared = "".join(row + "\n" for row in prep)
    plan = read("schedule.json")
    model = meta["models"][0]
    auto = meta["automatic"]
    duration = meta["video"]["duration"]
    stats = meta["stats"]
    checks = record["exportChecks"]
    tag = selection["checkpoint"]
    refinement = read(f"{tag}/training_summary.json")
    patches = refinement["occlusionRepair"]
    attenuated = refinement.get("softenedSplats", 0)
    near_camera = refinement.get("nearCameraSplats", 0)
    chosen = {
        "cleanup": "ปรับความลึกเต็มขั้น",
        "balanced": "ปรับความลึกตามระดับที่ผ่านเกณฑ์",
        "repaired": "คงการลบคนและซ่อมพื้นที่ถูกบังโดยข้ามการปรับความลึกเพิ่มเติม",
    }[tag]
    detected = sum(flagged(r["source"]) for r in audit["observations"])
    coverage = comparison.get("depth_coverage_all_withheld_percent")
    precision = number(stats["reprojectionError"], 3, " px")
    dims = " × ".join(map(str, plan["detail"]))
    scan = read("preview-audit.json")
    if scan["inspected"]:
        film = (
            f"ตรวจคนในวิดีโอที่ส่งออก {scan['inspected']:,} เฟรม และตรวจภาพย่อยเพิ่ม {scan['tiled']:,} เฟรม "
            f"ตัวตรวจภาพแจ้งเตือน {scan['flagged']:,} เฟรม พบโครงร่างกับกรอบคนร่วมด้วย {scan['withBody']:,} เฟรม"
        )
    else:
        film = "ไม่สามารถตรวจคนในวิดีโอที่เข้ารหัสได้เนื่องจากโมเดลเสริมไม่พร้อม"
    summary = "\n".join(
        assessment(key, scored, after_repair)
        for key in (
            "psnr",
            "ssim",
            "aligned_edge_fraction",
            "too_near_percent",
            "too_far_or_missing_percent",
        )
    )
    backing = auto.get("estimatedBackgroundSeeds", 0)
    predicted = auto["estimatedFloorSeeds"] + auto["estimatedSurfaceSeeds"] + backing
    selected_mask = selection["selection"]
    source = html.escape(record["source"]["name"]).replace("`", "&#96;")
    digest = record["source"]["sha256"]
    commit = record["code"].get("baseCommit") or "ไม่มีข้อมูล Git"
    stable = "ตรงกัน" if record["codeStable"] else "แตกต่างกัน"
    notes = []
    if scan.get("flagged"):
        seconds = ", ".join(f"{item['seconds']:.2f}" for item in scan["observations"][:6])
        notes.append(
            f"ตัวตรวจภาพแจ้งเตือนในพรีวิวเมื่อ {seconds} วินาที"
            + (" และเวลาอื่นตามบันทึกรายเฟรม" if scan["flagged"] > 6 else "")
            + " สัญญาณนี้อาจเกิดจากวัตถุที่มีรูปร่างคล้ายคน"
        )
    if audit["flagged"]:
        notes.append("ตรวจพบสัญญาณคนในมุม " + ", ".join(audit["flagged"]))
    if not audit.get("tileEngine"):
        notes.append("ไม่มีผลตรวจเพิ่มเติมแบบแบ่งภาพย่อยจาก YOLOX")
    if predicted:
        notes.append("ผิวที่ประมาณจากบริเวณใกล้เคียงอาจต่างจากของจริงในส่วนที่ถูกบังทุกมุม")
    if not test["depth_captures"]:
        notes.append("ไม่มีข้อมูลความลึกเพียงพอในชุดรายงาน")
    if not test["rgb_views"]:
        notes.append("ไม่มีมุมสำหรับวัดความใกล้เคียงกับภาพต้นฉบับในชุดรายงาน")
    notes.append(
        "การตรวจคนใช้ตัวอย่างมุมตามเส้นทางพร้อมมุมที่พบการบังมาก อาจพลาดคนขนาดเล็ก เงา หรือส่วนที่เห็นเพียงบางส่วน"
    )
    notes.append("สีและความคมบริเวณที่เห็นน้อยอาจลดลงเมื่อออกห่างจากแนวถ่าย")
    notes = "\n".join("- " + n for n in notes)
    video = checks["preview"]
    params = checks["matchedParametersPerPoint"]
    compressed = number(checks["maxPositionError"], 7)
    return f"""# ผลตรวจฉากที่ระบบสร้างอัตโนมัติ

**{source}** · {"Insta360 X4 360°" if auto["camera"] == "x4" else "กล้องปกติ"} · ต้นฉบับ {duration:.2f} วินาที

ระบบเลือก **{chosen}** ได้โมเดล {model["splats"]:,} จุด เทรนขั้นสุดท้ายที่ {dims} px

## จากต้นฉบับถึงโมเดล

- ระบบพิจารณา {sampling["sampled"]:,} จังหวะ คัด {times["sampled"]:,} จังหวะ และจัดตำแหน่งกล้องได้ {times["registered"]:,} จังหวะ ค่าคลาดเคลื่อนการฉายจุดเฉลี่ย {precision}
{prepared}- จุดตั้งต้นจากการจับคู่ {initial["sparse"]:,} จุด เพิ่มจากสเตอริโอ {initial["added"]:,} จุด และจากฉากหลังไกล {(initial.get("sky") or {}).get("seeds", 0):,} จุด
- ก่อนเทรนความละเอียดสูงเพิ่มจุดตามลายพื้นผิวที่มีความลึกสนับสนุน {detail_seeds:,} จุด วางตามแนวผิวได้ {detail.get("oriented", 0):,} จุด
- ขั้นปรับผิวที่เลือกทดลองลดความทึบ {attenuated:,} จุด ในจำนวนนี้มีจุดโปร่งขนาดใหญ่ใกล้แนวกล้อง {near_camera:,} จุด ตัวเลขนี้นับก่อนเทรนปรับผิว
- พบปริมาตรที่ต้องซ่อมจากหลักฐานคนซ้ำ {auto["detectedVolumes"]:,} บริเวณ ตัดออกในขั้นซ่อม {auto["removedSplats"]:,} จุด
- เสริมพื้นจากหลายมุม {auto["multiviewFloorSeeds"]:,} จุด ประมาณพื้น {auto["estimatedFloorSeeds"]:,} จุด ผิวอื่น {auto["estimatedSurfaceSeeds"]:,} จุด และช่องโปร่งในพื้นหลัง {backing:,} จุด
- ตรวจจุดประมาณกับภาพฝึก {patches.get("patchViews", 0):,} จังหวะ ปรับสี {patches.get("patchColors", 0):,} จุด ลดความทึบ {patches.get("patchAttenuated", 0):,} จุด สองจำนวนนี้อาจนับจุดเดียวกัน
- ตรวจร่องรอยคนที่มุมเดียวกัน {audit["views"]} มุม ระบบพบสัญญาณคนในต้นฉบับ {detected} มุม และในภาพจากโมเดล {len(audit["flagged"])} มุม ดูรายละเอียดใน [ผลตรวจคน](render-audit.json) และ [ภาพจากมุมที่ตรวจ](render-audit.jpg)
- {film} ดู [ผลตรวจรายเฟรม](preview-audit.json)

## คุณภาพจากจังหวะที่กันไว้

ระบบตัดสินใจจากภาพ {selected_mask["rgb_views"]} มุมและข้อมูลความลึก {selected_mask["depth_captures"]} จังหวะ ตารางนี้ใช้ชุดรายงานแยกต่างหาก มีภาพ {test["rgb_views"]} มุมและความลึก {test["depth_captures"]} จังหวะ การหาตำแหน่งกล้องใช้ภาพร่วมกัน คอลัมน์แรกเป็นโมเดลหลังเทรนในงานนี้ ซึ่งผ่านการกันคนตั้งแต่ต้นแล้ว

{header}
{summary}

ความลึกอ้างอิงมาจากสเตอริโอ พิกเซลที่ใช้ได้คิดเป็น {number(coverage, 2, "%")} ของภาพที่กันไว้ทั้งหมดทั้งชุดตัดสินใจและชุดรายงาน สัดส่วนใกล้หรือไกลเกินเกณฑ์วัดเฉพาะจุดที่มีความลึกอ้างอิง ดู [คะแนนรายมุม]({selection["metrics"]}/metrics.json)

{distance_table(scored)}
## เวลาในระบบ

| ขั้นตอน | วินาที |
|---|---:|
| เตรียมข้อมูลและคำนวณกล้อง | {times["prepareSeconds"]:.2f} |
| เทรน | {times["trainingSeconds"]:.2f} |
| ปรับผิวและประเมิน | {times["refinementAndEvaluationSeconds"]:.2f} |
| เรนเดอร์และส่งออก | {times["exportSeconds"]:.2f} |
| รวม | **{times["totalSeconds"]:.2f}** |

เวลานี้ไม่รวมการอัปโหลด รอคิว และตรวจไฟล์หลังส่งออก

## ผลตรวจไฟล์

ตรวจ PLY ทั้ง {checks["points"]:,} จุด จุดละ {params} ค่า ตรงกับโมเดลที่เลือกทุกค่า เมื่อบีบอัด PLY ซ้ำได้ไฟล์ตรงกับ SPZ ที่ส่งออกทุกไบต์ ตำแหน่งหลังถอดรหัส SPZ คลาดเคลื่อนสูงสุด {compressed} หน่วยตามแกนพิกัดฉาก

ตรวจภาพย่อ {checks["views"]} ภาพ เทียบข้อมูลโมเดลและภาพย่อในไฟล์ออฟไลน์ และถอดรหัสวิดีโอ {video["width"]} × {video["height"]} px จำนวน {video["nb_frames"]} เฟรม

- SHA-256 ต้นฉบับ `{digest}`
- Git `{commit}`
- SHA-256 ชุดโค้ด `{record["code"]["sha256"]}`
- ลายนิ้วมือโค้ดตอนเริ่มและจบงาน{stable} ดู [หลักฐานพร้อมค่าแฮชของไฟล์](provenance.json)

## ข้อจำกัดของงานนี้

{notes}
"""
