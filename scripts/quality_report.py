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
        header = "| ตัวชี้วัด | หลังเทรน | หลังกรองคน | รุ่นที่ส่งออก |\n|---|---:|---:|---:|"
    comparison = read(selection["metrics"] + "/metrics.json")
    audit = read("render-audit.json")
    sampling = read("sampling.json")
    initial = read("colmap-stereo/initialization.json")
    seed_report = "detail-seeds/summary.json"
    detail = read(seed_report) if (work / seed_report).is_file() else {}
    sky = detail.get("sky", {})
    distant = detail.get("farField", {})
    detail_seeds = detail.get("added", 0) - sum(entry.get("added", 0) for entry in (sky, distant))
    filter_report = "filtered-features.json"
    prep = []
    if inputs := record.get("trainingInputs"):
        prep.append(
            f"- ตรวจภาพที่ลงทะเบียน {inputs['photos']:,} ภาพ พร้อมหน้ากาก กล้อง และความลึก "
            f"รวม {inputs['files']:,} ไฟล์ ตรงกับ [รายการก่อนเริ่มเทรน](training-inputs.json)"
        )
    if (work / filter_report).is_file():
        sift = read(filter_report)
        prep.append(
            f"- รอบแรกสกัดจุดเด่นพร้อมกับการตรวจคน ตัดจุดตามหน้ากาก {sift['excluded']:,} จุด "
            f"เหลือ {sift['retained']:,} จุดก่อนจับคู่ภาพ"
        )
    if (work / "silhouette-review.json").is_file():
        review = read("silhouette-review.json")
        prep.append(
            f"- ทวนหน้ากากขนาดใหญ่ {review['candidates']:,} ภาพ "
            f"เปิดใช้พิกเซลต้นฉบับคืนบางส่วนใน {review['releasedViews']:,} ภาพ "
            "[หลักฐานการทวนหน้ากาก](silhouette-review.json)"
        )
        edge = review.get("edgeReview", {})
        if edge.get("checked"):
            prep.append(
                f"- ตรวจคนที่เห็นไม่เต็มตัวบริเวณขอบภาพซ้ำ {edge['checked']:,} ภาพ "
                f"เพิ่มหน้ากากจากรูปร่างที่ตรวจพบใน {edge['extended']:,} ภาพ "
                "ใช้ส่วนเพิ่มเมื่อวัดความลึกและเทรนหลังหาตำแหน่งกล้อง"
            )
    if (work / "sfm/pair-selection.json").is_file():
        pairs = read("sfm/pair-selection.json")
        prep.append(
            f"- เลือกภาพคู่สำหรับหาตำแหน่งกล้องจาก {pairs['captures']:,} จังหวะ "
            f"จับคู่ตามเวลา {pairs['temporal']:,} คู่ และข้ามเลนส์ {pairs['cross']:,} คู่"
        )
    if (work / "sfm/pose-support.json").is_file():
        support = read("sfm/pose-support.json")
        if support["applied"]:
            before, after = support["before"], support["after"]
            check = support["validation"]
            prep.append(
                f"- ใช้ภาพคู่จากต้นฉบับเพิ่ม {support['extra']['selected']:,} จังหวะเพื่อหาตำแหน่งกล้องเท่านั้น "
                f"กู้ได้จาก {before['captures']:,} เป็น {after['captures']:,} จังหวะ "
                f"ช่วงขาดยาวสุดจาก {before['longestGap']} เหลือ {after['longestGap']} จังหวะ "
                "ตัดภาพเสริมออกก่อนเตรียมข้อมูลเทรน"
            )
            prep.append(
                f"  - ตรวจคู่ภาพที่กันไว้หลังคำนวณเส้นทาง บริเวณเดิม {check['original']['pairs']:,} คู่ "
                f"จุดที่สอดคล้องกันเฉลี่ยต่อคู่ {check['original']['agreement']:.1%} → "
                f"{check['candidate']['agreement']:.1%} ช่วงที่กู้เพิ่ม {check['added']['pairs']:,} คู่ "
                f"เฉลี่ย {check['added']['agreement']:.1%}"
            )
        else:
            prep.append("- ผลการหาตำแหน่งด้วยภาพเสริมยังไม่ผ่านการตรวจ ระบบเก็บเส้นทางจากรอบแรก")
    if motion := sampling.get("motionSampling"):
        prep.append(
            f"- เมื่อพบการเคลื่อนที่มาก ระบบเพิ่มภาพจาก {motion['initialSelected']:,} "
            f"เป็น {sampling['selected']:,} เฟรม โดยอ่านต้นฉบับที่ {motion['rate']:g} เฟรมต่อวินาที "
            f"การเคลื่อนที่สะสมระหว่างภาพที่เปอร์เซ็นไทล์ 90 ลดจาก {motion['initialSpacing']:.1%} "
            f"เป็น {motion['spacing']:.1%} ของความกว้างภาพ [หลักฐานการคัดเฟรม](sampling.json)"
        )
    if (work / "loop-closure.json").is_file():
        review = read("loop-closure.json")
        decision = "ใช้รอบตรวจซ้ำ" if review["accepted"] else "คงรอบแรก"
        prep.append(
            f"- ตรวจการกลับมาเห็นบริเวณเดิมจากภาพต่างเวลา ระบบเลือก{decision} "
            "[หลักฐานการเลือกเส้นทาง](loop-closure.json)"
        )
        if review["accepted"] and review.get("selected") == "resection":
            measured = review["resection"]
            prep.append(
                f"  - ตรวจเรขาคณิตซ้ำ {measured['recheckedPairs']:,} คู่ภาพ "
                f"ใช้กล้องที่ระบุได้ {measured['anchors']:,} ตำแหน่งเป็นจุดอ้างอิง "
                f"และปรับกล้องที่อาศัยจุดไกล {len(measured['distantRefit']):,} ตำแหน่ง "
                "โดยทวนกับพิกัดภาพจริงหลังปรับ"
            )
        if not review["accepted"] and "validation" in review["original"]:
            unchanged = review["original"]["validation"]["revisits"]
            if unchanged["pairs"]:
                prep.append(
                    f"  - เส้นทางที่เก็บไว้มีจุดสอดคล้องกันเฉลี่ย {unchanged['agreement']:.1%} "
                    f"จากภาพห่างกัน {unchanged['pairs']:,} คู่ที่กันไว้ตรวจ"
                )
        if review["accepted"] and "validation" in review.get("candidate", {}):
            for key, label in (("local", "ภาพใกล้กัน"), ("revisits", "ภาพห่างกัน")):
                old = review["original"]["validation"][key]
                new = review["candidate"]["validation"][key]
                if new["pairs"]:
                    prep.append(
                        f"  - {label} {new['pairs']:,} คู่ที่กันไว้ตรวจการจับคู่ "
                        f"สัดส่วนจุดที่สอดคล้องกับตำแหน่งกล้องเฉลี่ยต่อคู่ "
                        f"รอบแรก {old['agreement']:.1%} รอบตรวจซ้ำ {new['agreement']:.1%}"
                    )
    if (work / "detail/split.json").exists():
        split = read("detail/split.json")
        if "stereoTrainingViews" in split:
            prep.append(
                f"- ในช่วงเก็บรายละเอียด ใช้ความลึกจากภาพฝึก {split['stereoTrainingViews']:,} มุม "
                "โดยกันจังหวะตัดสินใจและรายงานออก"
            )
    plan = read("schedule.json")
    if (work / "registration.json").is_file():
        registration = read("registration.json")
        chosen_path = registration["selected"]
        chosen = registration["candidates"][chosen_path]
        if isolated := chosen.get("removedIsolated"):
            prep.append(
                f"- ข้าม {len(isolated):,} ตำแหน่งที่กระโดดออกแล้วกลับมาโดยมีจุดรองรับข้างเดียว "
                f"ภาพก่อนและหลังเห็นจุดร่วมกันอย่างน้อย {min(v['sharedAcross'] for v in isolated.values()):,} จุด "
                "ระบบคงช่องว่างของตำแหน่งที่ข้ามไว้"
            )
        minimum = chosen.get("minimumLandmarks")
        if minimum is not None:
            prep.append(
                f"- ทุกตำแหน่งกล้องที่ใช้มีจุดสามมิติรองรับอย่างน้อย {minimum:,} จุด "
                "[ผลตรวจตำแหน่ง](registration.json)"
            )
        recovery = registration.get("relocalization")
        if recovery and chosen_path.endswith("relocalized"):
            evidence = recovery["evidence"]
            prep.append(
                f"- พบ {len(evidence['removedLowSupport']):,} เฟรมที่มีจุดรองรับน้อยในรอบแรก "
                f"จึงตรวจคู่ภาพซ้ำ {recovery['pairs']:,} คู่และคำนวณตำแหน่งกล้องใหม่จากจุดที่จับคู่ได้"
            )
    if (work / "sfm/lens-review.json").is_file():
        lens = read("sfm/lens-review.json")
        if lens["applied"]:
            rows = [
                f"เลนส์ {name.upper()} {lens['before'][name]['median']:.3f} → "
                f"{lens['after'][name]['median']:.3f} px"
                for name in ("a", "b")
            ]
            prep.append(
                f"- ตรวจค่าความโค้งของเลนส์กับจุด {lens['reservedTracks']:,} จุดที่กันไว้ "
                "ค่าคลาดเคลื่อนมัธยฐานของการฉายกลับบนภาพ 1,600 px "
                + " และ ".join(rows)
                + " [ผลการสอบเทียบ](sfm/lens-review.json)"
            )
        else:
            prep.append("- คงค่าจากโรงงาน [ผลตรวจค่าความโค้งของเลนส์](sfm/lens-review.json)")
    if plan.get("original_views"):
        native = read("observations/summary.json")
        sensors = " และ ".join(
            " × ".join(map(str, stream["sensor"])) for stream in native["streams"]
        )
        prep.append(
            f"- อ่านต้นฉบับขนาด {sensors} px อีกครั้ง ยืนยันเลขเฟรมและเวลาถ่ายก่อนสร้างภาพ "
            f"{native['width']} × {native['height']} px จำนวน {native['views']:,} ภาพ "
            "ตรวจไฟล์กับ [รายการภาพและค่าแฮช](observations/manifest.json)"
        )
    elif plan.get("detail_budget"):
        prep.append("- ข้อมูลเวลาเฟรมไม่ครบ จึงใช้ภาพที่ปรับเทียบได้ตามความละเอียดเดิม")
    if sky.get("added"):
        prep.append(
            f"- แยกจุดท้องฟ้าที่อยู่ใกล้กับชั้นท้องฟ้าเดิมรวม {sky['removed']:,} จุด "
            f"ใช้สีและทิศทางจากภาพฝึก {sky['trainingViews']} มุม "
            f"เป็นจุดตั้งต้นฉากไกล {sky['added']:,} จุด ระยะของท้องฟ้าเป็นค่าประมาณ"
        )
        if clear := sky.get("clearRays"):
            prep.append(
                f"- ใช้ทิศที่เห็นท้องฟ้าซ้ำจากภาพฝึก {clear['views']:,} มุม เพื่อลดจุดบังใกล้กล้อง "
                "เว้นตำแหน่งที่มีความลึกอ้างอิง"
            )
    if distant.get("added"):
        prep.append(
            f"- ใช้ภาพฝึก {distant['views']} มุมจับคู่ฉากไกลได้ {distant['tracks']:,} ตำแหน่ง "
            f"ได้จุดตั้งต้น {distant['added']:,} จุด แต่ละจุดมีสีสอดคล้องกันอย่างน้อย {distant['minSupport']} จังหวะ "
            "ระยะของวัตถุไกลที่มีการเลื่อนน้อยเป็นค่าประมาณ"
        )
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
        "repaired": "คงการลบคนและข้ามการปรับความลึกเพิ่มเติม",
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
    if edges := initial.get("observedEdges"):
        proof = record["measuredEdges"]
        prep.append(
            f"- ตรวจขอบคนจากภาพฝึก {edges['observations']:,} ภาพ เก็บพิกเซลจริงที่กรอบเดิมบังไว้ "
            f"{edges['releasedPixels']:,} พิกเซลจาก {edges['releasedViews']:,} มุม รวมมุมที่ซ้อนกัน"
        )
        if proof["tracks"]:
            prep.append(
                f"- ตรวจจุดสามมิติรอบขอบคน {proof['tracks']:,} จุดจากอย่างน้อย 3 จังหวะต่อจุด "
                f"ตรวจสีต้นทางและการฉายกลับ {proof['checkedObservations']:,} ตำแหน่ง "
                f"คลาดเคลื่อนสูงสุด {proof['maxReprojectionErrorPx']:.3f} px บนภาพตรวจ 576 × 576 px "
                f"ใช้เป็นจุดเริ่มต้น {edges['added']:,} จุด "
                "[บันทึกผล](occlusion-observations/proof.json)"
            )
        if proof["verifiedSeeds"]:
            prep.append(
                "- [เปิดภาพต้นทาง 3 มุมของจุดเริ่มต้นแต่ละจุด](observation-proof.html) "
                "ดูเฉพาะบริเวณที่ตรวจสอบแล้วบนภาพฝึกก่อนเทรน"
            )
    if patches.get("protectedByTracks"):
        prep.append(
            f"- เก็บจุดที่มีหลักฐานจากภาพจริงใกล้ขอบคนไว้ {patches['protectedByTracks']:,} จุดระหว่างกรอง"
        )
    if (work / "source-review.html").is_file():
        prep.append(
            "- [เทียบภาพจริงกับโมเดลที่มุมเดียวกัน](source-review.html) "
            "ใช้ภาพที่กันไว้รายงานผล ลายเฉียงระบุส่วนที่ไม่มีภาพอ้างอิงในมุมนั้น"
        )
    if (work / "display.json").is_file():
        display = read("display.json")
        if display["grids"]:
            prep.append(
                f"- ระบบเลือกการกรองจุดขนาดเล็กจากภาพชุดเลือกค่า {len(display['views'])} มุม "
                "ใช้ค่าเดียวกันในตัวดูฉาก ภาพตัวอย่าง และวิดีโอ "
                "[ผลการวัดก่อนส่งออก](display.json)"
            )
    if refinement.get("limitedVeils"):
        prep.append(
            f"- จำกัดความทึบของจุดกว้างใกล้แนวเดินที่ไม่มีหลักฐานผิวรองรับ "
            f"{refinement['limitedVeils']:,} จุดในการทดสอบปรับผิว"
        )
    removal = record["removal"]
    prepared = "".join(row + "\n" for row in prep)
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
    notes.append("ระบบไม่คัดลอกวัตถุอื่นหรือสร้างส่วนที่ถูกบังตลอด พื้นที่ที่ไม่มีหลักฐานอาจโปร่ง ขาด หรือไม่คม")
    if sky.get("added") or distant.get("added"):
        notes.append("ฉากไกลใช้ทิศทางและสีที่สังเกตได้ ระยะจริงของท้องฟ้าและวัตถุไกลมากยังไม่แน่นอน")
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
    harmonics = ""
    if checks.get("spzSHBits") == 8:
        harmonics = (
            f"\n\nSPZ เก็บค่าสีที่เปลี่ยนตามมุมมองด้วยความละเอียด 8 บิตต่อสัมประสิทธิ์ "
            f"เมื่อถอดรหัสแล้วเทียบกับโมเดล ค่าสัมประสิทธิ์มี RMSE {number(checks['shRMSE'], 6)} "
            f"มี {checks['shOutsideRange']:,} ค่าที่อยู่นอกช่วง ±127/128"
        )
    return f"""# ผลตรวจฉากที่ระบบสร้างอัตโนมัติ

**{source}** · {"Insta360 X4 360°" if auto["camera"] == "x4" else "กล้องปกติ"} · ต้นฉบับ {duration:.2f} วินาที

ระบบเลือก **{chosen}** ได้โมเดล {model["splats"]:,} จุด เทรนขั้นสุดท้ายที่ {dims} px

## จากต้นฉบับถึงโมเดล

- ระบบพิจารณา {sampling["sampled"]:,} จังหวะ คัด {times["sampled"]:,} จังหวะ และจัดตำแหน่งกล้องได้ {times["registered"]:,} จังหวะ ค่าคลาดเคลื่อนการฉายจุดเฉลี่ย {precision}
{prepared}- จุดตั้งต้นจากการจับคู่ {initial["sparse"]:,} จุด เพิ่มจากสเตอริโอ {initial["added"]:,} จุด และจากฉากหลังไกล {(initial.get("sky") or {}).get("seeds", 0):,} จุด
- ก่อนเทรนความละเอียดสูงเพิ่มจุดตามลายพื้นผิวที่มีความลึกสนับสนุน {detail_seeds:,} จุด วางตามแนวผิวได้ {detail.get("oriented", 0):,} จุด
- ขั้นปรับผิวที่เลือกทดลองลดความทึบ {attenuated:,} จุด ในจำนวนนี้มีจุดโปร่งขนาดใหญ่ใกล้แนวกล้อง {near_camera:,} จุด ตัวเลขนี้นับก่อนเทรนปรับผิว
- พบคนที่บังพื้นที่เดิมจากหลายมุม {auto["detectedVolumes"]:,} บริเวณ ตัดออก {removal["removed"]:,} จุดจาก {removal["inputSplats"]:,} จุด
- ขั้นกรองคนลบจุดได้อย่างเดียว ตรวจเทียบ {removal["attributesPerSplat"]} ค่าต่อจุด ครบ {removal["retained"]:,} จุดที่เหลือ ตรงกันทุกบิต [หลักฐาน](removal-proof.json) ขั้นเทรนปรับผิวหลังจากนั้นยังปรับพารามิเตอร์ของจุดเดิมได้ตามภาพฝึกและสเตอริโอ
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

ตรวจ PLY ทั้ง {checks["points"]:,} จุด จุดละ {params} ค่า ตรงกับโมเดลที่เลือกทุกค่า เมื่อบีบอัด PLY ซ้ำได้ไฟล์ตรงกับ SPZ ที่ส่งออกทุกไบต์ ตำแหน่งหลังถอดรหัส SPZ คลาดเคลื่อนสูงสุด {compressed} หน่วยตามแกนพิกัดฉาก{harmonics}

ตรวจภาพย่อ {checks["views"]} ภาพ เทียบข้อมูลโมเดลและภาพย่อในไฟล์ออฟไลน์ และถอดรหัสวิดีโอ {video["width"]} × {video["height"]} px จำนวน {video["nb_frames"]} เฟรม

- SHA-256 ต้นฉบับ `{digest}`
- Git `{commit}`
- SHA-256 ชุดโค้ด `{record["code"]["sha256"]}`
- ลายนิ้วมือโค้ดตอนเริ่มและจบงาน{stable} ดู [หลักฐานพร้อมค่าแฮชของไฟล์](provenance.json)

## ข้อจำกัดของงานนี้

{notes}
"""
