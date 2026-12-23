// Shared by the Studio job dialog and the standalone WebGL viewer. Input is a
// small allowlist of counts and observed durations, never the raw split file.
const labels = {
  train_coarse: "ฝึกรอบแรก · 768 px", train_native: "ฝึกละเอียด · 1,920 px",
  process_overhead: "เริ่มและปิดโปรแกรมฝึก",
  pose_position: "SfM · คำนวณตำแหน่งเริ่มต้น", pose_adjustment: "SfM · ปรับกล้องและจุด 3D",
  pose_tracks: "SfM · เชื่อมจุดระหว่างภาพ", pose_rotation: "SfM · ประมาณมุมกล้อง",
  pose_retriangulation: "SfM · คำนวณจุดและปรับละเอียด",
  shared_preparation: "เตรียมภาพและคู่ภาพร่วม", project_views: "ฉายจุดลงกล้องเสมือน",
  train_x4: "เทรนและเรนเดอร์มุมทดสอบ", rig: "ตั้งค่าชุดกล้อง",
  train_preview: "เทรน ประเมิน และเรนเดอร์",
  prepare: "เตรียมภาพและความลึก", train: "เทรนโมเดล", refine: "ปรับผิวและประเมินผล",
  export: "ส่งออกโมเดล", load_prepared: "โหลดชุดภาพที่เตรียมไว้",
  export_mac: "ส่งออกและตรวจพรีวิว", load: "โหลดและถอดรหัสภาพฝึก",
  input: "เตรียมไฟล์วิดีโอ", setup: "เตรียมระบบ", decode: "ถอดรหัสวิดีโอ",
  extract: "ดึงเฟรมจากวิดีโอ", "extract-software": "ดึงเฟรมด้วย CPU",
  sharp_selection: "เลือกภาพที่คมชัด", decode_and_sharp_selection: "ถอดรหัสและเลือกภาพ",
  sfm_images: "เตรียมภาพสำหรับ SfM", prepare_sfm: "เตรียมภาพสำหรับ SfM",
  factory_rig: "อ่านค่าปรับเทียบกล้อง", set_rig: "จัดตำแหน่งเลนส์",
  person_masks: "สร้างหน้ากากคน", mask_people: "ตรวจและบังคน", distant: "ตรวจคนระยะไกล",
  "merge-masks": "รวมหน้ากาก", "distant-tracks": "ติดตามคนระยะไกล",
  feature_extraction: "หาจุดเด่นในภาพ", features: "หาจุดเด่นในภาพ",
  "feature-filter": "กรองจุดเด่น", rig_configuration: "ตั้งค่าชุดกล้อง",
  "rig-retrieval": "ค้นหาคู่ภาพรอบเส้นทาง", feature_matching: "จับคู่ภาพ", match: "จับคู่ภาพ",
  mapping: "หาตำแหน่งกล้อง · SfM", map: "หาตำแหน่งกล้อง · SfM", sfm: "หาตำแหน่งกล้อง · SfM",
  global_mapping: "หาตำแหน่งกล้อง · Global", incremental_mapping: "หาตำแหน่งกล้อง · Incremental",
  incremental_cpu: "กู้ตำแหน่งกล้องด้วย CPU", ceres_probe: "ทดสอบตัวแก้สมการ",
  rescue_mapping: "กู้ตำแหน่งกล้อง", rescue_matching: "จับคู่ภาพเพิ่มเติม",
  calibrate: "ปรับเทียบกล้อง", triangulate: "หาจุดสามมิติ", "joint-adjustment": "ปรับกล้องและจุดร่วมกัน",
  "refine-lenses": "ปรับค่าเลนส์", undistort: "แก้ภาพบิดเบี้ยว", undistortion: "แก้ภาพบิดเบี้ยว",
  "undistort-masks": "แก้ความบิดเบี้ยวของหน้ากาก", projection: "แปลงมุมมอง",
  "project-images": "แปลงมุมภาพ 360°", "project-model": "ฉายจุดลงกล้องเสมือน",
  stereo: "คำนวณความลึก", stereo_seeds: "วัดความลึกด้วยภาพคู่", add_seeds: "เพิ่มจุดเริ่มต้น",
  observations: "อ่านภาพความละเอียดสูง", training: "เทรนรอบแรก", "detail-seeds": "เพิ่มจุดรายละเอียด",
  detail: "เทรนเก็บรายละเอียด", train_loop: "รอบคำนวณระหว่างเทรน",
  "stereo-audit": "ตรวจความลึก", refine_x4: "ปรับผิวโมเดล", "repair-comparison": "ตรวจผลหลังซ่อมผิว",
  comparison: "เปรียบเทียบภาพทดสอบ", display: "ปรับการแสดงผล", "render-audit": "ตรวจภาพเรนเดอร์",
  render_flight: "เรนเดอร์วิดีโอพรีวิว", render: "เรนเดอร์พรีวิว", evaluate: "ประเมินผล",
  viewer: "สร้างตัวดู 3D", offline: "สร้างไฟล์ดูออฟไลน์", "preview-audit": "ตรวจวิดีโอพรีวิว",
  save_model: "บันทึกโมเดล", save_viewer: "บันทึกตัวดู 3D",
  reframe: "ปรับมุมกล้องและเรนเดอร์ใหม่", save_reframe: "สร้างและบันทึกพรีวิวใหม่",
  "revisit-audit": "ตรวจเส้นทางซ้ำ", "revisit-retrieval": "ตรวจหาเส้นทางซ้ำ",
  "resection-verification": "ตรวจตำแหน่งกล้องซ้ำ", resection: "กู้ตำแหน่งกล้อง",
  "resection-fit": "ปรับตำแหน่งที่กู้ได้", "parallax-filter": "กรองความต่างมุมมอง",
  "bridge-prepare": "เตรียมภาพเสริม", "bridge-rig": "ตั้งค่าเลนส์ภาพเสริม",
  "bridge-holdout": "ทดสอบภาพเสริม", "bridge-features-a": "หาจุดเด่นภาพเสริมเลนส์ A",
  "bridge-features-b": "หาจุดเด่นภาพเสริมเลนส์ B",
};
const priority = new Set(["extract", "decode", "mapping", "map", "sfm", "global_mapping", "incremental_mapping",
  "stereo", "stereo_seeds", "train", "training", "detail", "train_loop", "render", "render_flight", "evaluate"]);
const number = new Intl.NumberFormat("th-TH", { maximumFractionDigits: 3 });
const valid = value => Number.isFinite(value) && value >= 0;
const count = value => Number.isSafeInteger(value) && value >= 0;
const secondsText = seconds => number.format(seconds) + " วินาที";

export function stageLabel(id) {
  if (Object.hasOwn(labels, id)) return labels[id];
  const match = /^(bridge|epipolar|revisit|parallax)-(.+)$/.exec(id);
  if (match && Object.hasOwn(labels, match[2])) {
    const scope = {bridge: "ภาพเสริม", epipolar: "แนวอีพิโพลาร์", revisit: "เส้นทางซ้ำ", parallax: "มุมมองต่างกัน"};
    return labels[match[2]] + " · " + scope[match[1]];
  }
  if (/^bridge-global-\d+$/.test(id)) return "หาตำแหน่งภาพเสริม · Global";
  if (/^bridge-tri-\d+$/.test(id)) return "คำนวณจุดจากภาพเสริม";
  return id.replaceAll("_", " ");
}

export function elapsedText(value) {
  if (!valid(value)) return "";
  if (value < 60 && Math.round(value * 100) < 6000) {
    if (value > 0 && value < 0.01) return "<0.01 วิ";
    return number.format(Math.round(value * 100) / 100) + " วิ";
  }
  const seconds = Math.round(value);
  const h = Math.floor(seconds / 3600), m = Math.floor(seconds / 60) % 60;
  return [h && h + " ชม.", m && m + " นาที", seconds % 60 && seconds % 60 + " วิ"].filter(Boolean).join(" ");
}

export function measuredStages(rows) {
  return Array.isArray(rows) ? rows.filter(r => r && typeof r.id === "string" && valid(r.seconds)) : [];
}

export function captureBreakdown(data, camera) {
  const c = data.counts || {};
  const x4 = (data.camera || camera) === "x4";
  const unit = x4 ? "จังหวะ" : "เฟรม";
  const entries = [];
  const row = (label, n, suffix = "ภาพ") => {
    if (count(n)) entries.push([label, number.format(n) + " " + suffix]);
  };
  if (c.candidateCaptures !== c.sampledCaptures) row("ตัวอย่างก่อนคัด", c.candidateCaptures, unit);
  if (count(c.sampledCaptures) && count(c.registeredCaptures)) {
    entries.push(["จัดตำแหน่งกล้องได้", number.format(c.registeredCaptures) + " / " +
      number.format(c.sampledCaptures) + " " + unit]);
  } else {
    row("คัดมาจากวิดีโอ", c.sampledCaptures, unit);
    row("จัดตำแหน่งกล้องได้", c.registeredCaptures, unit);
  }
  row(x4 ? "ภาพจากกล้องเสมือน" : "ภาพที่ลงทะเบียน", c.totalViews);
  if (c.maskedViews > 0) row("ภาพที่ถูกบังทั้งหมด", c.maskedViews);
  if (x4) row("จังหวะที่กันไว้ทดสอบ", c.withheldCaptures, unit);
  row("ภาพที่วัดคุณภาพหลังเทรน", c.scoredViews);
  row("ภาพทดสอบโมเดลที่เลือก", c.testViews);
  return entries;
}

function make(tag, cls, text) {
  const el = document.createElement(tag);
  el.className = cls;
  if (text !== undefined) el.textContent = text;
  return el;
}

function heading(title) {
  return make("h3", "process-heading", title);
}

function rowsOfTime(stages, largest) {
  const list = make("ul", "process-times");
  for (const {id, seconds, device} of stages) {
    const row = make("li", "process-time");
    const label = make("span", "", stageLabel(id));
    if (device) label.append(make("small", "process-device", device));
    const track = make("span", "process-track");
    const meter = make("span", "process-fill");
    meter.style.width = (largest ? 100 * seconds / largest : 0) + "%";
    track.append(meter);
    const time = make("span", "process-duration", elapsedText(seconds));
    time.title = secondsText(seconds);
    row.append(label, track, time);
    list.append(row);
  }
  return list;
}

function timingList(root, stages, title) {
  if (!stages.length) return;
  root.append(heading(title));
  const largest = Math.max(...stages.map(row => row.seconds));
  const short = stages.length <= 9;
  const visible = stages.filter(r => short || priority.has(r.id));
  const rest = stages.filter(r => !short && !priority.has(r.id));
  if (visible.length) root.append(rowsOfTime(visible, largest));
  if (rest.length) {
    const more = make("details", "process-more");
    const summary = make("summary", "", "ขั้นตอนอื่นอีก " + number.format(rest.length) + " รายการ");
    more.append(summary, rowsOfTime(rest, largest));
    root.append(more);
  }
}

export function renderProcessing(container, data, camera) {
  const counts = data?.counts || {};
  const main = measuredStages(data?.stages).map(row => {
    if (data.combinedPreview && row.id === "train") return {...row, id: "train_preview"};
    if (data.source === "mac" && row.id === "export") return {...row, id: "export_mac"};
    return row;
  });
  const details = measuredStages(data?.details);
  const elapsed = data?.elapsedSeconds;
  const breakdown = captureBreakdown(data || {}, camera);
  const hasCount = count(counts.trainViews) || count(counts.withheldViews) || breakdown.length;
  container.hidden = !hasCount && !main.length && !details.length && !valid(elapsed);
  container.replaceChildren();
  if (container.hidden) return;
  const metrics = make("div", "process-metrics");
  const showMetric = (label, value, title) => {
    const item = make("div", "process-metric");
    item.append(make("span", "", label), make("strong", "", value));
    if (title) item.title = title;
    metrics.append(item);
  };
  if (count(counts.trainViews)) showMetric("ใช้เทรน", number.format(counts.trainViews) + " ภาพ");
  if (count(counts.withheldViews)) showMetric("กันไว้ทดสอบ", number.format(counts.withheldViews) + " ภาพ");
  if (valid(elapsed)) showMetric("เวลาประมวลผล", elapsedText(elapsed), secondsText(elapsed));
  else if (data.archive && valid(data.recordedTrainingSeconds)) {
    showMetric("เวลาฝึกเดิม", elapsedText(data.recordedTrainingSeconds), secondsText(data.recordedTrainingSeconds));
  }
  if (metrics.childElementCount) container.append(metrics);
  if (breakdown.length) {
    const overview = make("div", "process-counts");
    for (const [label, value] of breakdown) {
      const line = make("div", "process-count");
      line.append(make("span", "", label), make("span", "", value));
      overview.append(line);
    }
    container.append(overview);
  }
  if ((data.camera || camera) === "x4" && count(counts.totalViews)) {
    container.append(make("p", "process-note", "กล้อง 360° หนึ่งจังหวะให้ภาพหลายมุม จำนวนภาพจึงมากกว่าจำนวนจังหวะที่ถ่าย"));
  }
  if (data.device || valid(data.clipSeconds)) {
    const note = [data.device, valid(data.clipSeconds) && "ช่วงที่ใช้ " + secondsText(data.clipSeconds)].filter(Boolean);
    container.append(make("p", "process-note", note.join(" · ")));
  }
  if (valid(data.inputSeconds) || valid(data.setupSeconds)) {
    const preparation = [
      valid(data.inputSeconds) && "เตรียมไฟล์ " + elapsedText(data.inputSeconds),
      valid(data.setupSeconds) && "ตั้งค่าระบบ " + elapsedText(data.setupSeconds),
    ].filter(Boolean);
    container.append(make("p", "process-note", "ก่อนเริ่มประมวลผล · " + preparation.join(" · ")));
  }
  if (data.archive && count(data.evaluationSize)) {
    const note = "รุ่นละเอียดเดิม · วัดผลซ้ำที่ " + number.format(data.evaluationSize) +
      " px เวลาที่บันทึกไว้ไม่รวมการแก้ท้องฟ้าภายหลังและการสร้างตัวดูรอบนี้";
    container.append(make("p", "process-note", note));
  }
  timingList(container, main, "เวลาแต่ละขั้นตอน");
  if (data.combinedPreview) container.append(make("p", "process-note", "รอบนี้ไม่ได้จับเวลาเรนเดอร์แยกจากการเทรน"));
  if (data.overlap && (main.length || details.length)) {
    const message = details.length
      ? "เวลางานย่อยอยู่ในขั้นหลักแล้ว บางงานทำพร้อมกัน จึงไม่ควรบวกเวลาซ้ำ"
      : "บางช่วงอาจทำงานพร้อมกัน จึงไม่ควรบวกเวลาของแต่ละขั้นเป็นเวลารวม";
    container.append(make("p", "process-note", message));
  }
  timingList(container, details, "เวลางานย่อย");
  if (!valid(elapsed)) {
    container.append(make("p", "process-note", main.length || details.length
      ? "แสดงเฉพาะขั้นที่บันทึกไว้ ไม่มีเวลารวมของงานนี้" : "งานนี้ไม่ได้บันทึกเวลาแต่ละขั้น"));
  }
}
