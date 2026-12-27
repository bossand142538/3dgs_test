import { videoSample } from "./video-sample.js";
import { estimateInputs } from "./clip-estimate.js";
import { presets, scenePreset, samplingBounds } from "./quality-modes.js";
import { showNewJob, sizeText } from "./gallery.js";

const el = id => document.getElementById(id);
fetch("/api/walks").then(r=>r.json()).then(names=>{
  el("walks").hidden = !names.length;
}).catch(()=>{});
const mode = () => document.querySelector('input[name="mode"]:checked').value;
const create = el("create");
let sourceType = "normal";
let file, busy = false;
let capacity, movieSeconds, manualRate = false;
function applyMode() {
  const config = presets[sourceType];
  const { rate, resolution, resolutions, help } = scenePreset(sourceType, mode());
  el("mode-help").textContent = help;
  manualRate = false;
  el("frame-rate").value = rate;
  el("frame-rate").setCustomValidity("");
  el("resolution").replaceChildren(...resolutions.map(px => new Option(`${px} px`, px)));
  el("resolution").value = resolution;
  el("count-label").textContent = config.countLabel;
  el("resolution-label").textContent = sourceType === "x4" ? "ความละเอียดต่อมุม" : "ด้านยาวสูงสุด";
  updateRateHint();
}
function applySource(type) {
  sourceType = type;
  applyMode();
}
applySource(sourceType);
el("scene-mode").addEventListener("change", applyMode);
el("resolution").addEventListener("change", updateRateHint);

function message(value = "", error = false) {
  el("feedback").textContent = value;
  el("feedback").hidden = !value;
  el("feedback").classList.toggle("error", error);
}

function clearFile() {
  file = null;
  capacity = movieSeconds = undefined;
  el("storage-detail").hidden = el("storage-warning").hidden = true;
  el("clip").removeAttribute("src");
  el("clip").load();
  el("submit").disabled = true;
}

async function pickVideo(dropped) {
  if (busy) return;
  busy = true;
  for (const id of ["choose", "change", "submit", "cancel"]) el(id).disabled = true;
  try {
    const headers = { "X-Studio-Picker": "1" };
    if (dropped) {
      if (!dropped.size) throw new Error("ไฟล์นี้ไม่มีข้อมูล");
      headers["X-Video-Name"] = encodeURIComponent(dropped.name);
      headers["X-Video-Size"] = String(dropped.size);
      headers["X-Video-Sample"] = await videoSample(dropped.size,
        (offset, length) => dropped.slice(offset, offset + length).arrayBuffer());
    }
    const response = await fetch(dropped ? "/api/drop-video" : "/api/pick-video", { method: "POST", headers });
    const selected = await response.json();
    if (!response.ok) throw new Error(selected.error);
    if (selected) selectFile(selected);
  } catch (e) {
    invalidFile(e.message);
  } finally {
    busy = false;
    for (const id of ["choose", "change", "cancel"]) el(id).disabled = false;
    el("submit").disabled = !file;
  }
}

function selectFile(selected) {
  clearFile();
  message();
  file = selected;
  const type = /\.insv$/i.test(file.name) ? "x4" : "normal";
  if (sourceType !== type) applySource(type);
  else updateRateHint();
  el("filename").textContent = file.name;
  el("filemeta").textContent = sizeText(file.size);
  if (!create.open) create.showModal();
  fetch("/api/capacity/" + type, { cache: "no-store" })
    .then(response => response.ok ? response.json() : null).then(value => {
      if (file !== selected || !value) return;
      capacity = value;
      updateRateHint();
    }).catch(() => {});
  if (type === "x4") {
    el("clip").hidden = true;
    el("filemeta").textContent += " · Insta360 X4 · 360°";
    if (selected.duration) {
      movieSeconds = selected.duration;
      el("filemeta").textContent += " · " + movieSeconds.toFixed(1) + " วินาที";
      updateRateHint();
    }
    return;
  }
  el("clip").hidden = false;
  el("clip").src = "/api/video/" + selected.token;
}

el("clip").addEventListener("loadedmetadata", () => {
  if (!file || sourceType !== "normal") return;
  const { duration, videoWidth, videoHeight } = el("clip");
  movieSeconds = duration;
  el("filemeta").textContent = [sizeText(file.size), `${videoWidth} × ${videoHeight}`, Number.isFinite(duration) && `${duration.toFixed(1)} วินาที`].filter(Boolean).join(" · ");
  updateRateHint();
});
el("clip").addEventListener("error", () => {
  if (!file || sourceType !== "normal") return;
  el("clip").hidden = true;
  message("เบราว์เซอร์เล่นคลิปนี้ไม่ได้ คุณยังส่งให้เครื่องตรวจสอบวิดีโอได้");
});

function invalidFile(reason) {
  if (create.open) return message(reason, true);
  el("reason").textContent = reason;
  el("invalid").showModal();
}
el("tips").onclick = () => el("guide").showModal();
el("retry").onclick = () => {
  el("invalid").close();
  pickVideo();
};
el("cancel").onclick = () => create.close();
create.oncancel = event => { if (busy) event.preventDefault(); };
create.onclose = () => {
  clearFile();
  message();
  document.querySelector('input[value="detail"]').checked = true;
  applySource("normal");
  el("advanced").open = false;
};
for (const id of ["choose", "change"]) el(id).onclick = () => pickVideo();
for (const type of ["dragover", "drop"]) {
  window.addEventListener(type, event => {
    if (!event.dataTransfer.types.includes("Files")) return;
    event.preventDefault();
    if (busy || document.querySelector("dialog[open]:not(#create)")) return;
    event.dataTransfer.dropEffect = "copy";
    if (type !== "drop") return;
    const files = event.dataTransfer.files;
    if (files.length !== 1) return invalidFile("กรุณาวางวิดีโอครั้งละหนึ่งไฟล์");
    pickVideo(files[0]);
  });
}

async function createJob(selected) {
  const headers = {
    "X-Video-Token": selected.token,
    "X-Scene-Mode": mode(),
    "X-Resolution": el("resolution").value,
  };
  const rate = el("frame-rate").valueAsNumber;
  if (!samplingBounds(sourceType, mode(), rate, manualRate, movieSeconds).auto) {
    headers["X-Frame-Rate"] = String(rate);
  }
  const response = await fetch("/api/jobs", { method: "POST", headers });
  const job = await response.json();
  if (!response.ok || !job.id) throw new Error(job.error || "สร้างงานไม่สำเร็จ");
  return job;
}

function updateStorage(count) {
  const detail = el("storage-detail"), warning = el("storage-warning");
  detail.hidden = warning.hidden = true;
  if (!file || !Number.isFinite(capacity?.available)) return;
  const edge = Number(el("resolution").value);
  const originalEdge = sourceType === "normal" && el("clip").videoWidth
    ? Math.max(el("clip").videoWidth, el("clip").videoHeight) : edge;
  const grid = mode() === "ultra" ? Math.min(edge, originalEdge) : 0;
  const estimate = estimateInputs(0, count, grid, capacity.profiles);
  const space = "พื้นที่ว่าง " + sizeText(capacity.available);
  const text = estimate
    ? `ข้อมูลฝึกประมาณ ${sizeText(estimate)} จากงานก่อนหน้า · ${space} ยังไม่รวมโมเดลและไฟล์ชั่วคราว`
    : space;
  if (estimate > capacity.available) {
    warning.textContent = "พื้นที่อาจไม่พอ · " + text;
    warning.hidden = false;
  } else {
    detail.textContent = text;
    detail.hidden = false;
  }
}

function updateRateHint() {
  const rate = el("frame-rate").valueAsNumber;
  const unit = sourceType === "normal" ? "เฟรม" : "จังหวะ";
  const seconds = movieSeconds;
  const hasDuration = Number.isFinite(seconds) && seconds > 0;
  const { auto, count, maximum } = samplingBounds(sourceType, mode(), rate, manualRate, seconds);
  const limit = presets[sourceType].modes[mode()].limit;
  updateStorage(hasDuration ? maximum : undefined);
  if (auto) {
    el("frame-help").textContent = `เริ่มที่ ${rate} เฟรมต่อวินาที ถ้าเคลื่อนที่เร็วระบบอาจเพิ่มเป็น 8 และคัดสูงสุด ${maximum.toLocaleString("th-TH")} เฟรม กรอกค่าเองเพื่อใช้ความถี่คงที่`;
    return;
  }
  if (limit && Number.isFinite(count) && count > 0) {
    const selected = hasDuration ? Math.min(limit, count) : limit;
    el("frame-help").textContent = `คัดภาพตลอดคลิป สูงสุด ${selected.toLocaleString("th-TH")} เฟรม`;
    return;
  }
  el("frame-help").textContent = Number.isFinite(count) && count > 0
    ? `ประมาณ ${count.toLocaleString("th-TH")} ${unit}${hasDuration ? "ตลอดคลิป" : "ต่อนาที"}`
    : presets[sourceType].countHelp;
}
el("frame-rate").oninput = event => {
  manualRate = true;
  event.target.setCustomValidity("");
  updateRateHint();
};
el("submit").onclick = async () => {
  if (!file || busy) return;
  const rate = el("frame-rate");
  rate.setCustomValidity(rate.valueAsNumber <= 0 ? "กรอกความถี่มากกว่าศูนย์" : "");
  if (!rate.checkValidity()) {
    el("advanced").open = true;
    rate.reportValidity();
    return;
  }
  busy = true;
  for (const id of ["submit", "change", "cancel", "quality", "frame-rate", "resolution"]) el(id).disabled = true;
  el("job-progress").hidden = false;
  message("กำลังสร้างงาน…");
  try {
    const job = await createJob(file);
    create.close();
    showNewJob(job);
  } catch (e) {
    message(e.message, true);
  } finally {
    busy = false;
    for (const id of ["change", "cancel", "quality", "frame-rate", "resolution"]) el(id).disabled = false;
    el("submit").disabled = !file;
    el("job-progress").hidden = true;
  }
};
