import { showNewJob, sizeText } from "./gallery.js";

const el = id => document.getElementById(id);
const mode = () => document.querySelector('input[name="mode"]:checked').value;
const create = el("create");
const presets = {
  normal: {
    resolutions: [640, 960, 1280, 1600],
    countLabel: "เฟรมต่อวินาที",
    countHelp: "เพิ่มจำนวนเฟรมเพื่อเก็บภาพถี่ขึ้น",
    modes: {
      preview: { rate: 4, resolution: 960, limit: 176, help: "คัดเฟรมและตัดคนที่ตรวจพบออกเพื่อดูฉากเบื้องต้น" },
      surface: { rate: 5, resolution: 960, limit: 300, help: "ตัดคนที่ตรวจพบออก แล้วตรวจความลึกจากหลายมุมเพื่อลดจุดลอย" },
      detail: { rate: 8, resolution: 1600, limit: 448, help: "ระบบคัดเฟรมคม ตัดคนที่ตรวจพบ เติมผิวจากหลายมุม และตรวจผลอัตโนมัติ" },
    },
  },
  x4: {
    resolutions: [512, 704, 960, 1152],
    countLabel: "จังหวะถ่ายต่อวินาที",
    countHelp: "ใช้ทั้งสองเลนส์พร้อมกันในแต่ละจังหวะ",
    modes: {
      preview: { rate: 1, resolution: 704, help: "ตัดคนที่ตรวจพบออกจากทั้งสองเลนส์ แล้วสร้างฉากแบบเร็ว" },
      surface: { rate: 2, resolution: 704, help: "ตัดคนที่ตรวจพบออก แล้วใช้ความลึกจากหลายมุมช่วยลดจุดลอย" },
      detail: { rate: 3, resolution: 1152, help: "ระบบคัดภาพคู่จากสองเลนส์ ตัดคนที่ตรวจพบ เติมผิว และตรวจจุดลอยอัตโนมัติ" },
    },
  },
};
let sourceType = "normal";
function applyMode() {
  const config = presets[sourceType];
  const { rate, resolution, help } = config.modes[mode()];
  el("mode-help").textContent = help;
  el("frame-rate").value = rate;
  el("frame-rate").setCustomValidity("");
  el("resolution").replaceChildren(...config.resolutions.map(px => new Option(`${px} px`, px)));
  el("resolution").value = resolution;
  el("count-label").textContent = config.countLabel;
  updateRateHint();
}
function applySource(type) {
  sourceType = type;
  applyMode();
}
applySource(sourceType);
el("scene-mode").addEventListener("change", applyMode);
let file, objectURL, uploading = false;

function message(value = "", error = false) {
  el("feedback").textContent = value;
  el("feedback").hidden = !value;
  el("feedback").classList.toggle("error", error);
}

function clearFile() {
  file = null;
  el("file").value = "";
  el("clip").removeAttribute("src");
  el("clip").load();
  if (objectURL) URL.revokeObjectURL(objectURL);
  objectURL = null;
  el("submit").disabled = true;
}

function selectFile(files) {
  if (uploading || !files.length) return;
  const selected = files[0];
  if (files.length !== 1 || !/\.(mp4|mov|m4v|webm|mkv|insv)$/i.test(selected.name)) {
    return invalidFile("เลือกไฟล์เดียวในรูปแบบ MP4, MOV, M4V, WebM, MKV หรือ INSV (X4)");
  }
  if (!selected.size) return invalidFile("ไฟล์นี้ไม่มีข้อมูล");
  clearFile();
  message();
  file = selected;
  const type = /\.insv$/i.test(file.name) ? "x4" : "normal";
  if (sourceType !== type) applySource(type);
  else updateRateHint();
  el("filename").textContent = file.name;
  el("filemeta").textContent = sizeText(file.size);
  if (!create.open) create.showModal();
  if (type === "x4") {
    el("clip").hidden = true;
    el("filemeta").textContent += " · Insta360 X4 · 360°";
    el("submit").disabled = false;
    return;
  }
  el("clip").hidden = false;
  objectURL = URL.createObjectURL(file);
  el("clip").src = objectURL;
  el("submit").disabled = false;
}

el("clip").addEventListener("loadedmetadata", () => {
  if (!file || sourceType !== "normal") return;
  const { duration, videoWidth, videoHeight } = el("clip");
  el("filemeta").textContent = [sizeText(file.size), `${videoWidth} × ${videoHeight}`, Number.isFinite(duration) && `${duration.toFixed(1)} วินาที`].filter(Boolean).join(" · ");
  updateRateHint();
});
el("clip").addEventListener("error", () => {
  if (!file || sourceType !== "normal") return;
  el("clip").hidden = true;
  message("เบราว์เซอร์เล่นคลิปนี้ไม่ได้ คุณยังส่งให้เครื่องตรวจสอบวิดีโอได้");
});

function invalidFile(reason) {
  el("file").value = "";
  if (create.open) return message(reason, true);
  el("reason").textContent = reason;
  el("invalid").showModal();
}
el("tips").onclick = () => el("guide").showModal();
el("retry").onclick = () => {
  el("invalid").close();
  el("file").click();
};
el("cancel").onclick = () => create.close();
create.oncancel = event => { if (uploading) event.preventDefault(); };
create.onclose = () => {
  clearFile();
  message();
  document.querySelector('input[value="detail"]').checked = true;
  applySource("normal");
  el("advanced").open = false;
};
for (const id of ["choose", "change"]) el(id).onclick = () => el("file").click();
el("file").onchange = () => selectFile(Array.from(el("file").files));
const zone = el("dropzone");
function canDrop(event) {
  return !uploading && event.dataTransfer.types.includes("Files")
    && !document.querySelector("dialog[open]:not(#create)");
}
window.addEventListener("dragover", event => {
  if (event.dataTransfer.types.includes("Files")) event.preventDefault();
  if (canDrop(event)) {
    zone.hidden = create.open;
    create.classList.add("dragging");
  }
});
function endDrag() {
  zone.hidden = true;
  create.classList.remove("dragging");
}
window.addEventListener("dragleave", event => {
  if (!event.relatedTarget) endDrag();
});
window.addEventListener("drop", event => {
  endDrag();
  if (event.dataTransfer.types.includes("Files")) event.preventDefault();
  if (canDrop(event)) selectFile(event.dataTransfer.files);
});

function sendVideo(selected) {
  return new Promise((resolve, reject) => {
    const xhr = new XMLHttpRequest();
    xhr.open("POST", "/api/jobs");
    xhr.responseType = "json";
    xhr.setRequestHeader("Content-Type", "application/octet-stream");
    xhr.setRequestHeader("X-Video-Name", encodeURIComponent(selected.name));
    xhr.setRequestHeader("X-Scene-Mode", mode());
    xhr.setRequestHeader("X-Frame-Rate", el("frame-rate").valueAsNumber);
    xhr.setRequestHeader("X-Resolution", el("resolution").value);
    xhr.upload.onprogress = e => {
      if (e.lengthComputable) el("upload-progress").value = Math.round(e.loaded * 100 / e.total);
    };
    xhr.onload = () => xhr.status === 202 && xhr.response?.id ? resolve() : reject(new Error(xhr.response?.error || "นำเข้าไม่สำเร็จ ตรวจสอบว่าเซิร์ฟเวอร์ Splat Studio ทำงานอยู่"));
    xhr.onerror = () => reject(new Error("ขาดการเชื่อมต่อ ตรวจสอบรายการงานก่อนลองอีกครั้ง"));
    xhr.send(selected);
  });
}

function updateRateHint() {
  const rate = el("frame-rate").valueAsNumber;
  const unit = sourceType === "normal" ? "เฟรม" : "จังหวะ";
  const seconds = el("clip").duration;
  const hasDuration = sourceType === "normal" && Number.isFinite(seconds);
  const count = Math.ceil(rate * (hasDuration ? seconds : 60));
  const limit = presets[sourceType].modes[mode()].limit;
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
  event.target.setCustomValidity("");
  updateRateHint();
};
el("submit").onclick = async () => {
  if (!file || uploading) return;
  const rate = el("frame-rate");
  rate.setCustomValidity(rate.valueAsNumber <= 0 ? "กรอกความถี่มากกว่าศูนย์" : "");
  if (!rate.checkValidity()) {
    el("advanced").open = true;
    rate.reportValidity();
    return;
  }
  uploading = true;
  for (const id of ["submit", "change", "cancel", "quality", "frame-rate", "resolution"]) el(id).disabled = true;
  el("upload-progress").value = 0;
  el("upload-progress").hidden = false;
  message("กำลังนำเข้าวิดีโอ…");
  try {
    const job = await sendVideo(file);
    create.close();
    showNewJob(job);
  } catch (e) {
    message(e.message, true);
  } finally {
    uploading = false;
    for (const id of ["change", "cancel", "quality", "frame-rate", "resolution"]) el(id).disabled = false;
    el("submit").disabled = !file;
    el("upload-progress").hidden = true;
  }
};
