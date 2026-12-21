const el = id => document.getElementById(id);
const labels = {
  stopping: "กำลังหยุดงาน", stopped: "หยุดแล้ว",
  queued: "รอประมวลผล", inspect: "กำลังตรวจวิดีโอ", reconstruct: "กำลังหาตำแหน่งกล้อง",
  train: "กำลังเทรนโมเดล", surface: "กำลังตรวจความลึก ลดฝุ่น และเติมผิว", detail: "กำลังเทรนผิวที่ความละเอียดสูงขึ้น", export: "กำลังบันทึกโมเดล", done: "เสร็จแล้ว", error: "สร้างโมเดลไม่สำเร็จ",
};
const date = new Intl.DateTimeFormat("th-TH", { dateStyle: "medium", timeStyle: "short" });
const sizeText = bytes => bytes < 1024 ** 2 ? `${Math.ceil(bytes / 1024)} KiB` : `${(bytes / 1024 ** 2).toFixed(1)} MiB`;
const presets = {
  normal: {
    resolutions: [640, 960, 1280, 1600],
    countLabel: "เฟรมต่อวินาที",
    countHelp: "เลือกภาพตลอดคลิป เช่น 4 เฟรม/วินาที จะได้ประมาณ 240 เฟรมต่อนาที",
    modes: {
      preview: { label: "เร็ว · พรีวิว", rate: 4, resolution: 960, help: "เทรนพรีวิวจากเฟรมที่กระจายตลอดคลิป" },
      surface: { label: "ลดฝุ่นและเติมผิว", rate: 5, resolution: 960, help: "ใช้ความลึกจากหลายภาพเพื่อปรับผิว แล้วสลับดูพรีวิวเดิมได้" },
      detail: { label: "ละเอียด · ปรับผิวและเทรนเพิ่ม", rate: 8, resolution: 1280, help: "ปรับผิวด้วยความลึกจากหลายภาพ แล้วเทรนเก็บรายละเอียดเพิ่ม" },
    },
  },
  x4: {
    resolutions: [512, 704, 960, 1152],
    countLabel: "จังหวะถ่ายต่อวินาที",
    countHelp: "แต่ละจังหวะใช้สองเลนส์พร้อมกัน เช่น 2 จังหวะ/วินาที จะได้ประมาณ 120 จังหวะต่อนาที",
    modes: {
      preview: { label: "เร็ว · พรีวิว 360°", rate: 1, resolution: 704, help: "ใช้ภาพจากทั้งสองเลนส์และค่าคาลิเบรตในไฟล์ X4" },
      surface: { label: "360° + ความลึกสเตอริโอ", rate: 2, resolution: 704, help: "ใช้ความลึกสเตอริโอช่วยสร้างผิวของฉาก 360°" },
      detail: { label: "ละเอียด · 360° + สเตอริโอและเทรนเพิ่ม", rate: 3, resolution: 960, help: "เพิ่มรายละเอียดของฉาก 360° หลังเทรนด้วยความลึกสเตอริโอ" },
    },
  },
};
let sourceType = "normal";
function applyMode() {
  const config = presets[sourceType];
  const { rate, resolution, help } = config.modes[el("scene-mode").value];
  el("mode-help").textContent = help;
  el("frame-rate").value = rate;
  el("resolution").replaceChildren(...config.resolutions.map(px => new Option(`${px} px`, px)));
  el("resolution").value = resolution;
  el("count-label").textContent = config.countLabel;
  el("frame-help").textContent = config.countHelp;
}
function applySource(type) {
  sourceType = type;
  const modes = presets[type].modes;
  for (const option of el("scene-mode").options) option.textContent = modes[option.value].label;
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
  el("selected").hidden = true;
  el("empty").hidden = false;
  el("submit").disabled = true;
}

function selectFile(files) {
  if (uploading || !files.length) return;
  clearFile();
  message();
  const selected = files[0];
  if (files.length !== 1 || !/\.(mp4|mov|m4v|webm|mkv|insv)$/i.test(selected.name)) {
    return message("เลือกวิดีโอหนึ่งไฟล์ในรูปแบบ INSV, MP4, MOV, M4V, WebM หรือ MKV", true);
  }
  if (!selected.size) return message("ไฟล์ว่าง กรุณาเลือกวิดีโออีกครั้ง", true);
  file = selected;
  const type = /\.insv$/i.test(file.name) ? "x4" : "normal";
  if (sourceType !== type) applySource(type);
  el("filename").textContent = file.name;
  el("filemeta").textContent = sizeText(file.size);
  el("empty").hidden = true;
  el("selected").hidden = false;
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

});
el("clip").addEventListener("error", () => {
  if (!file || sourceType !== "normal") return;
  el("clip").hidden = true;
  message("เบราว์เซอร์เล่นคลิปนี้ไม่ได้ คุณยังส่งให้เครื่องตรวจสอบวิดีโอได้");
});

for (const id of ["choose", "change"]) el(id).onclick = () => el("file").click();
el("file").onchange = () => selectFile(Array.from(el("file").files));
const zone = el("dropzone");
for (const event of ["dragover", "drop"]) window.addEventListener(event, e => {
  if (e.dataTransfer.types.includes("Files")) e.preventDefault();
});
zone.ondragover = e => { e.preventDefault(); if (!uploading) zone.classList.add("drag"); };
zone.ondragleave = e => { if (!zone.contains(e.relatedTarget)) zone.classList.remove("drag"); };
zone.ondrop = e => { e.preventDefault(); zone.classList.remove("drag"); selectFile(e.dataTransfer.files); };

function sendVideo(selected) {
  return new Promise((resolve, reject) => {
    const xhr = new XMLHttpRequest();
    xhr.open("POST", "/api/jobs");
    xhr.responseType = "json";
    xhr.setRequestHeader("Content-Type", "application/octet-stream");
    xhr.setRequestHeader("X-Video-Name", encodeURIComponent(selected.name));
    xhr.setRequestHeader("X-Scene-Mode", el("scene-mode").value);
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

el("submit").onclick = async () => {
  if (!file || uploading) return;
  const rate = el("frame-rate");
  rate.setCustomValidity(rate.valueAsNumber <= 0 ? "กรอกความถี่มากกว่าศูนย์" : "");
  if (!rate.reportValidity()) return;
  uploading = true;
  for (const id of ["submit", "change", "scene-mode", "frame-rate", "resolution"]) el(id).disabled = true;
  el("upload-progress").value = 0;
  el("upload-progress").hidden = false;
  message("กำลังนำเข้าวิดีโอ…");
  try {
    await sendVideo(file);
    clearFile();
    el("scene-mode").value = "preview";
    applySource("normal");
    message("นำเข้าแล้ว ติดตามความคืบหน้าได้ที่งานของฉัน");
    await refresh();
    el("jobs-title").focus({ preventScroll: true });
    el("jobs").scrollIntoView({ block: "nearest" });
  } catch (e) {
    message(e.message, true);
  } finally {
    uploading = false;
    for (const id of ["change", "scene-mode", "frame-rate", "resolution"]) el(id).disabled = false;
    el("submit").disabled = !file;
    el("upload-progress").hidden = true;
  }
};

function jobRow(job) {
  const row = document.createElement("article");
  row.className = "job";
  row.dataset.stage = job.stage;
  const title = document.createElement("b");
  title.textContent = job.name;
  const meta = document.createElement("small");
  meta.textContent = `${date.format(new Date(job.created))} · ${sizeText(job.size)} · ${({preview:"พรีวิว",surface:"ปรับผิว",detail:"ละเอียด"})[job.mode] || "โมเดล"}`;
  if (job.frameRate) meta.textContent += ` · ${job.frameRate} ${/\.insv$/i.test(job.name) ? "จังหวะ" : "เฟรม"}/วินาที`;
  else if (job.frameCount) meta.textContent += ` · เป้าหมาย ${job.frameCount} ${/\.insv$/i.test(job.name) ? "จังหวะ" : "เฟรม"}`;
  if (job.resolution) meta.textContent += ` · ${job.resolution} px`;
  const info = document.createElement("div");
  info.append(title, meta);
  const stage = document.createElement("span");
  stage.className = "stage";
  stage.textContent = labels[job.stage] || job.stage;
  const actions = document.createElement("div");
  actions.className = "job-actions";
  actions.append(stage);
  row.append(info, actions);
  if (job.live && job.stage !== "done") {
    const link = document.createElement("a");
    link.href = `./live.html?job=${encodeURIComponent(job.id)}`;
    link.textContent = "สำรวจพรีวิว 3D";
    actions.append(link);
  }
  if (job.stage === "done") {
    const link = document.createElement("a");
    link.href = `./viewer.html?job=${encodeURIComponent(job.id)}`;
    link.textContent = "เปิดโมเดล";
    actions.append(link);
  }
  if (job.stage !== "stopping") {
    const canDelete = ["done", "error", "stopped"].includes(job.stage);
    const button = document.createElement("button");
    button.type = "button";
    button.textContent = canDelete ? "ลบงาน" : "หยุดงาน";
    button.onclick = async () => {
      const prompt = canDelete ? `ลบงาน “${job.name}” ถาวรหรือไม่? โมเดล สำเนาวิดีโอที่อัปโหลด และไฟล์ประมวลผลของงานนี้จะถูกลบ`
        : `หยุดประมวลผลงาน “${job.name}” หรือไม่? คุณสามารถลบไฟล์ของงานนี้ได้หลังหยุดแล้ว`;
      if (!window.confirm(prompt)) return;
      button.disabled = true;
      try {
        const url = `/api/jobs/${encodeURIComponent(job.id)}`;
        const res = canDelete ? await fetch(url, { method: "DELETE" }) : await fetch(`${url}/stop`, { method: "POST" });
        if (!res.ok && res.status !== 404) throw new Error((await res.json()).error);
        await refresh();
      } catch (error) {
        window.alert(error.message || "ทำรายการไม่สำเร็จ กรุณาลองอีกครั้ง");
      } finally {
        button.disabled = false;
      }
    };
    actions.append(button);
  }
  if (job.error || job.detail) {
    const detail = document.createElement("p");
    detail.textContent = job.error || job.detail;
    row.append(detail);
  }
  if (job.preview) {
    const { kind, file, index } = job.preview;
    const figure = document.createElement("figure");
    figure.className = "job-preview";
    const caption = document.createElement("figcaption");
    caption.textContent = kind === "train" || kind === "detail"
      ? `ภาพเรนเดอร์จากโมเดล · ${kind === "detail" ? "เก็บรายละเอียด" : "เทรน"} รอบที่ ${index.toLocaleString("th-TH")}`
      : `เฟรมที่ ${index.toLocaleString("th-TH")} จาก${kind === "lens" ? "เลนส์ A" : "วิดีโอ"}`;
    const image = document.createElement("img");
    image.alt = caption.textContent;
    image.src = `/api/jobs/${job.id}/preview/${kind}/${file}`;
    figure.append(image, caption);
    row.append(figure);
  }
  return row;
}

let latestRequest = 0;
let lastJobs;
async function refresh() {
  const request = ++latestRequest;
  const notice = el("job-notice");
  try {
    const res = await fetch("/api/jobs", { cache: "no-store" });
    if (!res.ok) throw new Error();
    const jobs = await res.json();
    if (request !== latestRequest) return;
    const signature = JSON.stringify(jobs);
    if (signature !== lastJobs) {
      el("job-list").replaceChildren(...jobs.map(jobRow));
      lastJobs = signature;
    }
    notice.textContent = jobs.length ? "" : "ยังไม่มีงาน เลือกวิดีโอด้านบนเพื่อสร้างโมเดลแรก";
    notice.hidden = !!jobs.length;
  } catch {
    if (request !== latestRequest) return;
    notice.textContent = "เชื่อมต่อรายการงานไม่ได้ ตรวจสอบว่าเซิร์ฟเวอร์บนเครื่องยังทำงานอยู่";
    notice.hidden = false;
  }
}
async function poll() {
  await refresh();
  setTimeout(poll, 2500);
}
poll();
