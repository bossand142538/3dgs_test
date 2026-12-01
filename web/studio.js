const el = id => document.getElementById(id);
const labels = {
  queued: "รอประมวลผล", inspect: "กำลังตรวจวิดีโอ", reconstruct: "กำลังหาตำแหน่งกล้อง",
  train: "กำลังเทรนโมเดล", export: "กำลังบันทึกโมเดล", done: "เสร็จแล้ว", error: "สร้างโมเดลไม่สำเร็จ",
};
const date = new Intl.DateTimeFormat("th-TH", { dateStyle: "medium", timeStyle: "short" });
const sizeText = bytes => bytes < 1024 ** 2 ? `${Math.ceil(bytes / 1024)} KiB` : `${(bytes / 1024 ** 2).toFixed(1)} MiB`;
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
  if (files.length !== 1 || !/\.(mp4|mov|m4v|webm|mkv)$/i.test(selected.name)) {
    return message("เลือกวิดีโอหนึ่งไฟล์ในรูปแบบ MP4, MOV, M4V, WebM หรือ MKV", true);
  }
  if (!selected.size || selected.size > 1024 ** 3) return message("เลือกไฟล์ที่มีข้อมูลและมีขนาดไม่เกิน 1 GiB", true);
  file = selected;
  el("filename").textContent = file.name;
  el("filemeta").textContent = sizeText(file.size);
  el("empty").hidden = true;
  el("selected").hidden = false;
  el("clip").hidden = false;
  objectURL = URL.createObjectURL(file);
  el("clip").src = objectURL;
  el("submit").disabled = false;
}

el("clip").addEventListener("loadedmetadata", () => {
  if (!file) return;
  const { duration, videoWidth, videoHeight } = el("clip");
  el("filemeta").textContent = [sizeText(file.size), `${videoWidth} × ${videoHeight}`, Number.isFinite(duration) && `${duration.toFixed(1)} วินาที`].filter(Boolean).join(" · ");
  if (Number.isFinite(duration) && (duration < 1 || duration > 120)) {
    el("submit").disabled = true;
    message("เลือกช่วงวิดีโอที่ยาว 1 วินาทีถึง 2 นาที", true);
  }
});
el("clip").addEventListener("error", () => {
  if (!file) return;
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
  uploading = true;
  el("submit").disabled = el("change").disabled = true;
  el("upload-progress").value = 0;
  el("upload-progress").hidden = false;
  message("กำลังนำเข้าวิดีโอ…");
  try {
    await sendVideo(file);
    clearFile();
    message("นำเข้าแล้ว ติดตามความคืบหน้าได้ที่งานของฉัน");
    await refresh();
    el("jobs-title").focus({ preventScroll: true });
    el("jobs").scrollIntoView({ block: "nearest" });
  } catch (e) {
    message(e.message, true);
  } finally {
    uploading = false;
    el("change").disabled = false;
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
  meta.textContent = `${date.format(new Date(job.created))} · ${sizeText(job.size)}`;
  const info = document.createElement("div");
  info.append(title, meta);
  const stage = document.createElement("span");
  stage.className = "stage";
  stage.textContent = labels[job.stage] || job.stage;
  const actions = document.createElement("div");
  actions.className = "job-actions";
  actions.append(stage);
  row.append(info, actions);
  if (job.stage === "done") {
    const link = document.createElement("a");
    link.href = `./viewer.html?job=${encodeURIComponent(job.id)}`;
    link.textContent = "เปิดโมเดล";
    actions.append(link);
  }
  if (job.error || job.detail) {
    const detail = document.createElement("p");
    detail.textContent = job.error || job.detail;
    row.append(detail);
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
