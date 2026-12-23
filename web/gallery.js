import { elapsedText, renderProcessing } from "./processing.js";

const el = id => document.getElementById(id);
const labels = {
  stopping: "กำลังหยุด", stopped: "หยุดแล้ว", queued: "รอประมวลผล", inspect: "กำลังตรวจวิดีโอ",
  reconstruct: "กำลังจัดมุมกล้อง", train: "กำลังสร้างฉาก", surface: "กำลังปรับผิว",
  detail: "กำลังเก็บรายละเอียด", export: "กำลังบันทึก", done: "เสร็จแล้ว", error: "สร้างไม่สำเร็จ",
};
const date = new Intl.DateTimeFormat("th-TH", { dateStyle: "medium" });
const collator = new Intl.Collator("th", { numeric: true, sensitivity: "base" });
export const sizeText = bytes => bytes >= 1024 ** 3 ? `${(bytes / 1024 ** 3).toFixed(1)} GiB` :
  bytes < 1024 ** 2 ? `${Math.ceil(bytes / 1024)} KiB` : `${(bytes / 1024 ** 2).toFixed(1)} MiB`;
const list = el("job-list");
const gallery = el("gallery");
const search = el("search");
const manage = el("manage");
const cards = new Map();
let jobs = [];
let managedId;
let processingSignature;
let connected = false;

function destination(job, shot) {
  const params = new URLSearchParams({ job: job.id });
  if (shot) params.set("shot", shot);
  if (job.stage === "done") return "./viewer.html?" + params;
  return job.live ? "./live.html?" + params : "";
}

async function loadAngles(job, card) {
  const base = `/api/jobs/${encodeURIComponent(job.id)}/scene/`;
  const res = await fetch(base + "scene.json");
  if (!res.ok) return;
  const { shots, homeView, video } = await res.json();
  if (video?.duration > 0) {
    const duration = card.querySelector(".duration");
    const seconds = Math.round(video.duration);
    duration.textContent = Math.floor(seconds / 60) + ":" + String(seconds % 60).padStart(2, "0");
    duration.hidden = false;
  }
  if (!shots?.length) return;
  const poster = card.querySelector(".poster");
  const strip = card.querySelector(".angles");
  const link = card.querySelector(".launch");
  const initial = shots.find(shot => shot.name === homeView) || shots[0];
  function select(shot) {
    link.href = destination(job, shot.name);
    poster.src = base + shot.image;
    strip.querySelectorAll("button").forEach((button, i) => {
      button.setAttribute("aria-pressed", String(shot === shots[i]));
    });
  }
  if (shots.length > 1) {
    shots.forEach((shot, i) => {
      const button = document.createElement("button");
      button.setAttribute("aria-label", `มุมที่ ${i + 1} ของ ${job.name}`);
      const image = new Image();
      image.alt = "";
      image.loading = "lazy";
      image.src = base + shot.image;
      image.onerror = () => { button.hidden = true; };
      button.append(image);
      button.onclick = () => select(shot);
      strip.append(button);
    });
  }
  select(initial);
}

function makeCard(job) {
  const card = el("job-card").content.firstElementChild.cloneNode(true);
  const title = card.querySelector("h2");
  title.textContent = job.name.replace(/\.[^.]+$/, "") || job.name;
  title.title = job.name;
  const ext = job.name.split(".").pop().toUpperCase();
  const meta = card.querySelector("small");
  meta.textContent = date.format(new Date(job.created)) + "  ·  " + (ext === "INSV" ? "INSV 360°" : ext);
  const size = document.createElement("span");
  size.textContent = "  ·  " + sizeText(job.size);
  meta.append(size);
  const more = card.querySelector(".more");
  more.setAttribute("aria-label", "รายละเอียดและจัดการ " + job.name);
  more.title = "รายละเอียดและจัดการ";
  more.onclick = () => {
    managedId = job.id;
    renderDetails();
    el("extra-info").open = el("job-processing").hidden;
    manage.showModal();
    manage.scrollTop = 0;
  };
  const poster = card.querySelector(".poster");
  poster.onerror = () => poster.removeAttribute("src");
  return card;
}

// Keep a card's controls and the selected camera intact while the worker updates.
function updateCard(card, job) {
  const done = job.stage === "done";
  const newlyDone = done && card.dataset.stage !== "done";
  if (newlyDone) {
    loadAngles(job, card).catch(() => { /* Keep the cube placeholder and the viewer link. */ });
  }
  card.dataset.stage = job.stage;
  const automatic = Boolean(job.automatic?.hasReport);
  card.dataset.recorded = String(automatic);
  const stage = card.querySelector(".stage");
  const publishedLabel = job.trial ? "รุ่นทดลอง" : automatic ? "อัตโนมัติ" : "งานเดิม";
  stage.textContent = done ? publishedLabel : (labels[job.stage] || job.stage);
  const link = card.querySelector(".launch");
  const label = done ? "เปิด 3D" : "ดูพรีวิว";
  link.hidden = !done && !job.live;
  if (!done || newlyDone) link.href = destination(job);
  link.setAttribute("aria-label", label + " " + job.name);
  card.querySelector(".open-label").textContent = label;
  const detail = card.querySelector(".detail");
  const summary = card.querySelector(".run-summary");
  const images = job.processing?.counts?.trainViews;
  const duration = elapsedText(job.processing?.elapsedSeconds ?? job.timings?.totalSeconds);
  summary.textContent = [
    Number.isSafeInteger(images) && `เทรน ${images.toLocaleString("th-TH")} ภาพ`,
    duration && `ใช้เวลา ${duration}`,
  ].filter(Boolean).join(" · ");
  summary.hidden = !done || !summary.textContent;
  detail.textContent = job.error || job.detail || "";
  detail.hidden = !detail.textContent;
  const caption = card.querySelector(".caption");
  caption.hidden = done || !job.preview;
  if (!caption.hidden) {
    const { kind, file, index } = job.preview;
    const src = `/api/jobs/${job.id}/preview/${kind}/${file}`;
    const poster = card.querySelector(".poster");
    if (poster.getAttribute("src") !== src) poster.src = src;
    const phase = { train: "รอบที่", detail: "เก็บรายละเอียดรอบที่", frame: "เฟรม" };
    caption.textContent = `${phase[kind] || ""} ${index.toLocaleString("th-TH")}`;
  }
}

function renderDetails() {
  const job = jobs.find(item => item.id === managedId);
  if (!job) return manage.close();
  el("scene-name").textContent = job.name;
  const sampling = /\.insv$/i.test(job.name) ? "จังหวะ" : "เฟรม";
  const auto = job.automatic;
  const panel = el("job-processing");
  const signature = job.id + JSON.stringify(job.processing);
  if (processingSignature !== signature) {
    processingSignature = signature;
    renderProcessing(panel, job.processing, /\.insv$/i.test(job.name) ? "x4" : "perspective");
  }
  const { revisits, local, resection, unchanged, recovered, lensTracks, motionSampling, edgeMasks } = auto?.cameraReview || {};
  const percent = value => (100 * value).toFixed(1) + "%";
  const entries = [
    ["สถานะ", labels[job.stage] || job.stage],
    ["รุ่นทดลอง", job.trial && "ส่งออกจากโมเดลที่เทรนไว้ ยังไม่ได้ทดสอบระบบใหม่ครบทุกขั้นตอน"],
    ["สร้างเมื่อ", new Date(job.created).toLocaleString("th-TH", { dateStyle: "medium", timeStyle: "short" })],
    ["ขนาดวิดีโอ", sizeText(job.size)],
    ["คุณภาพ", { preview: "พรีวิว", surface: "ปรับผิว", detail: "ละเอียด", ultra: "ความละเอียดสูง" }[job.mode]],
    [job.adaptiveSampling ? "ความถี่เริ่มต้น" : "ความถี่ที่ขอ", job.frameRate && `${job.frameRate} ${sampling}/วินาที`],
    ["คนที่ขอบภาพ", edgeMasks && `ตรวจซ้ำ ${edgeMasks.checked} ภาพ · เพิ่มหน้ากากตอนวัดความลึกและเทรน ${edgeMasks.extended} ภาพ`],
    ["เพิ่มภาพช่วงเคลื่อนเร็ว", motionSampling && `${motionSampling.initial} → ${motionSampling.selected} เฟรม จากการอ่านที่ ${motionSampling.rate} เฟรม/วินาที`],
    ["จำนวนภาพที่ขอ", job.frameCount && `${job.frameCount} ${sampling}`],
    [/\.insv$/i.test(job.name) ? "ความละเอียดต่อมุม" : "ด้านยาวที่ขอ", job.resolution && `${job.resolution} px`],
    ["เทรนจริง", auto?.grid && `${auto.grid.join(" × ")} px${/\.insv$/i.test(job.name) ? " ต่อมุม" : ""}`],
    ["ตรวจเวลาตรงกับต้นฉบับ", auto?.verifiedViews > 0 && `${auto.verifiedViews.toLocaleString("th-TH")} ภาพ`],
    ["ที่มาของพรีวิว", job.stage === "done" && (auto?.hasReport || job.trial ? "ระบบเรนเดอร์จากฉากสามมิติโดยตรง" : "ไม่มีรายงานยืนยันขั้นตอนอัตโนมัติ")],
    ["บริเวณที่ถูกบัง", auto?.removeOnly && "ใช้หลักฐานจากคลิปนี้เท่านั้น ส่วนที่มองไม่เห็นอาจเหลือช่องว่าง"],
    ["สีตามมุมมองใน SPZ", auto?.shBits && `${auto.shBits} บิตต่อสัมประสิทธิ์ ตรวจเทียบกับโมเดลแล้ว`],
    ["โค้ดเมื่อเริ่มและจบ", auto && (auto.codeStable ? "ตรงกัน" : "ตรวจสอบรายงาน")],
    ["รุ่นโค้ดเมื่อเริ่ม", auto?.revision],
    ["จัดตำแหน่งกล้อง", panel.hidden && auto && job.timings && `${job.timings.registered} จาก ${job.timings.sampled} ${sampling}`],
    ["ความสอดคล้องเมื่อกลับมาถ่ายซ้ำ", revisits && `${percent(revisits.before)} → ${percent(revisits.after)} จาก ${revisits.pairs} คู่ภาพทดสอบ`],
    ["ความสอดคล้องของภาพใกล้กัน", local && `${percent(local.before)} → ${percent(local.after)} จาก ${local.pairs} คู่ภาพทดสอบ`],
    ["ตรวจตำแหน่งกล้องซ้ำ", resection && `ทวน ${resection.pairs} คู่ภาพ ใช้ตำแหน่งกล้องที่วัดได้ ${resection.anchors} ตำแหน่งเป็นจุดอ้างอิง`],
    ["เมื่อกลับมาถ่ายซ้ำ", unchanged && `${percent(unchanged.agreement)} จาก ${unchanged.pairs} คู่ภาพทดสอบ · คงเส้นทางเดิม`],
    ["ตำแหน่งที่กู้ได้", recovered && `เพิ่ม ${recovered.added} จังหวะ โดยใช้ภาพจริงระหว่างเฟรม ${recovered.support} คู่`],
    ["ปรับค่าทั้งสองเลนส์", lensTracks && `ตรวจด้วยจุดที่กันไว้ ${lensTracks.toLocaleString("th-TH")} จุด`],
    ["มุมที่ระบบแจ้งว่าอาจมีคน", auto && `${auto.flagged} จาก ${auto.views} มุมที่ตรวจ`],
    ["ตรวจพรีวิว", auto?.film?.frames && `${auto.film.frames} เฟรม · แจ้งเตือน ${auto.film.flagged} · พบโครงร่างร่วม ${auto.film.confirmed}`],
    ["คุณภาพมุมทดสอบ", auto?.testViews && `${auto.psnr.toFixed(2)} dB PSNR · ${auto.ssim.toFixed(3)} SSIM (${auto.testViews} มุม)`],
    ["ผิวใกล้เกินไป", Number.isFinite(auto?.near) && `${auto.near.toFixed(2)}%`],
    ["ผิวไกลเกินไปหรือขาด", Number.isFinite(auto?.far) && `${auto.far.toFixed(2)}%`],
    ["เติมพื้นจากหลายมุม", auto?.fromViews > 0 && `${auto.fromViews.toLocaleString("th-TH")} จุด`],
    ["ประมาณผิวที่ถูกบัง", (auto?.floor > 0 || auto?.surfaces > 0) && `พื้น ${auto.floor.toLocaleString("th-TH")} จุด · ผิวอื่น ${auto.surfaces.toLocaleString("th-TH")} จุด`],
    ["เติมช่องโปร่งด้านหลัง", auto?.background > 0 && `${auto.background.toLocaleString("th-TH")} จุด`],
    ["ตรวจไฟล์ก่อนและหลังเทรน", auto?.verifiedInputs > 0 && `ตรงกัน ${auto.verifiedInputs.toLocaleString("th-TH")} ไฟล์`],
    ["ขั้นกรองคน", auto?.removeOnly && "ลบจุดเท่านั้น ตรวจค่าจุดที่เหลือแล้วตรงกันทุกบิต"],
    ["ขอบวัตถุข้างคน", auto?.measuredEdges > 0 && `${auto.measuredEdges.toLocaleString("th-TH")} จุดจากภาพจริงอย่างน้อย 3 จังหวะต่อจุด`],
    ["เก็บพิกเซลที่กรอบเดิมบัง", auto?.measuredPixels > 0 && `${auto.measuredPixels.toLocaleString("th-TH")} พิกเซล รวมมุมซ้อน`],
    ["ท้องฟ้าระยะไกล", auto?.sky > 0 && `${auto.sky.toLocaleString("th-TH")} จุดตั้งต้น`],
    ["จับคู่ฉากไกล", auto?.distant > 0 && `${auto.distant.toLocaleString("th-TH")} จุดตั้งต้น`],
    ["เตรียมภาพและความลึก", panel.hidden && elapsedText(job.timings?.prepareSeconds)],
    ["เทรนโมเดล", panel.hidden && elapsedText(job.timings?.trainingSeconds)],
    ["ปรับผิวและตรวจผล", panel.hidden && elapsedText(job.timings?.refinementAndEvaluationSeconds)],
    ["ส่งออก", panel.hidden && elapsedText(job.timings?.exportSeconds)],
    ["เวลารวม", panel.hidden && elapsedText(job.timings?.totalSeconds)],
  ];
  el("metadata").replaceChildren();
  for (const [name, value] of entries) {
    if (!value) continue;
    const key = document.createElement("dt");
    const field = document.createElement("dd");
    key.textContent = name;
    field.textContent = value;
    el("metadata").append(key, field);
  }
  const track = el("check-track");
  track.hidden = !(job.stage === "done" && job.live && auto?.hasCaptureClock);
  if (track.hidden) track.removeAttribute("href");
  else track.href = "./live.html?" + new URLSearchParams({job: job.id, track: "1"});
  const report = el("quality-report");
  report.hidden = !auto?.hasReport;
  if (!report.hidden) report.href = `/api/jobs/${encodeURIComponent(job.id)}/report`;
  else report.removeAttribute("href");
  for (const [id, path, available] of [
    ["source-review", "source-review", auto?.hasSourceReview],
    ["observation-proof", "observations", auto?.hasObservations],
  ]) {
    const link = el(id);
    link.hidden = !available;
    if (available) link.href = `/api/jobs/${encodeURIComponent(job.id)}/${path}`;
    else link.removeAttribute("href");
  }
  const link = el("browse");
  link.href = cards.get(job.id).querySelector(".launch").href;
  link.textContent = job.stage === "done" ? "เปิดฉาก" : "ดูพรีวิว";
  link.hidden = !destination(job);
  const canDelete = ["done", "error", "stopped"].includes(job.stage);
  const remove = el("remove");
  remove.hidden = job.stage === "stopping";
  remove.textContent = canDelete ? "ลบฉาก" : "หยุดงาน";
  remove.onclick = async () => {
    const prompt = canDelete ? `ลบ “${job.name}” ถาวรหรือไม่? โมเดลและไฟล์ในโฟลเดอร์งานจะถูกลบ ต้นฉบับภายนอกจะยังอยู่`
      : `หยุดประมวลผล “${job.name}” หรือไม่?`;
    if (!window.confirm(prompt)) return;
    remove.disabled = true;
    try {
      const url = `/api/jobs/${encodeURIComponent(job.id)}`;
      const res = canDelete ? await fetch(url, { method: "DELETE" }) : await fetch(url + "/stop", { method: "POST" });
      if (!res.ok && res.status !== 404) throw new Error((await res.json()).error);
      if (managedId === job.id) manage.close();
      await refresh();
    } catch (error) {
      window.alert(error.message || "ทำรายการไม่สำเร็จ กรุณาลองอีกครั้ง");
    } finally {
      remove.disabled = false;
    }
  };
}

function arrange() {
  const term = search.value.trim().toLocaleLowerCase();
  const sorted = [...jobs];
  if (el("sort").value === "name") sorted.sort((a, b) => collator.compare(a.name, b.name));
  if (el("sort").value === "oldest") sorted.reverse();
  let shown = 0;
  sorted.forEach((job, i) => {
    const card = cards.get(job.id);
    if (list.children[i] !== card) list.insertBefore(card, list.children[i] || null);
    card.hidden = !job.name.toLocaleLowerCase().includes(term);
    if (!card.hidden) shown++;
  });
  el("count").textContent = shown;
  gallery.classList.toggle("empty", !jobs.length && connected);
  if (!jobs.length && connected) {
    search.value = "";
    setView("grid");
  }
  const notice = el("job-notice");
  notice.hidden = !!shown || (!jobs.length && connected);
  notice.textContent = !connected ? "เชื่อมต่อกับเครื่องไม่ได้ กำลังลองใหม่…" : "ไม่พบฉากที่ค้นหา";
}

function reconcile(next) {
  jobs = next;
  const ids = new Set(jobs.map(job => job.id));
  for (const [id, card] of cards) {
    if (!ids.has(id)) {
      card.remove();
      cards.delete(id);
    }
  }
  for (const job of jobs) {
    if (!cards.has(job.id)) cards.set(job.id, makeCard(job));
    updateCard(cards.get(job.id), job);
  }
  arrange();
  if (manage.open) renderDetails();
}

el("sort").onchange = search.oninput = arrange;
document.addEventListener("keydown", event => {
  if (event.key === "/" && !document.querySelector("dialog[open]") && document.activeElement !== search) {
    event.preventDefault();
    search.focus();
  }
});
function setView(id) {
  gallery.classList.toggle("list", id === "list");
  for (const view of ["grid", "list"]) el(view).setAttribute("aria-pressed", String(id === view));
}
el("grid").onclick = () => setView("grid");
el("list").onclick = () => setView("list");

let request = 0;
let signature;
async function refresh() {
  const current = ++request;
  const status = el("connection");
  try {
    const res = await fetch("/api/jobs", { cache: "no-store" });
    if (!res.ok) throw new Error();
    const next = await res.json();
    if (current !== request) return;
    el("routes").hidden = res.headers.get("X-Studio-Routes") !== "1";
    const data = JSON.stringify(next);
    if (!connected || data !== signature) {
      connected = true;
      status.dataset.state = "online";
      status.textContent = "บนเครื่องนี้";
      reconcile(next);
      signature = data;
    }
  } catch {
    if (current !== request) return;
    if (status.dataset.state === "offline") return;
    connected = false;
    el("routes").hidden = true;
    status.dataset.state = "offline";
    status.textContent = "ขาดการเชื่อมต่อ";
    arrange();
  }
}

export function showNewJob(job) {
  search.value = "";
  el("sort").value = "recent";
  reconcile([job, ...jobs.filter(item => item.id !== job.id)]);
  signature = undefined;
  el("jobs-title").focus({ preventScroll: true });
  window.scrollTo({ top: 0 });
  refresh();
}
async function poll() {
  await refresh();
  setTimeout(poll, 2500);
}
poll();
