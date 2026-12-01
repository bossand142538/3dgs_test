const chairJob = new URLSearchParams(window.location.search).get("job") === "chair";
const stages = chairJob ? [
  ["input", "เฟรมและกล้อง COLMAP"],
  ["masks", "แยกเก้าอี้จากภาพ"],
  ["carve", "คัด splats จากหลายมุม"],
  ["refine", "ปรับขอบและรายละเอียด"],
  ["export", "ส่งเข้าเว็บ 3D"],
] : [
  ["frames", "คัดเฟรมจริงที่คม"],
  ["cameras", "ลงทะเบียนกล้อง COLMAP"],
  ["depth", "คำนวณความลึกจากหลายมุม"],
  ["refine", "ลดจุดลอยและปรับฉากเต็ม"],
  ["export", "ส่งเข้าเว็บ 3D"],
];
const labels = { pending: "รอดำเนินการ", running: "กำลังทำ", done: "เสร็จแล้ว", error: "หยุดที่ข้อผิดพลาด" };
const root = new URL(`${import.meta.env.BASE_URL}scene/pipeline/${chairJob ? "" : "room/"}`, window.location.origin);
const byId = (id) => document.getElementById(id);
const counter = new Intl.NumberFormat("en-US");
const keys = new Map();
let state;
let chosen;
let selectedImage;
let follow = true;

if (chairJob) {
  byId("job-title").textContent = "ขั้นตอนแยกเก้าอี้";
  byId("job-room").removeAttribute("aria-current");
  byId("job-chair").setAttribute("aria-current", "page");
}

for (const [id, title] of stages) {
  const button = document.createElement("button");
  button.type = "button";
  button.className = "pipeline-step";
  button.innerHTML = '<span class="step-dot" aria-hidden="true"></span><span class="step-label"><strong></strong><small></small></span>';
  button.querySelector("strong").textContent = title;
  button.addEventListener("click", () => {
    follow = false;
    chosen = id;
    selectedImage = null;
    if (state) render();
  });
  keys.set(id, button);
  byId("pipeline-steps").append(button);
}
byId("follow").addEventListener("click", () => {
  follow = true;
  selectedImage = null;
  if (state) render();
});

function render() {
  const failed = stages.find(([id]) => state.stages[id]?.state === "error");
  const running = stages.find(([id]) => state.stages[id]?.state === "running");
  const next = stages.find(([id]) => state.stages[id]?.state !== "done");
  const active = failed || running || next || stages.at(-1);
  if (follow || !chosen) chosen = active[0];
  const summary = byId("pipeline-status");
  summary.textContent = failed ? "ต้องตรวจสอบขั้นตอน" : running ? `กำลังทำ · ${running[1]}` : next ? "รอขั้นตอนถัดไป" : "ประมวลผลเสร็จแล้ว";
  summary.dataset.state = failed ? "error" : next ? "loading" : "ready";
  byId("follow").setAttribute("aria-pressed", String(follow));

  for (const [id, button] of keys) {
    const status = state.stages[id]?.state || "pending";
    button.dataset.state = status;
    button.querySelector("small").textContent = labels[status];
    button.querySelector(".step-dot").textContent = { pending: "○", running: "◔", done: "✓", error: "!" }[status];
    button.setAttribute("aria-pressed", String(chosen === id));
  }

  const stage = state.stages[chosen] || { state: "pending" };
  byId("stage-title").textContent = stages.find(([id]) => id === chosen)[1];
  byId("stage-status").textContent = labels[stage.state];
  byId("stage-detail").textContent = stage.detail || "ขั้นตอนนี้จะเริ่มเมื่อขั้นตอนก่อนหน้าเสร็จ";
  byId("updated").textContent = `อัปเดต ${new Date(state.updated).toLocaleTimeString("th-TH")}`;
  const hasProgress = Number.isFinite(stage.total) && stage.total > 0;
  byId("stage-progress").hidden = !hasProgress;
  if (hasProgress) {
    byId("stage-bar").max = stage.total;
    byId("stage-bar").value = stage.current;
    byId("stage-count").textContent = `${counter.format(stage.current)} / ${counter.format(stage.total)}`;
  }

  const metrics = byId("stage-metrics");
  metrics.replaceChildren();
  for (const [label, value] of Object.entries(stage.metrics || {})) {
    const cell = document.createElement("div");
    const term = document.createElement("dt");
    term.textContent = label;
    const amount = document.createElement("dd");
    amount.textContent = typeof value === "number" ? counter.format(value) : value;
    cell.append(term, amount);
    metrics.append(cell);
  }
  metrics.hidden = !metrics.children.length;

  const images = stage.images || [];
  const image = images.find((item) => item.path === selectedImage) || images.at(-1);
  const gallery = byId("stage-gallery");
  byId("stage-figure").hidden = !image;
  gallery.replaceChildren();
  if (image) {
    const path = new URL(image.path, root).href;
    if (byId("stage-image").src !== path) byId("stage-image").src = path;
    byId("stage-image").alt = image.label;
    byId("stage-caption").textContent = image.label;
    for (const item of images.length > 1 ? images : []) {
      const button = document.createElement("button");
      button.type = "button";
      button.setAttribute("aria-label", item.label);
      button.setAttribute("aria-pressed", String(item.path === image.path));
      const thumb = document.createElement("img");
      thumb.alt = "";
      thumb.src = new URL(item.path, root).href;
      button.addEventListener("click", () => {
        selectedImage = item.path;
        render();
        gallery.querySelector('[aria-pressed="true"]')?.focus({ preventScroll: true });
      });
      button.append(thumb);
      gallery.append(button);
    }
  }
  byId("stage-link").hidden = chosen !== "export" || stage.state !== "done";
}

async function poll() {
  try {
    const response = await fetch(new URL("status.json", root), { cache: "no-store" });
    if (!response.ok) throw new Error("Pipeline status is unavailable.");
    const next = await response.json();
    if (!state || state.updated !== next.updated) {
      state = next;
      render();
    }
  } catch (error) {
    if (!state) {
      byId("pipeline-status").textContent = "รอสถานะจากสคริปต์";
      byId("stage-detail").textContent = "ข้อมูลจะแสดงเมื่อสคริปต์เริ่มประมวลผล";
    }
  }
  setTimeout(poll, 1500);
}
poll();
