import { spawn } from "node:child_process";
import { randomUUID } from "node:crypto";
import { createReadStream, createWriteStream } from "node:fs";
import { access, mkdir, open, readdir, readFile, rename, rm, stat, writeFile } from "node:fs/promises";
import path from "node:path";
import { pipeline } from "node:stream/promises";
import { fileURLToPath } from "node:url";

const root = fileURLToPath(new URL("../", import.meta.url));
const jobs = path.join(root, "work", "studio");
const python = path.join(root, ".venv", "bin", "python");
const idPattern = /^[0-9a-f]{8}-(?:[0-9a-f]{4}-){3}[0-9a-f]{12}$/;
const types = { mp4: "video/mp4", json: "application/json", webp: "image/webp", spz: "application/octet-stream", ply: "application/octet-stream", bin: "application/octet-stream" };

function problem(code, message) {
  return Object.assign(new Error(message), { status: code });
}

function json(res, code, data) {
  res.writeHead(code, { "Content-Type": "application/json; charset=utf-8", "Cache-Control": "no-store" });
  res.end(JSON.stringify(data));
}

// Prefer the latest model render, falling back to an extracted camera frame.
const previewSources = {
  detail: ["detail", /^preview-(\d+)\.jpg$/],
  train: ["training", /^preview-(\d+)\.jpg$/],
  frame: ["frames", /^frame_(\d+)\.jpg$/],
  lens: ["raw/a", /^(\d+)\.jpg$/],
};

async function latestPreview(folder, isX4) {
  for (const kind of ["detail", "train", isX4 ? "lens" : "frame"]) {
    const [subdir, pattern] = previewSources[kind];
    const dir = path.join(folder, "reconstruction", subdir);
    const names = await readdir(dir).catch(e => {
      if (e.code === "ENOENT") return [];
      throw e;
    });
    const matches = names.map(name => name.match(pattern)).filter(Boolean)
      .sort((a, b) => Number(b[1]) - Number(a[1]));
    for (const [file, index] of matches.slice(0, 2)) {
      // FFmpeg writes frames in place. Wait for a complete JPEG before publishing.
      if (kind === "frame" || kind === "lens") {
        const handle = await open(path.join(dir, file), "r");
        try {
          const { size } = await handle.stat();
          const tail = Buffer.alloc(2);
          if (size < 2) continue;
          await handle.read(tail, 0, 2, size - 2);
          if (tail.readUInt16BE() !== 0xffd9) continue;
        } finally { await handle.close(); }
      }
      return { kind, file, index: Number(index) };
    }
  }
  return null;
}

async function readJob(id) {
  const folder = path.join(jobs, id);
  const job = JSON.parse(await readFile(path.join(folder, "job.json"), "utf8"));
  let state = { stage: "queued" };
  try {
    state = JSON.parse(await readFile(path.join(folder, "state.json"), "utf8"));
  } catch (e) { if (e.code !== "ENOENT") throw e; }
  if (!["done", "error"].includes(state.stage)) {
    try {
      const pid = Number(await readFile(path.join(folder, "pid"), "utf8"));
      process.kill(pid, 0);
    } catch (e) {
      if (e.code !== "ENOENT" || Date.now() - Date.parse(job.created) > 10000) {
        state = { stage: "error", error: "งานหยุดก่อนสร้างโมเดลเสร็จ กรุณานำเข้าคลิปอีกครั้ง" };
      }
    }
  }
  if (state.stage === "reconstruct") {
    const logs = await readdir(path.join(folder, "reconstruction/logs")).catch(() => []);
    state.detail = logs.includes("project-model.log") ? "กำลังเตรียมตำแหน่งกล้องเสมือน"
      : logs.includes("project-images.log") ? "กำลังแปลงภาพจากเลนส์ทั้งสองเป็นมุมมอง 360°"
      : logs.includes("mask_people.log") ? "กำลังคัดบริเวณคนออกจากภาพ X4"
      : logs.includes("undistort.log") ? "กำลังปรับภาพตามตำแหน่งกล้อง"
      : logs.includes("map.log") ? "กำลังคำนวณตำแหน่งกล้องจากจุดที่จับคู่ได้"
      : logs.includes("match.log") ? "กำลังจับคู่จุดระหว่างเฟรม"
      : logs.includes("features.log") ? "กำลังค้นหาจุดเด่นในแต่ละเฟรม" : "กำลังแยกเฟรมจากวิดีโอ";
  }
  if (state.stage === "train") {
    const log = await open(path.join(folder, "reconstruction/logs/training.log"), "r").catch(() => null);
    if (log) {
      try {
        const size = (await log.stat()).size;
        const tail = Buffer.alloc(Math.min(size, 4096));
        await log.read(tail, 0, tail.length, size - tail.length);
        const step = [...tail.toString().matchAll(/^step=(\d+) /gm)].at(-1);
        if (step) {
          const total = state.steps ? ` จาก ${state.steps.toLocaleString("th-TH")}` : "";
          state.detail = `เทรนแล้ว ${Number(step[1]).toLocaleString("th-TH")}${total} รอบ`;
        }
      } finally { await log.close(); }
    }
  }
  const preview = state.stage === "done" ? null : await latestPreview(folder, /\.insv$/i.test(job.name));
  return { ...job, ...state, preview };
}

async function upload(req, res) {
  const mode = req.headers["x-scene-mode"] || "preview";
  if (!["preview", "surface", "detail"].includes(mode)) throw problem(400, "รูปแบบการประมวลผลไม่ถูกต้อง");
  if (req.headers["content-type"] !== "application/octet-stream" || !req.headers["x-video-name"]) {
    throw problem(415, "กรุณาเลือกไฟล์วิดีโอ");
  }
  let name;
  try { name = decodeURIComponent(req.headers["x-video-name"]); } catch { throw problem(400, "ชื่อไฟล์ไม่ถูกต้อง"); }
  if (!name || /[/\\\x00-\x1f\x7f]/u.test(name) || Buffer.byteLength(name) > 255 || !/\.(mp4|m4v|mov|webm|mkv|insv)$/i.test(name)) {
    throw problem(400, "เลือกไฟล์ INSV (Insta360 X4), MP4, MOV, M4V, WebM หรือ MKV");
  }
  const isX4 = /\.insv$/i.test(name);
  const settings = {};
  for (const [header, key] of [["x-frame-count", "frameCount"], ["x-resolution", "resolution"]]) {
    const raw = req.headers[header];
    if (raw === undefined) continue;
    const value = Number(raw);
    const allowed = key === "frameCount"
      ? value >= 8 && value <= (isX4 ? 150 : 720)
      : (isX4 ? [512, 704, 960, 1152] : [640, 960, 1280, 1600]).includes(value);
    if (!/^\d+$/.test(raw) || !Number.isSafeInteger(value) || !allowed) {
      throw problem(400, key === "frameCount" ? "จำนวนเฟรมอยู่นอกช่วงที่รองรับ" : "ความละเอียดไม่อยู่ในรายการที่รองรับ");
    }
    settings[key] = value;
  }
  const rate = req.headers["x-frame-rate"];
  if (rate !== undefined) {
    settings.frameRate = Number(rate);
    if (!Number.isFinite(settings.frameRate) || settings.frameRate <= 0 || settings.frameCount !== undefined) {
      throw problem(400, "กรอกความถี่เป็นจำนวนบวกและเลือกวิธีเก็บเฟรมเพียงหนึ่งแบบ");
    }
  } else if (settings.frameCount === undefined) {
    settings.frameRate = (isX4 ? {preview: 1, surface: 2, detail: 3} : {preview: 4, surface: 5, detail: 8})[mode];
  }
  try { await access(python); } catch { throw problem(503, "ยังไม่ได้ตั้งค่า MLX บนเครื่องนี้ ดูขั้นตอน setup_mlx ใน README"); }
  const id = randomUUID();
  const folder = path.join(jobs, id);
  await mkdir(path.join(folder, "source"), { recursive: true });
  let size = 0;
  let started = false;
  try {
    const file = path.join(folder, "source", name);
    await pipeline(req, createWriteStream(file, { flags: "wx" }));
    size = (await stat(file)).size;
    if (!size) throw problem(400, "ไฟล์ว่าง กรุณาเลือกวิดีโออีกครั้ง");
    const job = { id, name, size, mode, ...settings, created: new Date().toISOString() };
    await writeFile(path.join(folder, "job.tmp"), JSON.stringify(job));
    await rename(path.join(folder, "job.tmp"), path.join(folder, "job.json"));
    const log = await open(path.join(folder, "worker.log"), "a");
    try {
      const worker = spawn(python, [path.join(root, "scripts/studio_job.py"), folder], {
        env: { ...process.env, SPLAT_STUDIO_PREVIEW: "1" }, cwd: root, detached: true, stdio: ["ignore", log.fd, log.fd],
      });
      await new Promise((resolve, reject) => { worker.once("spawn", resolve); worker.once("error", reject); });
      started = true;
      worker.unref();
      await writeFile(path.join(folder, "pid"), String(worker.pid));
    } finally { await log.close(); }
    json(res, 202, { ...job, stage: "queued" });
  } catch (e) {
    if (!started) await rm(folder, { recursive: true, force: true });
    throw e;
  }
}

async function handle(req, res) {
  const host = req.headers.host;
  if (!/^(localhost|127\.0\.0\.1|\[::1\])(:\d+)?$/i.test(host || "") ||
      (req.headers.origin && req.headers.origin !== `http://${host}`)) {
    throw problem(403, "เปิด Splat Studio จาก localhost บนเครื่องนี้");
  }
  const parts = req.url.split("?")[0].split("/");
  if (req.method === "GET" && parts.length===3 && parts[2]==="offline") {
    const params=new URL(req.url,"http://localhost").searchParams;
    const job=params.get("job"), scene=params.get("scene") || "";
    if ((job && !idPattern.test(job)) || !/^[a-zA-Z0-9_-]{0,64}$/.test(scene)) throw problem(400,"ไม่พบฉาก");
    const folder=job ? path.join(jobs,job,"scene") : path.join(root,"web/public/scene",scene);
    const {offlineViewer}=await import("./offline.js");
    const html=await offlineViewer(folder,params.get("model"));
    res.writeHead(200,{"Content-Type":"text/html; charset=utf-8","Content-Disposition":'attachment; filename="splat-studio.html"'});
    return res.end(html);
  }
  if (parts.length === 3 && parts[2] === "jobs") {
    if (req.method === "POST") return upload(req, res);
    if (req.method === "GET") {
      await mkdir(jobs, { recursive: true });
      const ids = (await readdir(jobs)).filter(id => idPattern.test(id));
      const records = await Promise.all(ids.map(id => readJob(id).catch(e => {
        if (e.code === "ENOENT") return null; // Upload is still being written.
        throw e;
      })));
      return json(res, 200, records.filter(Boolean).sort((a, b) => b.created.localeCompare(a.created)));
    }
  }
  if (req.method === "DELETE" && parts.length === 4 && parts[2] === "jobs" && idPattern.test(parts[3])) {
    const folder = path.join(jobs, parts[3]);
    const job = await readJob(parts[3]);
    if (!["done", "error"].includes(job.stage)) throw problem(409, "กรุณารอให้งานประมวลผลเสร็จก่อนลบ");
    const deleting = path.join(jobs, `.deleting-${parts[3]}`);
    await rename(folder, deleting);
    try {
      await rm(deleting, { recursive: true, maxRetries: 3 });
    } catch (error) {
      await rename(deleting, folder);
      throw error;
    }
    res.writeHead(204);
    return res.end();
  }
  if (req.method === "GET" && parts.length === 7 && parts[2] === "jobs" && idPattern.test(parts[3]) && parts[4] === "preview") {
    const [, , , id, , kind, file] = parts;
    if (!Object.hasOwn(previewSources, kind) || !previewSources[kind][1].test(file)) throw problem(404, "ไม่พบภาพ");
    const image = await readFile(path.join(jobs, id, "reconstruction", previewSources[kind][0], file));
    res.writeHead(200, { "Content-Type": "image/jpeg", "Cache-Control": "private, max-age=3600" });
    return res.end(image);
  }
  if (["GET", "HEAD"].includes(req.method) && parts[2] === "jobs" && idPattern.test(parts[3]) && parts[4] === "scene") {
    const asset = parts.slice(5).join("/");
    if (/^(preview\.mp4|scene\.json|(model|surfaces|detail)\.(spz|ply)|views\/(?:[ab]_(?:mid|left|right|up|down)\/)?frame_\d+\.webp|texture-views\/(index\.json|k\d{2}\.(bin|webp)))$/.test(asset)) {
      const file = path.join(jobs, parts[3], "scene", asset);
      const info = await stat(file);
      res.writeHead(200, { "Content-Type": types[asset.split(".").at(-1)], "Content-Length": info.size, "X-Content-Type-Options": "nosniff" });
      if (req.method === "HEAD") return res.end();
      return pipeline(createReadStream(file), res);
    }
  }
  throw problem(404, "ไม่พบรายการ");
}

export function studioApi() {
  const install = server => {
    if (server.httpServer) server.httpServer.requestTimeout = 0;
    server.middlewares.use((req, res, next) => {
      if (!req.url?.startsWith("/api/")) return next();
      handle(req, res).catch(e => {
        if (res.headersSent || res.destroyed) return;
        const code = e.status || (e.code === "ENOENT" ? 404 : 500);
        if (code === 500) console.error("Splat Studio", e);
        json(res, code, { error: e.status ? e.message : code === 404 ? "ไม่พบไฟล์" : "เซิร์ฟเวอร์อ่านหรือบันทึกงานไม่สำเร็จ" });
      });
    });
  };
  return { name: "local-splat-studio", configureServer: install, configurePreviewServer: install };
}
