import { spawn } from "node:child_process";
import { randomUUID } from "node:crypto";
import { createReadStream, createWriteStream } from "node:fs";
import { access, mkdir, open, readdir, readFile, rename, rm, stat, writeFile } from "node:fs/promises";
import path from "node:path";
import { Transform } from "node:stream";
import { pipeline } from "node:stream/promises";
import { fileURLToPath } from "node:url";

const root = fileURLToPath(new URL("../", import.meta.url));
const jobs = path.join(root, "work", "studio");
const python = path.join(root, ".venv", "bin", "python");
const limit = 1024 ** 3;
const idPattern = /^[0-9a-f]{8}-(?:[0-9a-f]{4}-){3}[0-9a-f]{12}$/;
const types = { json: "application/json", webp: "image/webp", spz: "application/octet-stream", ply: "application/octet-stream" };

function problem(code, message) {
  return Object.assign(new Error(message), { status: code });
}

function json(res, code, data) {
  res.writeHead(code, { "Content-Type": "application/json; charset=utf-8", "Cache-Control": "no-store" });
  res.end(JSON.stringify(data));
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
    state.detail = logs.includes("undistort.log") ? "กำลังปรับภาพตามตำแหน่งกล้อง"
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
  return { ...job, ...state };
}

async function upload(req, res) {
  if (req.headers["content-type"] !== "application/octet-stream" || !req.headers["x-video-name"]) {
    throw problem(415, "กรุณาเลือกไฟล์วิดีโอ");
  }
  let name;
  try { name = decodeURIComponent(req.headers["x-video-name"]); } catch { throw problem(400, "ชื่อไฟล์ไม่ถูกต้อง"); }
  if (!name || /[/\\\x00-\x1f\x7f]/u.test(name) || Buffer.byteLength(name) > 255 || !/\.(mp4|m4v|mov|webm|mkv)$/i.test(name)) {
    throw problem(400, "เลือกไฟล์ MP4, MOV, M4V, WebM หรือ MKV");
  }
  if (+req.headers["content-length"] > limit) throw problem(413, "ไฟล์ต้องมีขนาดไม่เกิน 1 GiB");
  try { await access(python); } catch { throw problem(503, "ยังไม่ได้ตั้งค่า MLX บนเครื่องนี้ ดูขั้นตอน setup_mlx ใน README"); }
  const id = randomUUID();
  const folder = path.join(jobs, id);
  await mkdir(path.join(folder, "source"), { recursive: true });
  let size = 0;
  let started = false;
  try {
    const meter = new Transform({
      transform(chunk, encoding, callback) {
        size += chunk.length;
        callback(size > limit ? problem(413, "ไฟล์ต้องมีขนาดไม่เกิน 1 GiB") : null, chunk);
      },
    });
    await pipeline(req, meter, createWriteStream(path.join(folder, "source", name), { flags: "wx" }));
    if (!size) throw problem(400, "ไฟล์ว่าง กรุณาเลือกวิดีโออีกครั้ง");
    const job = { id, name, size, created: new Date().toISOString() };
    await writeFile(path.join(folder, "job.tmp"), JSON.stringify(job));
    await rename(path.join(folder, "job.tmp"), path.join(folder, "job.json"));
    const log = await open(path.join(folder, "worker.log"), "a");
    try {
      const worker = spawn(python, [path.join(root, "scripts/studio_job.py"), folder], {
        cwd: root, detached: true, stdio: ["ignore", log.fd, log.fd],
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
  if (["GET", "HEAD"].includes(req.method) && parts[2] === "jobs" && idPattern.test(parts[3]) && parts[4] === "scene") {
    const asset = parts.slice(5).join("/");
    if (/^(scene\.json|model\.(spz|ply)|views\/frame_\d+\.webp)$/.test(asset)) {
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
