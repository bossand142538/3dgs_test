import { cameraReview, hasCaptureClock } from "./camera-review.js";
import { storageProfile } from "./storage-profile.js";
import { scenePreset } from "./quality-modes.js";
import { execFile, spawn } from "node:child_process";
import { randomUUID } from "node:crypto";
import { matchDrop, pickVideo, selectedVideo, linkVideo, previewVideo } from "./local-video.js";
import { access, mkdir, open, readdir, readFile, rename, rm, writeFile } from "node:fs/promises";
import { pipeline } from "node:stream/promises";
import path from "node:path";

import { fileURLToPath } from "node:url";
import { promisify } from "node:util";
import { publishedFile, publishedRoute, routesAvailable } from "./published-file.js";

const exec = promisify(execFile);
const finished = new Set(["stopped", "done", "error"]);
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

// Never expose a source frame through the preview endpoint, for either camera.
const previewSources = {
  detail: ["detail", /^preview-(\d+)\.jpg$/],
  train: ["training", /^preview-(\d+)\.jpg$/],
};

async function latestPreview(folder) {
  for (const kind of Object.keys(previewSources)) {
    const [subdir, pattern] = previewSources[kind];
    const dir = path.join(folder, "reconstruction", subdir);
    const names = await readdir(dir).catch(e => {
      if (e.code === "ENOENT") return [];
      throw e;
    });
    const matches = names.map(name => name.match(pattern)).filter(Boolean)
      .sort((a, b) => Number(b[1]) - Number(a[1]));
    if (matches.length) {
      const [file, index] = matches[0];
      return { kind, file, index: Number(index) };
    }
  }
  return null;
}

// The gallery polls while jobs run. Read the final split once per completed
// job, using the same field allowlist as the offline publication step.
const measuredJobs = new Map();
function recordedProcessing(folder, timings, provenance) {
  const version = provenance?.completed || timings?.totalSeconds;
  const cached = measuredJobs.get(folder);
  if (cached && cached.version === version) return cached.data;
  const data = exec(python, [path.join(root, "scripts/processing_summary.py"), path.join(folder, "reconstruction")],
    {timeout: 10000}).then(({stdout}) => JSON.parse(stdout)).catch(() => null);
  measuredJobs.set(folder, {version, data});
  return data;
}

async function completionInfo(folder) {
  // Historical jobs may have timings but no automated validation.
  async function report(name) {
    try {
      return JSON.parse(await readFile(path.join(folder, "reconstruction", name + ".json"), "utf8"));
    } catch (error) {
      if (error.code !== "ENOENT") throw error;
      return null;
    }
  }
  const [timings, provenance] = await Promise.all([report("timings"), report("provenance")]);
  const info = timings ? { timings } : {};
  if (timings || provenance) info.processing = await recordedProcessing(folder, timings, provenance);
  if (provenance?.automatic?.renderedViewsOnly) {
    const [audit, selection, film] = await Promise.all([report("render-audit"), report("selection"), report("preview-audit")]);
    if (audit && selection) {
      const test = selection.test;
      info.automatic = {
        cameraReview: await cameraReview(path.join(folder, "reconstruction"), provenance.evidence),
        hasCaptureClock: await hasCaptureClock(path.join(folder, "reconstruction"), provenance.evidence),
        hasCameraTrack: Boolean(provenance.evidence?.["camera-track.json"]),
        hasReport: Boolean(provenance.evidence?.["quality-report.md"]),
        hasObservations: Boolean(provenance.evidence?.["observation-proof.html"]),
        hasSourceReview: Boolean(provenance.evidence?.["source-review.html"]),
        codeStable: provenance.codeStable,
        shBits: provenance.exportChecks?.spzSHBits,
        revision: provenance.code?.baseCommit?.slice(0, 9),
        film: film && { frames: film.inspected, flagged: film.flagged, confirmed: film.withBody },
        background: provenance.automatic.estimatedBackgroundSeeds || 0,
        floor: provenance.automatic.estimatedFloorSeeds,
        surfaces: provenance.automatic.estimatedSurfaceSeeds,
        fromViews: provenance.automatic.multiviewFloorSeeds,
        removeOnly: Boolean(provenance.removal?.bitExact && provenance.automatic.personFilter === "remove-only"),
        measuredEdges: provenance.automatic.observedEdgeSeeds,
        measuredPixels: provenance.automatic.observedEdgePixels,
        distant: provenance.automatic.distantSceneSeeds,
        sky: provenance.automatic.distantSkySeeds,
        grid: provenance.automatic.trainingGrid,
        verifiedViews: provenance.automatic.verifiedViews,
        verifiedInputs: provenance.trainingInputs?.files,
        views: audit.views, flagged: audit.flagged.length, testViews: test.rgb_views,
        psnr: test.enhanced.psnr, ssim: test.enhanced.ssim,
        near: test.enhanced.too_near_percent, far: test.enhanced.too_far_or_missing_percent,
      };
    }
  }
  return info;
}

async function workerPid(folder) {
  const pid = Number(await readFile(path.join(folder, "pid"), "utf8"));
  if (!Number.isSafeInteger(pid) || pid <= 1) return null;
  const expected = `${path.join(root, "scripts/studio_job.py")} ${folder}`;
  try {
    const { stdout } = await exec("ps", ["-ww", "-p", String(pid), "-o", "pgid=,command="]);
    const processInfo = stdout.trim().match(/^(\d+)\s+(.+)$/);
    if (Number(processInfo?.[1]) === pid && processInfo[2].endsWith(` ${expected}`)) return pid;
  } catch (e) { if (e.code !== 1) throw e; }
  return null;
}

function groupRunning(pid) {
  try { process.kill(-pid, 0); return true; }
  catch (e) { if (e.code === "ESRCH") return false; throw e; }
}

async function readJob(id, withImage = true) {
  const folder = path.join(jobs, id);
  const job = JSON.parse(await readFile(path.join(folder, "job.json"), "utf8"));
  const isX4 = /\.insv$/i.test(job.name);
  let state = { stage: "queued" };
  try {
    state = JSON.parse(await readFile(path.join(folder, "state.json"), "utf8"));
  } catch (e) { if (e.code !== "ENOENT") throw e; }
  try {
    const stoppedPid = Number(await readFile(path.join(folder, "stop-request"), "utf8"));
    if (!Number.isSafeInteger(stoppedPid) || stoppedPid <= 1) throw new Error("Invalid stopped worker PID");
    state = { stage: groupRunning(stoppedPid) ? "stopping" : "stopped" };
  } catch (e) { if (e.code !== "ENOENT") throw e; }
  if (!finished.has(state.stage) && state.stage !== "stopping") {
    try {
      if (!await workerPid(folder)) throw problem(409, "งานหยุดแล้ว");
    } catch (e) {
      if (e.status !== 409 && e.code !== "ENOENT") throw e;
      if (e.code !== "ENOENT" || Date.now() - Date.parse(job.created) > 10000) {
        state = { stage: "error", error: "งานหยุดก่อนสร้างโมเดลเสร็จ กรุณานำเข้าคลิปอีกครั้ง" };
      }
    }
  }
  if (state.stage === "reconstruct") {
    const logs = await readdir(path.join(folder, "reconstruction/logs")).catch(() => []);
    state.detail = logs.includes("project-model.log") ? "กำลังเตรียมตำแหน่งกล้องเสมือน"
      : isX4 && logs.includes("project-images.log") ? "กำลังแปลงมุมมองจากทั้งสองเลนส์"
      : logs.includes("bridge-tri.log") ? "กำลังตรวจความต่อเนื่องของตำแหน่งกล้อง"
      : logs.includes("bridge-extract.log") || logs.includes("bridge-extract-software.log") ? "กำลังใช้ภาพจริงระหว่างเฟรมเพื่อหาตำแหน่งกล้องที่ขาด"
      : logs.includes("undistort.log") ? "กำลังปรับภาพตามตำแหน่งกล้อง"
      : logs.includes("map.log") || logs.includes("mapping.log") ? "กำลังคำนวณตำแหน่งกล้องจากจุดที่จับคู่ได้"
      : logs.includes("match.log") ? "กำลังจับคู่จุดระหว่างเฟรม"
      : logs.includes("project-images.log") ? "กำลังสร้างมุมมอง 360° และจับคู่จุดในภาพ"
      : logs.includes("features.log") ? (isX4 ? "กำลังค้นหาจุดเด่นในแต่ละเฟรม" : "กำลังคัดจุดเด่นและกันคนออกก่อนจับคู่ภาพ")
      : logs.includes("mask_people.log") ? (isX4 ? "กำลังตรวจคนและผู้ถือกล้องจากทั้งสองเลนส์" : "กำลังตรวจคนและติดตามการเคลื่อนไหว")
      : "กำลังคัดเฟรมที่คมชัดตลอดคลิป";
  }
  if (state.stage === "done") Object.assign(state, await completionInfo(folder));
  if (["train", "detail", "surface"].includes(state.stage)) {
    let file = state.stage === "detail" ? "detail.log" : "training.log";
    if (state.stage === "surface") {
      const logs = await readdir(path.join(folder, "reconstruction/logs")).catch(() => []);
      if (logs.includes("render-audit.log")) {
        state.detail = "กำลังตรวจร่องรอยคนในภาพเรนเดอร์";
        file = null;
      } else if (logs.includes("comparison.log") || logs.includes("repair-comparison.log")) {
        state.detail = "กำลังเปรียบเทียบภาพและความลึกจากมุมที่กันไว้";
        file = null;
      } else {
        file = logs.includes("refine_x4.log") ? "refine_x4.log" : "stereo_seeds.log";
      }
    }
    const log = file && await open(path.join(folder, "reconstruction/logs", file), "r").catch(() => null);
    if (log) {
      try {
        const size = (await log.stat()).size;
        const tail = Buffer.alloc(Math.min(size, 4096));
        await log.read(tail, 0, tail.length, size - tail.length);
        const text = tail.toString();
        const step = [...text.matchAll(/^(?:surface )?step=(\d+)(?:\/(\d+))? /gm)].at(-1);
        const stereo = [...text.matchAll(/^(\d+)\/(\d+) refs/gm)].at(-1);
        if (stereo) state.detail = `ตรวจความลึกแล้ว ${stereo[1]} จาก ${stereo[2]} มุม`;
        if (step) {
          const limit = state.steps || Number(step[2] || text.match(/training loop steps=(\d+)/)?.[1]);
          const total = limit ? ` จาก ${limit.toLocaleString("th-TH")}` : "";
          state.detail = `เทรนแล้ว ${Number(step[1]).toLocaleString("th-TH")}${total} รอบ`;
        }
      } finally { await log.close(); }
    }
  }
  const live = await access(path.join(folder, "live/cameras.json")).then(() => true, e => {
    if (e.code === "ENOENT") return false;
    throw e;
  });
  if (state.stage === "export") {
    const logs = await readdir(path.join(folder, "reconstruction/logs")).catch(() => []);
    if (logs.includes("preview-audit.log")) state.detail = "กำลังตรวจวิดีโอที่ส่งออกและทวนสอบไฟล์";
    else if (logs.includes("render_flight.log")) state.detail = "กำลังเรนเดอร์วิดีโอจากโมเดลที่ระบบเลือก";
  }
  const preview = !withImage || state.stage === "done" ? null : await latestPreview(folder);
  return { ...job, ...state, preview, live };
}

async function createJob(req, res) {
  const mode = req.headers["x-scene-mode"] || "detail";
  const video = await selectedVideo(req.headers["x-video-token"]);
  const { name, info: { size } } = video;
  const isX4 = /\.insv$/i.test(name);
  const selected = scenePreset(isX4 ? "x4" : "normal", mode);
  if (!selected) throw problem(400, "รูปแบบการประมวลผลไม่ถูกต้อง");
  const settings = { resolution: selected.resolution };
  for (const [header, key] of [["x-frame-count", "frameCount"], ["x-resolution", "resolution"]]) {
    const raw = req.headers[header];
    if (raw === undefined) continue;
    const value = Number(raw);
    const allowed = key === "frameCount"
      ? value >= 8 && value <= (isX4 ? 150 : 720)
      : selected.resolutions.includes(value);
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
    settings.frameRate = selected.rate;
    if (selected.adaptive) settings.adaptiveSampling = true;
  }
  try { await access(python); } catch { throw problem(503, "ยังไม่ได้ตั้งค่า MLX บนเครื่องนี้ ดูขั้นตอน setup_mlx ใน README"); }
  const id = randomUUID();
  const folder = path.join(jobs, id);
  await mkdir(path.join(folder, "source"), { recursive: true });
  let started = false;
  try {
    await linkVideo(video, folder);
    const job = { id, name, size, linked: true, mode, ...settings, created: new Date().toISOString() };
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
  if (req.method === "GET" && req.url === "/api/walks") {
    const base = path.join(root,"output","routes");
    const folders = await readdir(base,{withFileTypes:true}).catch(err => {
      if (err.code === "ENOENT") return [];
      throw err;
    });
    const names = [];
    for (const entry of folders) {
      if (entry.isDirectory() && /^[A-Za-z0-9_-]+$/.test(entry.name) &&
          await access(path.join(base,entry.name,"walk.json")).then(()=>true,()=>false)) names.push(entry.name);
    }
    return json(res,200,names.sort());
  }
  if (["GET", "HEAD"].includes(req.method) && parts[2] === "routes") {
    return publishedRoute(req, res, root, parts.slice(3).join("/"));
  }
  if (req.method === "POST" && req.url === "/api/drop-video" && req.headers["x-video-sample"]) {
    let name;
    try { name = decodeURIComponent(req.headers["x-video-name"] || ""); }
    catch { throw problem(400, "ชื่อไฟล์ไม่ถูกต้อง"); }
    await mkdir(jobs, { recursive: true });
    const selected = await matchDrop(path.join(root, "input_data"), jobs, name,
      Number(req.headers["x-video-size"]), req.headers["x-video-sample"]);
    return json(res, 200, selected);
  }
  if (req.method === "POST" && req.url === "/api/pick-video" && req.headers["x-studio-picker"] === "1") {
    await mkdir(jobs, { recursive: true });
    return json(res, 200, await pickVideo(jobs));
  }
  if (["GET", "HEAD"].includes(req.method) && parts.length === 4 && parts[2] === "video") {
    return previewVideo(req, res, parts[3]);
  }
  if (req.method === "GET" && parts.length === 4 && parts[2] === "capacity" && ["x4", "normal"].includes(parts[3])) {
    await mkdir(jobs, { recursive: true });
    const ids = (await readdir(jobs)).filter(id => idPattern.test(id));
    return json(res, 200, await storageProfile(jobs, ids, parts[3] === "x4" ? "x4" : "perspective"));
  }
  if (req.method === "GET" && parts.length===3 && parts[2]==="offline") {
    const params=new URL(req.url,"http://localhost").searchParams;
    const job=params.get("job"), scene=params.get("scene") || "";
    if ((job && !idPattern.test(job)) || !/^[a-zA-Z0-9_-]{0,64}$/.test(scene)) throw problem(400,"ไม่พบฉาก");
    const folder=job ? path.join(jobs,job,"scene") : path.join(root,"web/public/scene",scene);
    if (job && params.get("model") === "automatic") {
      return publishedFile(req, res, path.join(jobs, job), "offline.html", "text/html; charset=utf-8",
        {download: `splat-studio-${job.slice(0, 8)}.html`});
    }
    const {offlineViewer}=await import("./offline.js");
    const html=await offlineViewer(folder,params.get("model"));
    res.writeHead(200,{"Content-Type":"text/html; charset=utf-8","Content-Disposition":'attachment; filename="splat-studio.html"'});
    return res.end(html);
  }
  if (parts.length === 3 && parts[2] === "jobs") {
    if (req.method === "POST") return createJob(req, res);
    if (req.method === "GET") {
      await mkdir(jobs, { recursive: true });
      const ids = (await readdir(jobs)).filter(id => idPattern.test(id));
      const records = await Promise.all(ids.map(id => readJob(id).catch(e => {
        if (e.code === "ENOENT") return null; // Job metadata is still being written.
        throw e;
      })));
      if (await routesAvailable(root)) res.setHeader("X-Studio-Routes", "1");
      return json(res, 200, records.filter(Boolean).sort((a, b) => b.created.localeCompare(a.created)));
    }
  }
  if (req.method === "POST" && parts.length === 5 && parts[2] === "jobs" && idPattern.test(parts[3]) && parts[4] === "stop") {
    const folder = path.join(jobs, parts[3]);
    const job = await readJob(parts[3]);
    if (!finished.has(job.stage) && job.stage !== "stopping") {
      const pid = await workerPid(folder).catch(e => { if (e.code !== "ENOENT") throw e; });
      if (!pid) throw problem(409, "สถานะงานเปลี่ยนไป กรุณาลองอีกครั้ง");
      try { process.kill(-pid, "SIGKILL"); }
      catch (e) { if (e.code !== "ESRCH") throw e; }
      const marker = path.join(folder, `stop-${randomUUID()}.tmp`);
      await writeFile(marker, String(pid));
      await rename(marker, path.join(folder, "stop-request"));
    }
    res.writeHead(204);
    return res.end();
  }
  if (req.method === "DELETE" && parts.length === 4 && parts[2] === "jobs" && idPattern.test(parts[3])) {
    const folder = path.join(jobs, parts[3]);
    const job = await readJob(parts[3]);
    if (!finished.has(job.stage)) throw problem(409, "กรุณารอให้งานประมวลผลเสร็จก่อนลบ");
    const deleting = path.join(jobs, `.deleting-${parts[3]}`);
    await rename(folder, deleting);
    try {
      await rm(deleting, { recursive: true, maxRetries: 3 });
      measuredJobs.delete(folder);
    } catch (error) {
      await rename(deleting, folder);
      throw error;
    }
    res.writeHead(204);
    return res.end();
  }
  if (req.method === "GET" && parts.length === 5 && parts[2] === "jobs" && idPattern.test(parts[3]) && parts[4] === "processing") {
    const job = await readJob(parts[3], false);
    if (job.stage !== "done" || !job.processing) throw problem(404, "ไม่มีบันทึกการประมวลผล");
    return json(res, 200, job.processing);
  }
  if (req.method === "GET" && parts.length === 5 && parts[2] === "jobs" && idPattern.test(parts[3]) && parts[4] === "report") {
    const job = await readJob(parts[3], false);
    if (job.stage !== "done" || !job.automatic?.hasReport) throw problem(404, "ไม่พบรายงาน");
    return publishedFile(req, res, path.join(jobs, parts[3]), "quality-report.md",
      "text/plain; charset=utf-8", {report: true, download: `report-${parts[3]}.md`});
  }
  if (req.method === "GET" && parts.length === 5 && parts[2] === "jobs" && idPattern.test(parts[3]) &&
      ["observations", "source-review"].includes(parts[4])) {
    const job = await readJob(parts[3], false);
    const source = parts[4] === "source-review";
    const available = source ? job.automatic?.hasSourceReview : job.automatic?.hasObservations;
    if (job.stage !== "done" || !available) throw problem(404, "ไม่พบหลักฐานภาพต้นทาง");
    return publishedFile(req, res, path.join(jobs, parts[3]), source ? "source-review.html" : "observation-proof.html",
      "text/html; charset=utf-8", {report: true});
  }
  if (req.method === "GET" && parts.length === 6 && parts[2] === "jobs" && idPattern.test(parts[3]) && parts[4] === "live") {
    const folder = path.join(jobs, parts[3], "live");
    const asset = parts[5];
    if (asset === "clock.json") {
      const job = await readJob(parts[3], false);
      if (job.stage !== "done" || !job.automatic?.hasCaptureClock) throw problem(404, "ไม่พบเวลาถ่ายภาพ");
      const name = job.automatic.hasCameraTrack ? "camera-track.json" : "sampling.json";
      return publishedFile(req, res, path.join(jobs, parts[3]), name, types.json, {report: true});
    }
    if (asset === "state") {
      const job = await readJob(parts[3], false);
      const latest = await readFile(path.join(folder, "latest.json"), "utf8").catch(e => {
        if (e.code === "ENOENT") return null;
        throw e;
      });
      return json(res, 200, { name: job.name, stage: job.stage, error: job.error, cameras: job.live, model: JSON.parse(latest) });
    }
    if (!/^(cameras\.json|points\.ply|(?:train|surface|detail)-\d+\.ply)$/.test(asset)) throw problem(404, "ไม่พบไฟล์พรีวิว");
    // Open before stat so rotating snapshots can be unlinked while this request streams.
    const handle = await open(path.join(folder, asset), "r");
    try {
      res.writeHead(200, { "Content-Type": asset.endsWith(".json") ? types.json : types.ply,
        "Content-Length": (await handle.stat()).size, "Cache-Control": "private, max-age=3600" });
      return await pipeline(handle.createReadStream(), res);
    } finally { await handle.close(); }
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
    if (/^((preview|surfaces|polished)\.mp4|scene\.json|(model|surfaces|detail|polished)\.(spz|ply)|views\/(?:[ab]_(?:mid|left|right|up|down)\/)?frame_\d+\.webp|texture-views\/(index\.json|k\d{2}\.(bin|webp)))$/.test(asset)) {
      return publishedFile(req, res, path.join(jobs, parts[3]), asset, types[asset.split(".").at(-1)]);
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
        if (e.code === "ENOSPC") return json(res, 507, { error: "พื้นที่บนเครื่องไม่พอสำหรับบันทึกงานนี้" });
        const code = e.status || (e.code === "ENOENT" ? 404 : 500);
        if (code === 500) console.error("Splat Studio", e);
        json(res, code, { error: e.status ? e.message : code === 404 ? "ไม่พบไฟล์" : "เซิร์ฟเวอร์อ่านหรือบันทึกงานไม่สำเร็จ" });
      });
    });
  };
  return { name: "local-splat-studio", configureServer: install, configurePreviewServer: install };
}
