import { createHash } from "node:crypto";
import { constants } from "node:fs";
import { open, readFile, realpath, stat } from "node:fs/promises";
import path from "node:path";
import { pipeline } from "node:stream/promises";

function changed() {
  return Object.assign(new Error("ไฟล์ฉากหรือหลักฐานไม่ตรงกับผลที่ระบบสร้างไว้"), {status: 409});
}

// Cache only fingerprints of open files, never video or model bytes. A new
// inode or a change to size, timestamp or the recorded digest triggers a recheck.
const checked = new Map();
async function checkContents(handle, stats, expected) {
  if (!expected || stats.size !== expected.bytes || !stats.isFile()) throw changed();
  const key = [stats.dev, stats.ino, stats.size, stats.mtimeMs, stats.ctimeMs, expected.sha256].join("/");
  if (checked.has(key)) return checked.get(key);
  const verify = async () => {
    const hash = createHash("sha256");
    const block = Buffer.allocUnsafe(Math.min(1024 * 1024, stats.size));
    for (let at = 0; at < stats.size;) {
      const {bytesRead} = await handle.read(block, 0, Math.min(block.length, stats.size - at), at);
      if (!bytesRead) throw changed();
      hash.update(block.subarray(0, bytesRead));
      at += bytesRead;
    }
    const after = await handle.stat();
    if (hash.digest("hex") !== expected.sha256 || stats.ctimeMs !== after.ctimeMs ||
        stats.mtimeMs !== after.mtimeMs || stats.size !== after.size) throw changed();
  };
  const check = verify().catch(error => {
    checked.delete(key);
    throw error;
  });
  if (checked.size >= 128) checked.delete(checked.keys().next().value);
  checked.set(key, check);
  return check;
}

async function proof(folder, required) {
  try {
    const file = path.join(folder, "reconstruction", "provenance.json");
    const record = JSON.parse(await readFile(file, "utf8"));
    if (!record.assets || !record.evidence) throw changed();
    return record;
  } catch (error) {
    if (error.code !== "ENOENT") throw error;
    if (required) throw changed();
    const meta = JSON.parse(await readFile(path.join(folder, "scene", "scene.json"), "utf8"));
    if (meta.automatic?.renderedViewsOnly) throw changed();
    // Preserve historical Studio scenes created before provenance was recorded.
    return null;
  }
}

export function byteRange(range, size) {
  const match = /^bytes=(\d*)-(\d*)$/.exec(range);
  if (!match || (!match[1] && !match[2])) return null;
  const start = match[1] ? Number(match[1]) : Math.max(0, size - Number(match[2]));
  const end = match[1] && match[2] ? Math.min(size - 1, Number(match[2])) : size - 1;
  if (!Number.isSafeInteger(start) || !Number.isSafeInteger(end) || start > end) return null;
  return {start, end};
}

export async function publishedFile(req, res, folder, asset, type, options = {}) {
  const record = await proof(folder, Boolean(options.download || options.report));
  const group = options.report ? "evidence" : "assets";
  const directory = options.report ? "reconstruction" : "scene";
  const expected = record?.[group]?.[asset];
  if (record && !expected) throw Object.assign(new Error("ไม่พบไฟล์ในรายการส่งออก"), {status: 404});
  const file = path.join(folder, directory, asset);
  const handle = await open(file, "r");
  return streamFile(req, res, handle, type, options, record && expected);
}

// Only the public pages produced by route_collect, never the source INSVs,
// training manifests or the rest of output/. Resolve every parent as well.
const routePath = /^(?:index\.html|comparison\.html|[A-Za-z0-9_-]+\/(?:index\.html|walk\.json|preview\.mp4|sections\/\d{3,6}(?:[-_][A-Za-z0-9]+)*\/(?:detail\/)?viewer\.html))$/;
async function routeFile(root, asset) {
  if (routePath.test(asset)) {
    const file = path.join(root, "output", "routes", asset);
    if (await realpath(file) === file && (await stat(file)).isFile()) return file;
  }
  throw Object.assign(new Error("ไม่พบไฟล์เส้นทาง"), {status: 404});
}

export async function routesAvailable(root) {
  return routeFile(root, "index.html").then(() => true, () => false);
}

export async function publishedRoute(req, res, root, asset) {
  const file = await routeFile(root, asset);
  const video = file.endsWith(".mp4");
  if (file.endsWith("/walk.json")) {
    res.setHeader("X-Content-Type-Options","nosniff");
    const handle = await open(file, constants.O_RDONLY | constants.O_NOFOLLOW);
    return streamFile(req,res,handle,"application/json; charset=utf-8",{});
  }
  if (!video) {
    // Keep even an imported HTML viewer in its own opaque origin, isolated
    // from Studio jobs. The standalone viewer starts a local blob worker.
    res.setHeader("Content-Security-Policy", [
      "sandbox allow-scripts allow-downloads allow-popups allow-popups-to-escape-sandbox",
      "default-src 'none'", "style-src 'unsafe-inline'",
      "script-src 'unsafe-inline' 'wasm-unsafe-eval' blob:", "worker-src blob:",
      "img-src data: blob:", "connect-src data: blob:", "media-src 'self' blob: data:",
      "form-action 'none'", "base-uri 'none'", "frame-ancestors 'none'",
    ].join("; "));
    res.setHeader("Referrer-Policy", "no-referrer");
  }
  const handle = await open(file, constants.O_RDONLY | constants.O_NOFOLLOW);
  return streamFile(req, res, handle, video ? "video/mp4" : "text/html; charset=utf-8", {});
}

async function streamFile(req, res, handle, type, options, expected) {
  try {
    const info = await handle.stat();
    if (expected) await checkContents(handle, info, expected);
    const headers = {
      "Content-Type": type, "Content-Length": info.size,
      "X-Content-Type-Options": "nosniff", "Cache-Control": "private, no-cache",
    };
    if (options.download) headers["Content-Disposition"] = 'attachment; filename="' + options.download + '"';
    let range;
    if (type === "video/mp4") {
      headers["Accept-Ranges"] = "bytes";
      if (req.method === "GET" && req.headers.range) {
        range = byteRange(req.headers.range, info.size);
        if (!range) {
          res.writeHead(416, {"Content-Range": "bytes */" + info.size});
          return res.end();
        }
        headers["Content-Range"] = "bytes " + range.start + "-" + range.end + "/" + info.size;
        headers["Content-Length"] = range.end - range.start + 1;
      }
    }
    res.writeHead(range ? 206 : 200, headers);
    if (req.method === "HEAD") return res.end();
    await pipeline(handle.createReadStream({ ...range, autoClose: false }), res);
  } finally {
    await handle.close();
  }
}
