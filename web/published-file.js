import { createHash } from "node:crypto";
import { open, readFile } from "node:fs/promises";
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
  try {
    const info = await handle.stat();
    if (record) await checkContents(handle, info, expected);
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
