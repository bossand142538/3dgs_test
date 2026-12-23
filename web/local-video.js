import { videoSample } from "./video-sample.js";
import { execFile } from "node:child_process";
import { randomUUID } from "node:crypto";
import { open, realpath, stat, symlink } from "node:fs/promises";
import path from "node:path";
import { pipeline } from "node:stream/promises";
import { promisify } from "node:util";
import { movieDuration } from "./clip-estimate.js";

const exec = promisify(execFile);
const selections = new Map();
const formats = { mp4: "video/mp4", mov: "video/quicktime", m4v: "video/mp4", webm: "video/webm", mkv: "video/x-matroska", insv: "application/octet-stream" };
const error = message => Object.assign(new Error(message), { status: 400 });


// A drop provides a basename, never an arbitrary filesystem path.
export async function matchDrop(inputs, jobs, name, size, sample) {
  const mismatch = () => error("ไม่พบไฟล์ที่ตรงกันใน input_data กรุณาใช้ปุ่มเลือกไฟล์สำหรับวิดีโอจากที่อื่น");
  if (!name || path.basename(name) !== name || !Object.hasOwn(formats, path.extname(name).slice(1).toLowerCase())
      || !Number.isSafeInteger(size) || size <= 0 || !/^[a-f0-9]{64}$/.test(sample)) throw mismatch();
  const folder = await realpath(inputs).catch(() => null);
  if (!folder) throw mismatch();
  const source = await realpath(path.join(folder, name)).catch(() => null);
  if (!source || path.dirname(source) !== folder) throw mismatch();
  return registerVideo(source, jobs, { size, sample, mismatch });
}

export async function pickVideo(jobs) {
  const script = `try
    activate
    return POSIX path of (choose file with prompt "เลือกวิดีโอต้นฉบับสำหรับ Splat Studio")
  on error number -128
    return ""
  end try`;
  const { stdout } = await exec("/usr/bin/osascript", ["-e", script]);
  const file = stdout.replace(/\n$/, "");
  return file ? registerVideo(file, jobs) : null;
}

export async function registerVideo(file, jobs, drop) {
  const source = await realpath(file);
  const name = path.basename(source);
  const ext = path.extname(name).slice(1).toLowerCase();
  if (!Object.hasOwn(formats, ext)) throw error("เลือกไฟล์ MP4, MOV, M4V, WebM, MKV หรือ INSV");
  if (source.startsWith((await realpath(jobs)) + path.sep)) throw error("เลือกต้นฉบับที่อยู่นอกโฟลเดอร์งาน Splat Studio");
  const handle = await open(source);
  try {
    const info = await handle.stat();
    const { size } = info;
    if (!info.isFile() || !size) throw error("กรุณาเลือกไฟล์วิดีโอที่มีข้อมูล");
    if (drop) {
      if (size !== drop.size) throw drop.mismatch();
      const sample = await videoSample(size, async (offset, length) => {
        const buffer = Buffer.alloc(length);
        const { bytesRead } = await handle.read(buffer, 0, length, offset);
        return buffer.subarray(0, bytesRead);
      });
      if (sample !== drop.sample) throw drop.mismatch();
    }
    const duration = ext === "insv" ? await movieDuration({
      size, slice: (start, end) => ({ async arrayBuffer() {
        const buffer = new ArrayBuffer(end - start);
        await handle.read(new Uint8Array(buffer), 0, end - start, start);
        return buffer;
      } }),
    }) : undefined;
    const token = randomUUID();
    selections.set(token, { source, name, info, type: formats[ext] });
    setTimeout(() => selections.delete(token), 3600000).unref();
    return { token, name, size, duration };
  } finally {
    await handle.close();
  }
}

export async function selectedVideo(token) {
  const video = selections.get(token);
  if (!video) throw error("กรุณาเลือกไฟล์ต้นฉบับอีกครั้ง");
  const current = await stat(video.source).catch(() => null);
  if (!current || ["dev", "ino", "size", "mtimeMs"].some(key => current[key] !== video.info[key])) {
    throw error("ไฟล์ต้นฉบับถูกย้ายหรือเปลี่ยนแปลง กรุณาเลือกใหม่");
  }
  return video;
}

export async function linkVideo(video, folder) {
  await symlink(video.source, path.join(folder, "source", video.name));
}

export async function previewVideo(req, res, token) {
  const { source, info: { size }, type } = await selectedVideo(token);
  const range = req.headers.range;
  const match = /^bytes=(\d+)-(\d*)$/.exec(range);
  const start = Number(match?.[1] || 0);
  const end = Math.min(size - 1, Number(match?.[2] || size - 1));
  if (range && (!match || start > end)) {
    res.writeHead(416, { "Content-Range": `bytes */${size}` });
    return res.end();
  }
  const handle = await open(source);
  try {
    res.writeHead(range ? 206 : 200, {
      "Content-Type": type, "Cache-Control": "no-store", "Accept-Ranges": "bytes",
      "Content-Length": end - start + 1, "X-Content-Type-Options": "nosniff",
      ...(range && { "Content-Range": `bytes ${start}-${end}/${size}` }),
    });
    if (req.method === "HEAD") return res.end();
    await pipeline(handle.createReadStream({ start, end }), res);
  } finally {
    await handle.close();
  }
}
