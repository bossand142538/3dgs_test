// node scripts/merge-local.mjs NAME UUID:0 UUID:OFFSET [UUID:OFFSET ...]
import { createHash } from "node:crypto";
import { mkdir, readFile, writeFile } from "node:fs/promises";
import path from "node:path";
import { fileURLToPath } from "node:url";
import { cameraTrack } from "../web/camera-track.js";
import { mergeLocal } from "./colab/route_merge.mjs";

const root = fileURLToPath(new URL("../", import.meta.url));
const [title, ...segments] = process.argv.slice(2);
if (!title || !/^[\w-]+$/.test(title) || segments.length < 2)
  throw Error("Usage: node scripts/merge-local.mjs NAME UUID:0 UUID:FRAME_OFFSET ...");
const jobs = [];
for (const segment of segments) {
  const match = /^([a-f0-9]{8}-(?:[0-9a-f]{4}-){3}[0-9a-f]{12}):(\d+)$/.exec(segment);
  if (!match) throw Error("Invalid job: " + segment);
  const [, id, offset] = match;
  const dir = path.join(root, "work/studio", id);
  const record = JSON.parse(await readFile(path.join(dir, "reconstruction/provenance.json"), "utf8"));
  if (!record.completed || record.job.id !== id) throw Error("Incomplete job: " + id);
  async function checked(name, proof) {
    const bytes = await readFile(path.join(dir, name));
    if (createHash("sha256").update(bytes).digest("hex") !== proof.sha256)
      throw Error("Changed file: " + name);
    return JSON.parse(bytes.toString("utf8"));
  }
  const scene = await checked("scene/scene.json", record.assets["scene.json"]);
  const track = await checked("reconstruction/camera-track.json", record.evidence["camera-track.json"]);
  const cameras = cameraTrack(track.cameras, track);
  if (!cameras) throw Error("No measured camera track: " + id);
  jobs.push({
    id,
    offset: Number(offset),
    steps: cameras.steps,
    direction: cameras.directions[0],
    model: scene.models.find((m) => m.id === scene.defaultModel),
    up: scene.up,
    proof: record.assets["model.spz"],
  });
}
const route = mergeLocal(title, jobs);
const out = path.join(root, "output/routes", title);
await mkdir(out, { recursive: true });
await writeFile(path.join(out, "walk.json"), JSON.stringify(route), { flag: "wx" });
console.log("http://127.0.0.1:4173/viewer.html?route=" + title);
