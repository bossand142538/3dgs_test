import { readFile, statfs } from "node:fs/promises";
import path from "node:path";
import { recorded } from "./recorded-report.js";

const positive = n => Number.isSafeInteger(n) && n > 0;
const sum = items => Object.values(items).reduce((s, v) => s + v.bytes, 0);

export async function inputProfile(dir, camera) {
  const { evidence, automatic } = JSON.parse(await readFile(path.join(dir, "provenance.json"), "utf8"));
  const grid = automatic?.trainingGrid;
  if (!automatic?.renderedViewsOnly || automatic.camera !== camera ||
      grid?.length !== 2 || !grid.every(positive) || !evidence?.["training-inputs.json"]) return;
  const [sample, capture, photos] = await Promise.all([
    recorded(dir, evidence, "sampling.json"),
    recorded(dir, evidence, "training-inputs.json", 32 * 1024 ** 2),
    recorded(dir, evidence, "observations/manifest.json", 16 * 1024 ** 2),
  ]);
  if (!capture?.files || !positive(sample?.selected)) return;
  const base = sum(capture.files) / sample.selected;
  if (!Number.isFinite(base) || base <= 0) return;
  const result = { base };
  // Divide by physical captures, which already include all ten X4 directions.
  if (photos?.images && positive(photos.exposures?.length)) {
    const detail = sum(photos.images) / photos.exposures.length / Math.max(...grid) ** 2;
    if (Number.isFinite(detail) && detail > 0) result.detail = detail;
  }
  return result;
}

export async function storageProfile(folder, ids, camera) {
  const disk = await statfs(folder);
  const profiles = [];
  for (const id of ids) {
    const dir = path.join(folder, id, "reconstruction");
    const profile = await inputProfile(dir, camera).catch(() => null);
    if (profile) profiles.push(profile);
    if (profiles.length === 5) break;
  }
  return { available: disk.bavail * disk.bsize, profiles };
}
