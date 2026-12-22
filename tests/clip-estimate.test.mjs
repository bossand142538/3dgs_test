import assert from "node:assert/strict";
import { createHash } from "node:crypto";
import { mkdir, mkdtemp, rm, writeFile } from "node:fs/promises";
import os from "node:os";
import path from "node:path";
import { test } from "node:test";
import { estimateInputs, movieDuration } from "../web/clip-estimate.js";
import { inputProfile } from "../web/storage-profile.js";

function box(name, payload = Buffer.alloc(0)) {
  const b = Buffer.alloc(8);
  b.writeUInt32BE(payload.length + b.length, 0);
  b.write(name, 4);
  return Buffer.concat([b, payload]);
}

function movie(version, scale, duration) {
  const h = Buffer.alloc(32);
  h.writeUInt8(version);
  h.writeUInt32BE(scale, version ? 20 : 12);
  if (version) h.writeBigUInt64BE(BigInt(duration), 24);
  else h.writeUInt32BE(duration, 16);
  return box("moov", Buffer.concat([box("free"), box("mvhd", h)]));
}

test("read original movie clocks without copying the media stream", async () => {
  assert.equal(await movieDuration(new Blob([box("ftyp"), movie(0, 30000, 3003)])), 0.1001);
  const large = 48 * 1024 ** 3;
  const first = Buffer.alloc(16);
  first.writeUInt32BE(1);
  first.write("mdat", 4);
  first.writeBigUInt64BE(BigInt(large), 8);
  const last = movie(1, 10000000, 17991000000);
  const file = {
    size: large + last.length,
    slice(start, end) {
      assert.ok(end - start <= 32);
      if (start === 0) return new Blob([first]);
      assert.ok(start >= large);
      return new Blob([last.subarray(start - large, end - large)]);
    },
  };
  assert.equal(await movieDuration(file), 1799.1);
});

test("no suggested duration on corrupted files or unknown clocks", async () => {
  for (const data of [
    Buffer.from("short"), Buffer.alloc(8), Buffer.from([0, 0, 0, 1, 0, 0, 0, 0]),
    movie(1, 0, 8), movie(0, 30, 0xffffffff), movie(2, 30, 90), movie(1, 30, 42).subarray(0, 30),
  ]) assert.equal(await movieDuration(new Blob([data])), undefined);
});

test("learn sizes per capture from verified manifests of the same camera", async t => {
  const folder = await mkdtemp(path.join(os.tmpdir(), "volume-test-"));
  t.after(() => rm(folder, { recursive: true, force: true }));
  await mkdir(path.join(folder, "observations"));
  const evidence = {};
  const automatic = { camera: "x4", trainingGrid: [20, 20], renderedViewsOnly: true };
  for (const [file, contents] of Object.entries({
    "training-inputs.json": { files: { left: { bytes: 300 }, right: { bytes: 100 } } },
    "sampling.json": { selected: 4 },
    "observations/manifest.json": { exposures: [[1], [2]], images: { a: { bytes: 4800 } } },
  })) {
    const text = JSON.stringify(contents);
    await writeFile(path.join(folder, file), text);
    evidence[file] = { bytes: Buffer.byteLength(text), sha256: createHash("sha256").update(text).digest("hex") };
  }
  await writeFile(path.join(folder, "provenance.json"), JSON.stringify({ evidence, automatic }));
  assert.equal(await inputProfile(folder, "perspective"), undefined);
  const profile = await inputProfile(folder, "x4");
  assert.deepEqual(profile, { base: 100, detail: 6 });
  assert.equal(estimateInputs(1000, 4, 20, [profile]), 11000);
  assert.equal(estimateInputs(1000, 4, 0, [profile]), 1400);
  assert.equal(estimateInputs(1000, 4, 20, [{ base: 500 }]), undefined);
  await writeFile(path.join(folder, "training-inputs.json"), "{}");
  assert.equal(await inputProfile(folder, "x4"), undefined);
});
