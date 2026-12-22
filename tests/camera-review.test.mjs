import assert from "node:assert/strict";
import { createHash } from "node:crypto";
import { mkdtemp, mkdir, rm, writeFile } from "node:fs/promises";
import os from "node:os";
import path from "node:path";
import { test } from "node:test";
import { cameraReview, hasCaptureClock } from "../web/camera-review.js";

test("only compare selected trajectories on the same test pairs with intact evidence", async t => {
  const dir = await mkdtemp(path.join(os.tmpdir(), "pose-test-"));
  t.after(() => rm(dir, { force: true, recursive: true }));
  await mkdir(path.join(dir, "sfm"));
  const evidence = {};
  async function save(name, value) {
    const data = Buffer.from(JSON.stringify(value));
    evidence[name] = { bytes: data.length, sha256: createHash("sha256").update(data).digest("hex") };
    await writeFile(path.join(dir, name), data);
  }
  const section = (pairs, agreement) => ({ validation: { revisits: { pairs, agreement } } });
  const original = section(61, .45);
  const candidate = section(61, .62);
  assert.equal(await cameraReview(dir), undefined);
  await save("loop-closure.json", { accepted: false, original, candidate });
  assert.equal(await cameraReview(dir, evidence), undefined);
  await save("loop-closure.json", { accepted: true, original, candidate: section(21, .7) });
  assert.equal(await cameraReview(dir, evidence), undefined);
  await save("loop-closure.json", { accepted: true, original, candidate });
  assert.deepEqual(await cameraReview(dir, evidence), { revisits: { pairs: 61, before: .45, after: .62 } });
  evidence["loop-closure.json"].sha256 = "";
  assert.equal(await cameraReview(dir, evidence), undefined);
  await save("sfm/pose-support.json", { applied: true, before: { captures: 69 }, after: { captures: 76 }, extra: { selected: 20 } });
  await save("sfm/lens-review.json", { applied: true, reservedTracks: 901 });
  assert.deepEqual(await cameraReview(dir, evidence), { recovered: { added: 7, support: 20 }, lensTracks: 901 });
});

test("only show an inspector for decoded exposure times", async t => {
  const dir = await mkdtemp(path.join(os.tmpdir(), "clock-test-"));
  t.after(() => rm(dir, { force: true, recursive: true }));
  const file = path.join(dir, "sampling.json");
  const data = Buffer.from(JSON.stringify({ clock: "decoded" }));
  const evidence = { "sampling.json": { bytes: data.length, sha256: createHash("sha256").update(data).digest("hex") } };
  assert.equal(await hasCaptureClock(dir), false);
  await writeFile(file, data);
  assert.equal(await hasCaptureClock(dir, evidence), true);
  const other = Buffer.from(JSON.stringify({ clock: "nominal" }));
  await writeFile(file, other);
  assert.equal(await hasCaptureClock(dir, evidence), false);
  evidence["sampling.json"].sha256 = createHash("sha256").update(other).digest("hex");
  assert.equal(await hasCaptureClock(dir, evidence), false);
});
