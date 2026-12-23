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

test("show near-view losses alongside accepted returns and never display a rejected candidate", async t => {
  const dir = await mkdtemp(path.join(os.tmpdir(), "return-test-"));
  t.after(() => rm(dir, { force: true, recursive: true }));
  const review = async loop => {
    const data = Buffer.from(JSON.stringify(loop));
    const evidence = { "loop-closure.json": { bytes: data.length, sha256: createHash("sha256").update(data).digest("hex") } };
    await writeFile(path.join(dir, "loop-closure.json"), data);
    return cameraReview(dir, evidence);
  };
  const section = (far, near, count = 89) => ({
    validation: { revisits: { pairs: 75, agreement: far }, local: { pairs: count, agreement: near } },
  });
  const accepted = {
    accepted: true, selected: "resection", original: section(.25, .95), candidate: section(.87, .93),
    resection: { anchors: 94, recheckedPairs: 172 },
  };
  assert.deepEqual(await review(accepted), {
    revisits: { pairs: 75, before: .25, after: .87 },
    local: { pairs: 89, before: .95, after: .93 },
    resection: { anchors: 94, pairs: 172 },
  });
  for (const candidate of [section(.87, .99, 88), section(.87, null), section(.87, 1.4)]) {
    assert.equal((await review({ ...accepted, candidate })).local, undefined);
  }
  assert.deepEqual(await review({ accepted: false, selected: "global/0", original: accepted.original, resectionAttempt: accepted.candidate }), {
    unchanged: { pairs: 75, agreement: .25 },
  });
  assert.equal(await review({ accepted: "true", original: accepted.original, candidate: accepted.candidate }), undefined);
});

test("a denser capture is shown only with intact evidence of improved image spacing", async t => {
  const dir = await mkdtemp(path.join(os.tmpdir(), "sampling-test-"));
  t.after(() => rm(dir, { force: true, recursive: true }));
  async function proof(motionSampling) {
    const data = Buffer.from(JSON.stringify({ clock: "decoded", selected: 240, motionSampling }));
    await writeFile(path.join(dir, "sampling.json"), data);
    return { "sampling.json": { bytes: data.length, sha256: createHash("sha256").update(data).digest("hex") } };
  }
  const motion = { initialSelected: 173, rate: 8, initialSpacing: .1, spacing: .05 };
  const evidence = await proof(motion);
  assert.deepEqual(await cameraReview(dir, evidence), { motionSampling: { initial: 173, selected: 240, rate: 8 } });
  assert.equal(await cameraReview(dir, await proof({ ...motion, spacing: .2 })), undefined);
  assert.equal(await cameraReview(dir, await proof({ ...motion, initialSelected: 300 })), undefined);
  assert.equal(await cameraReview(dir, evidence), undefined);
});

test("report edge-only training exclusions only from complete recorded evidence", async t => {
  const dir = await mkdtemp(path.join(os.tmpdir(), "mask-report-"));
  t.after(() => rm(dir, { force: true, recursive: true }));
  const evidence = {};
  async function save(name, value) {
    const data = Buffer.from(JSON.stringify(value));
    evidence[name] = { bytes: data.length, sha256: createHash("sha256").update(data).digest("hex") };
    await writeFile(path.join(dir, name), data);
  }
  await save("sampling.json", { selected: 10 });
  const report = "silhouette-review.json";
  const edgeReview = { checked: 8, extended: 1, newPixels: { "frame_00001.jpg": 70 } };
  for (const bad of [{ checked: 11 }, { extended: -1 }, { extended: 3 }, { newPixels: [70] }, { newPixels: { a: 0 } }]) {
    await save(report, { edgeReview: { ...edgeReview, ...bad } });
    assert.equal(await cameraReview(dir, evidence), undefined);
  }
  await save(report, { edgeReview });
  assert.deepEqual(await cameraReview(dir, evidence), { edgeMasks: { checked: 8, extended: 1 } });
  await writeFile(path.join(dir, report), "{}");
  assert.equal(await cameraReview(dir, evidence), undefined);
});
