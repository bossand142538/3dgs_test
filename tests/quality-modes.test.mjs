import assert from "node:assert/strict";
import { test } from "node:test";
import { presets, scenePreset } from "../web/quality-modes.js";

test("high resolution uses the detailed capture schedule and a distinct training grid", () => {
  for (const [kind, detail, high] of [["normal",1600,2880],["x4",1152,1792]]) {
    const regular = scenePreset(kind, "detail");
    const ultra = scenePreset(kind, "ultra");
    assert.equal(regular.resolution, detail);
    assert.equal(ultra.resolution, high);
    assert.equal(regular.rate, ultra.rate);
    assert.equal(regular.limit, ultra.limit);
    assert.ok(ultra.resolutions.every(v => v > detail));
    assert.ok(!regular.resolutions.includes(high));
    for (const key of Object.keys(presets[kind].modes)) {
      const {resolutions, resolution} = scenePreset(kind, key);
      assert.ok(resolutions.includes(resolution));
    }
  }
});

test("invalid source or mode cannot create an unsupported worker job", () => {
  for (const token of [undefined, "unknown", "__proto__", "constructor", "toString"]) {
    assert.equal(scenePreset(token,"ultra"),null);
    assert.equal(scenePreset("x4",token),null);
  }
});

test("automatic motion sampling budgets include a second read but explicit rates stay fixed", async () => {
  const { samplingBounds } = await import("../web/quality-modes.js");
  assert.deepEqual(samplingBounds("normal", "preview", 4, false, 101.65), { auto: true, count: 407, maximum: 448 });
  assert.deepEqual(samplingBounds("normal", "preview", 4, true, 101.65), { auto: false, count: 407, maximum: 176 });
  assert.deepEqual(samplingBounds("normal", "surface", 5, false, 25.3), { auto: true, count: 127, maximum: 203 });
  assert.equal(samplingBounds("normal", "surface", 6, false, 100).maximum, 300);
  assert.equal(samplingBounds("normal", "detail", 8, false, 81).auto, false);
  assert.equal(samplingBounds("normal", "ultra", 8, false, 81).auto, false);
  assert.deepEqual(samplingBounds("x4", "preview", 1, false, 243), { auto: false, count: 243, maximum: 243 });
  assert.equal(samplingBounds("normal", "preview", 4, false, undefined).maximum, 448);
});
