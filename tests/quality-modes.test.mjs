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
