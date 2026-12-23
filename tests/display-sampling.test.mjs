import assert from "node:assert/strict";
import { test } from "node:test";
import { displayKernel, farLimit, nearLimit, trainedProjection } from "../web/display-sampling.js";

test("clip control uses a measured X4 distance within the current scene", () => {
  const meta = {radius: 10, processing: {camera: "x4", viewerNearLimit: 0.19}};
  assert.equal(nearLimit(meta, 0.06), 0.19);
  assert.equal(nearLimit(meta, 0.25), null);
  assert.equal(nearLimit({radius: 10}, 0.06), null);
  for (const value of [NaN, Infinity, -3, 0, 12, "0.5"]) {
    meta.processing.viewerNearLimit = value;
    assert.equal(nearLimit(meta, 0.06), null);
  }
});

test("new automatic views use training depth order and the same alpha support", () => {
  assert.equal(trainedProjection.sortRadial, false);
  assert.equal(trainedProjection.minAlpha, 1 / 255);
  assert.equal(trainedProjection.maxStdDev, 3.33);
});

test("the viewer and MLX use the same projected area at the drawing buffer dimensions", () => {
  const settings = {focalArea: 960 * 920, strength: 0.5};
  const p = [2, 0, 0, 0, 0, 2];
  const result = displayKernel(settings, p, 480, 460);
  assert.equal(result.preBlurAmount, 0.0375);
  assert.equal(result.preBlurAmount + result.blurAmount, 0.3);
  assert.equal(displayKernel(settings, p, 1920, 1840).preBlurAmount, 0.15);
  assert.throws(() => displayKernel({focalArea: 0, strength: 1}, p, 1920, 1840));
});

test("X4 skies beyond 50 camera radii remain visible even with scaled SPZ coordinates", () => {
  const meta = {
    radius: 18.49, automatic: {camera: "x4"},
    models: [{model: "scene.spz"}], shots: [{position: [3, 4, 0]}],
  };
  assert.ok(meta.radius * 50 < 1183);
  assert.ok(farLimit(meta) > 1183);
  meta.models[0].spzWorldScale = 4;
  assert.ok(farLimit(meta) > Math.sqrt(3) * 2048 * 4 + 5);
  assert.equal(farLimit({...meta, farClip: 25000}), 25000);
  assert.equal(farLimit({...meta, automatic: {camera: "perspective"}}), meta.radius * 50);
  assert.equal(farLimit({...meta, models: [{model: "scene.ply"}]}), meta.radius * 50);
  assert.equal(farLimit({radius: 3, farClip: 600}), 600);
});
