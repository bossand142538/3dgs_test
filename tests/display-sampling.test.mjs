import assert from "node:assert/strict";
import { test } from "node:test";
import { displayKernel, trainedProjection } from "../web/display-sampling.js";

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
