import { test } from "node:test";
import assert from "node:assert/strict";
import { cameraTrack, exposureTime, trackSegments } from "../web/camera-track.js";

const sample = { indices: [1, 4, 5, 9], selected: 4, sourceFrames: [1, 17, 23, 49], clock: "decoded", times: [0, 0.6, 0.86, 2.13] };
function camera(n, dir = "") {
  return { name: dir + "frame_" + String(n).padStart(5, "0") + ".jpg",
    aspect: 1.77, fov: 53, position: [n, 0, 0], forward: [0, 0, 1], up: [0, -1, 0] };
}

test("perspective follows actual selected exposures and never bridges a missing pose", () => {
  const { steps } = cameraTrack([camera(9), camera(4), camera(1)], sample);
  assert.deepEqual(steps.map(s => [s.index, s.time, s.frame]), [[0, 0, 1], [1, .6, 17], [3, 2.13, 49]]);
  assert.deepEqual(trackSegments(steps, "main"), [1, 0, 0, 4, 0, 0]);
});

test("a paired exposure contributes one time, with its ten separate directions", () => {
  const lenses = ["a", "b"].flatMap(l => ["mid", "left", "right", "up", "down"].map(v => l + "_" + v));
  const views = lenses.flatMap(d => [2, 1, 4, 3].map(n => camera(n, d + "/")));
  const result = cameraTrack(views, { ...sample, paired: true });
  assert.equal(result.steps.length, 4);
  assert.equal(result.steps[1].views.get("b_left").name, "b_left/frame_00002.jpg");
  assert.equal(result.steps[3].frame, 49);
  assert.equal(cameraTrack(views.slice(1), { ...sample, paired: true }), null);
});

test("no guessed times or ambiguous poses", () => {
  for (const change of [{ clock: "nominal" }, { times: [0, 1, 2, 2] }, { selected: 5 }, { sourceFrames: [] }]) {
    assert.equal(cameraTrack([camera(1), camera(4)], { ...sample, ...change }), null);
  }
  assert.equal(cameraTrack([camera(1), camera(4), camera(4)], sample), null);
  assert.equal(cameraTrack([camera(1), camera(7)], sample), null);
  for (const invalid of [{ fov: 0 }, { aspect: NaN }, { forward: [0, 0, 0] }, { up: [0, 0, 1] }]) {
    assert.equal(cameraTrack([camera(1), { ...camera(4), ...invalid }], sample), null);
  }
  assert.equal(exposureTime(59.999), "01:00.00");
});
