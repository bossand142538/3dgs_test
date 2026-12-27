import test from "node:test";
import assert from "node:assert/strict";
import { mergeLocal, mergeRoute } from "../scripts/colab/route_merge.mjs";
import { locationAt, plan, headings } from "../web/walk-track.js";

function fixture() {
  const scenes = [],
    blocks = [],
    sections = [],
    windows = [];
  for (const j of [0, 1]) {
    const id = String(j).padStart(3, "0");
    const capture_indices = Array.from({ length: 16 }, (_, i) => i + 1 + 4 * j);
    const core_indices = Array.from({ length: 10 }, (_, i) => i + 1 + 10 * j);
    const poses = {},
      source_frames = {},
      timestamps = {};
    for (const n of capture_indices) {
      timestamps[n] = n - 0.5;
      source_frames[n] = n * 30;
      poses[n] = j
        ? [
            [0, 1, 0, 0],
            [-1, 0, 0, (4 - n) / 2],
            [0, 0, 1, 0],
          ]
        : [
            [1, 0, 0, n],
            [0, 1, 0, 0],
            [0, 0, 1, 0],
          ];
    }
    blocks.push({
      id,
      window_index: j,
      capture_indices,
      core_indices,
      poses,
      source_frames,
      timestamps,
    });
    const shots = [core_indices[0], core_indices.at(-1)].map((n) => ({
      name: "a_mid/frame_" + n + ".jpg",
      time: timestamps[n],
      position: poses[n].map((r) => r[3]),
    }));
    scenes.push({
      video: { name: "x.insv" },
      up: [0, 0, 1],
      shots,
      models: [{ model: "scene.spz", splats: 11, rotation: [1, 0, 0, 0], spzWorldScale: 2 }],
    });
    sections.push({
      id,
      source_sha256: "abc",
      gaussians: 11,
      core_indices,
      preview_range: [10 * j, 10 * (j + 1)],
      files: { "scene.spz": { size: 120, sha256: "f".repeat(64) } },
    });
    windows.push([j, core_indices[0], core_indices.at(-1)]);
  }
  return {
    scenes,
    blocks,
    report: { source: { source: "x.insv", source_sha256: "abc", windows }, sections },
  };
}

test("recovers rotation, scale and translation without applying SPZ scaling to cameras", () => {
  const meta = mergeRoute(fixture());
  assert.equal(meta.track.length, 20);
  assert.equal(meta.parts[1].units, 2);
  assert.equal(meta.parts[1].transform.scale, 2);
  assert.equal(meta.seams[0].checked, 3);
  for (const [i, [t, x, y, z]] of meta.track.entries()) {
    assert.equal(t, i + 0.5);
    assert.equal(x, i + 1);
    assert.equal(y, 0);
    assert.equal(z, 0);
  }
});

test("rejects incorrect exposure identities, disconnected tracks and missing sections", () => {
  for (const mutate of [
    (d) => {
      d.blocks[1].source_frames = {};
    },
    (d) => {
      d.blocks[1].poses[11][1][3] += 12;
    },
    (d) => {
      d.report.sections[0].source_sha256 = "other";
    },
    (d) => {
      d.blocks.pop();
    },
    (d) => {
      d.report.sections[1].preview_range[0] += 1;
    },
  ]) {
    const data = fixture();
    mutate(data);
    assert.throws(() => mergeRoute(data));
  }
});

test("continuous weights and camera coordinates in forward and reverse", () => {
  const { parts, track } = mergeRoute(fixture());
  for (const t of [0, 8, 9, 9.999, 10, 10.001, 11, 12, 20, 12, 11, 10, 9, 8, 0]) {
    const { active, wanted } = plan(parts, t);
    assert.equal(
      active.reduce((n, [, w]) => n + w, 0),
      1,
    );
    assert.ok(active.every(([i]) => wanted.includes(i)));
    assert.equal(locationAt(track, t)[0], Math.min(20, Math.max(1, t + 0.5)));
    if (t === 10) assert.ok(active.length === 2 && active.every(([, w]) => w === 0.5));
  }
});

test("local segments recover clock offsets and reject a repeated full clip", () => {
  const data = fixture();
  const jobs = data.blocks.map((b, i) => ({
    id: b.id,
    offset: 4 * i * 30,
    direction: "main",
    model: { model: "model.spz" },
    up: [0, 0, 1],
    proof: {},
    steps: b.capture_indices.map((n) => ({
      frame: (n - 4 * i) * 30,
      time: n - 4 * i - 0.5,
      views: new Map([
        [
          "main",
          {
            position: b.poses[n].map((r) => r[3]),
            up: b.poses[n].map((r) => -r[1]),
            forward: b.poses[n].map((r) => r[2]),
          },
        ],
      ]),
    })),
  }));
  const route = mergeLocal("example", jobs);
  assert.equal(route.track.length, 20);
  assert.equal(route.track.at(-1)[1], 20);
  assert.throws(() => mergeLocal("bad", [jobs[0], jobs[0]]));
});

test("turns stay bounded when the path stops and reverses", () => {
  const look = headings(
    [
      [0, 0, 0, 0],
      [2, 2, 0, 0],
      [4, 2, 0, 0],
      [6, 0, 0, 0],
    ],
    [0, 1, 0],
    1,
  );
  let prior = look(0);
  for (let i = 1; i <= 180; i++) {
    const h = look(i / 30);
    assert.ok(Math.abs(Math.hypot(...h) - 1) < 1e-6);
    assert.ok(prior.reduce((d, v, k) => d + v * h[k], 0) > 0.998);
    prior = h;
  }
});
