// Shared by the CLI, Colab and the browser. Coordinates are in COLMAP's
// reconstruction frame. SPZ axis conversion is applied only at display time.
const add = (a, b) => a.map((x, i) => x + b[i]);
const sub = (a, b) => a.map((x, i) => x - b[i]);
const mul = (a, s) => a.map((x) => x * s);
const dot = (a, b) => a.reduce((s, x, i) => s + x * b[i], 0);
const length = (v) => Math.hypot(...v);
const unit = (v) => mul(v, 1 / length(v));
const cross = ([x, y, z], [a, b, c]) => [y * c - z * b, z * a - x * c, x * b - y * a];
const mean = (rows) => mul(rows.reduce(add), 1 / rows.length);
const percentile = (values, p = 0.5) =>
  [...values].sort((a, b) => a - b)[Math.floor((values.length - 1) * p)];
const columns = (rows) => rows[0].map((_, i) => rows.map((row) => row[i]));
const mv = (r, v) => r.map((row) => dot(row, v));
const mm = (r, q) => r.map((row) => mv(columns(q), row));
const pos = (m) => m.map((row) => row[3]);
const rot = (m) => m.map((row) => row.slice(0, 3));
const I = [
  [1, 0, 0],
  [0, 1, 0],
  [0, 0, 1],
];
const apply = (s, v) => add(mul(mv(s.rotation, v), s.scale), s.translation);
function compose(a, b) {
  return {
    scale: a.scale * b.scale,
    rotation: mm(a.rotation, b.rotation),
    translation: apply(a, b.translation),
  };
}

function check(ok, reason) {
  if (!ok) throw Error(reason);
}
function proper(r) {
  return (
    r.length === 3 &&
    r.every((row) => row.length === 3 && row.every(Number.isFinite)) &&
    mm(r, columns(r)).every((row, i) => length(sub(row, I[i])) < 1e-5) &&
    dot(cross(r[0], r[1]), r[2]) > 0
  );
}

// Average camera orientations, then project the two best-constrained axes
// back to a right-handed orthonormal frame. Centers alone can be collinear.
function orientation(pairs) {
  const [x, y] = columns(pairs.map((p) => p.r)).map(mean);
  const z = unit(cross(x, y));
  return [unit(x), unit(cross(z, x)), z];
}
function fit(pairs) {
  const r = orientation(pairs);
  const x = pairs.map((p) => mv(r, p.x)),
    y = pairs.map((p) => p.y);
  const mx = mean(x),
    my = mean(y);
  const dx = x.map((p) => sub(p, mx)),
    dy = y.map((p) => sub(p, my));
  const scale = dot(dx.flat(), dy.flat()) / dot(dx.flat(), dx.flat());
  return { scale, rotation: r, translation: sub(my, mul(mx, scale)) };
}

function seam(left, right, prior) {
  const label = left.id + " → " + right.id;
  const ids = right.capture_indices.filter(
    (i) =>
      left.timestamps[i] != null &&
      Number.isInteger(left.source_frames[i]) &&
      left.source_frames[i] === right.source_frames[i] &&
      Math.abs(left.timestamps[i] - right.timestamps[i]) < 0.001,
  );
  check(ids.length >= 8, "Too few common exposures: " + label);
  if (!left.poses || !right.poses) {
    check(prior, "No shared camera poses: " + label);
    return { shared: ids.length, method: "saved" };
  }
  const pairs = ids.map((i) => {
    const a = left.poses[i],
      b = right.poses[i];
    return { x: pos(b), y: pos(a), r: mm(rot(a), columns(rot(b))) };
  });
  const train = pairs.filter((_, i) => i % 4 !== 1);
  const test = pairs.filter((_, i) => i % 4 === 1);
  const r = orientation(train);
  const angles = (p) => length(sub(p.r.flat(), r.flat()));
  const good = train.filter((p) => angles(p) < 0.13);
  check(good.length >= 6, "Inconsistent rotations: " + label);
  const scales = [],
    spans = [];
  for (const [i, p] of good.entries())
    for (const q of good.slice(i + 1)) {
      const dy = length(sub(p.y, q.y)),
        dx = length(sub(p.x, q.x));
      if (dx > 1e-8 && dy > 1e-8) {
        scales.push(dy / dx);
        spans.push(dy);
      }
    }
  const baseline = percentile(spans, 0.85);
  check(baseline > 1e-6, "No measurable motion: " + label);
  const scale = percentile(scales);
  const offsets = good.map((p) => sub(p.y, mul(mv(r, p.x), scale)));
  const offset = columns(offsets).map((a) => percentile(a));
  const active = good.filter((p, i) => length(sub(offsets[i], offset)) < 0.09 * baseline);
  check(active.length >= Math.max(6, train.length * 0.7), "Unreliable camera fit: " + label);
  let relative = fit(active);
  if (prior) {
    const a = left.world_from_block,
      b = right.world_from_block;
    const inv = columns(a.rotation);
    relative = {
      rotation: mm(inv, b.rotation),
      scale: b.scale / a.scale,
      translation: mul(mv(inv, sub(b.translation, a.translation)), 1 / a.scale),
    };
  }
  const err = (p) => length(sub(apply(relative, p.x), p.y)) / baseline;
  const median = percentile(test.map(err)),
    worst = Math.max(...test.map(err));
  const near = pairs.filter(
    (p, i) => Math.abs(left.timestamps[ids[i]] - right.timestamps[right.core_indices[0]]) <= 2,
  );
  const transitionError = Math.max(...near.map(err));
  check(near.length >= 3 && transitionError < 0.03, "Disagreement at crossing: " + label);
  check(
    median < 0.06 && worst < 0.18 && proper(relative.rotation) && relative.scale > 0,
    "Unreliable seam " + label + " " + median + " " + worst,
  );
  return {
    relative,
    shared: pairs.length,
    method: prior ? "saved+checked" : "fit",
    inliers: active.length,
    checked: test.length,
    median,
    worst,
    transitionError,
  };
}

export function mergeRoute({ report, blocks, scenes }) {
  const { source, sections } = report;
  check(
    blocks.length > 1 &&
      blocks.length === sections.length &&
      blocks.length === source.windows.length &&
      scenes.length === blocks.length,
    "Incomplete route",
  );
  const saved = blocks.every((b) => b.world_from_block && b.component === blocks[0].component);
  const seams = [],
    parts = [],
    track = [];
  let transform = { rotation: I, scale: 1, translation: [0, 0, 0] };
  let next = 1;
  for (const [j, b] of blocks.entries()) {
    const row = sections[j],
      scene = scenes[j],
      model = scene.models[0],
      core = b.core_indices;
    const window = source.windows[j];
    check(
      /^\d{3,6}$/.test(b.id) &&
        row.id === b.id &&
        Number(b.id) === j &&
        b.window_index === j &&
        row.source_sha256 === source.source_sha256 &&
        source.source === scene.video.name &&
        model.splats === row.gaussians &&
        core.length > 0 &&
        core.length === row.core_indices.length &&
        core[0] === window[1] &&
        core.at(-1) === window[2] &&
        core.every((n, k) => n === next + k && n === row.core_indices[k]),
      "Mismatched cameras or source: " + b.id,
    );
    next += core.length;
    if (j) {
      const { relative, ...stats } = seam(blocks[j - 1], b, saved);
      if (!saved) transform = compose(transform, relative);
      seams.push({ at: row.preview_range[0], ...stats });
    }
    if (saved) transform = b.world_from_block;
    check(
      proper(transform.rotation) &&
        transform.scale > 0 &&
        Number.isFinite(transform.scale) &&
        transform.translation.length === 3 &&
        transform.translation.every(Number.isFinite),
      "Invalid transform",
    );
    const file = row.files[model.model];
    check(
      ["scene.spz", "scene.ply"].includes(model.model) &&
        file.size > 0 &&
        /^[0-9a-f]{64}$/.test(file.sha256),
      "Missing model: " + b.id,
    );
    const shots = scene.shots;
    check(
      shots.length >= 2 &&
        shots[0].time >= row.preview_range[0] - 0.5 &&
        shots.at(-1).time <= row.preview_range[1] + 0.5,
      "Invalid gallery",
    );
    for (const shot of shots) {
      const index = Number(shot.name.match(/_(\d+)\./)[1]);
      check(
        Math.abs(b.timestamps[index] - shot.time) < 0.001 &&
          (!b.poses || length(sub(pos(b.poses[index]), shot.position)) < 0.001),
        "Camera mismatch: " + b.id,
      );
    }
    check(
      row.preview_range.every(Number.isFinite) &&
        row.preview_range[1] > row.preview_range[0] &&
        (!j || Math.abs(parts[j - 1].to - row.preview_range[0]) < 0.001),
      "Time gap: " + b.id,
    );
    const up = unit(mv(transform.rotation, scene.up));
    const part = {
      id: b.id,
      transform,
      from: row.preview_range[0],
      to: row.preview_range[1],
      model: model.model,
      axis: model.rotation || [0, 0, 0, 1],
      units: model.spzWorldScale || 1,
      splats: model.splats,
      bytes: file.size,
      sha256: file.sha256,
      up,
      ply: row.files["scene.ply"],
    };
    parts.push(part);
    const samples = b.poses
      ? core.map((n) => [b.timestamps[n], pos(b.poses[n])])
      : shots.map((s) => [s.time, s.position]);
    for (const [t, p] of samples) {
      check(Number.isFinite(t) && t > (track.at(-1)?.[0] ?? -1), "Unordered samples: " + b.id);
      track.push([t, ...apply(transform, p)]);
    }
  }
  check(
    track.flat().every(Number.isFinite) && parts.every((b) => b.up.every(Number.isFinite)),
    "Nonfinite scene",
  );
  return { version: 1, source: source.source, sourceHash: source.source_sha256, parts, seams, track };
}

// Frame offsets are counts of original exposures removed from the start of
// each clip (zero for the first). Estimate the clock offset from shared frames.
export function mergeLocal(title, jobs) {
  check(
    jobs.length >= 2 && new Set(jobs.map((j) => j.id)).size === jobs.length,
    "Select distinct jobs",
  );
  const parts = [],
    track = [],
    seams = [],
    blocks = [];
  let transform = { rotation: I, scale: 1, translation: [0, 0, 0] };
  let from = 0;
  for (const [j, job] of jobs.entries()) {
    const { id, steps, offset, model, proof, up } = job;
    check(
      Number.isSafeInteger(offset) && (j ? offset > jobs[j - 1].offset : offset === 0),
      "Bad frame offset",
    );
    check(
      steps.length >= 8 && model.model === "model.spz" && job.direction === jobs[0].direction,
      "Expected compatible jobs with registered camera tracks",
    );
    const b = { id, poses: {}, source_frames: {}, timestamps: {}, capture_indices: [] };
    for (const s of steps) {
      const n = offset + s.frame;
      const camera = s.views.get(job.direction);
      const down = mul(camera.up, -1),
        front = camera.forward;
      const matrix = columns([cross(down, front), down, front, camera.position]);
      check(proper(rot(matrix)), "Invalid camera");
      b.capture_indices.push(n);
      b.poses[n] = matrix;
      b.timestamps[n] = s.time;
      b.source_frames[n] = n;
    }
    if (j) {
      const prev = blocks[j - 1];
      const common = b.capture_indices.filter((n) => prev.poses[n]);
      check(
        common.length >= 8 && b.capture_indices.at(-1) > prev.capture_indices.at(-1),
        "Need at least eight shared exposures followed by new footage",
      );
      const dt = percentile(common.map((n) => prev.timestamps[n] - b.timestamps[n]));
      for (const n of b.capture_indices) b.timestamps[n] += dt;
      const mid = common[Math.floor(common.length / 2)];
      from = b.timestamps[mid];
      check(
        from > parts[j - 1].from + 2 &&
          b.timestamps[common[0]] < from - 1.3 &&
          b.timestamps[common.at(-1)] > from + 1.3,
        "Insufficient time overlap",
      );
      b.core_indices = [mid];
      const { relative, ...stats } = seam(prev, b, false);
      transform = compose(transform, relative);
      parts[j - 1].to = from;
      seams.push({ at: from, ...stats });
      while (track.length && track.at(-1)[0] >= from - 0.001) track.pop();
    }
    for (const n of b.capture_indices) {
      const t = b.timestamps[n];
      if (t >= from) track.push([t, ...apply(transform, pos(b.poses[n]))]);
    }
    blocks.push(b);
    parts.push({
      id: String(j).padStart(3, "0"),
      job: id,
      transform,
      from,
      to: track.at(-1)[0],
      model: "scene.spz",
      axis: model.rotation || [0, 0, 0, 1],
      units: model.spzWorldScale || 1,
      splats: model.splats,
      bytes: proof.bytes,
      sha256: proof.sha256,
      up: unit(mv(transform.rotation, up)),
    });
  }
  check(
    track.flat().every(Number.isFinite) &&
      parts.every((b) => b.up.every(Number.isFinite)) &&
      track.every(([t], i) => !i || (t > track[i - 1][0] && t - track[i - 1][0] <= 2)),
    "Invalid camera track or missing footage",
  );
  return { version: 1, source: title, parts, seams, track };
}
