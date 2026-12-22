// Group projected X4 directions at their physical exposure. Missing solved
// captures stay missing so the UI never draws a recovered pose across a gap.
export function cameraTrack(cameras, sample) {
  if (!Array.isArray(cameras) || !sample) return null;
  const { indices, times, sourceFrames, paired, selected } = sample;
  if (sample.clock !== "decoded" || !Number.isSafeInteger(selected) || selected < 2 ||
      ![indices, times, sourceFrames].every(a => Array.isArray(a) && a.length === selected)) return null;
  const increasing = (a, integer) => a.every((v, i) =>
    (integer ? Number.isSafeInteger(v) && v > 0 : Number.isFinite(v) && v >= 0) &&
    (!i || v > a[i - 1]));
  if (!increasing(indices, true) || !increasing(sourceFrames, true) || !increasing(times, false)) return null;
  const order = new Map(indices.map((id, i) => [paired ? i + 1 : id, i]));
  const captures = new Map();
  for (const camera of cameras) {
    if (!Number.isFinite(camera?.aspect) || camera.aspect <= 0 ||
        !Number.isFinite(camera.fov) || camera.fov <= 0 || camera.fov >= 180) return null;
    const match = /^(?:([ab]_(?:mid|left|right|up|down))\/)?frame_(\d+)\.jpg$/.exec(camera.name);
    if (!match || Boolean(match[1]) !== Boolean(paired)) return null;
    const i = order.get(Number(match[2]));
    if (i === undefined) return null;
    const views = captures.get(i) || new Map();
    const direction = match[1] || "main";
    if (views.has(direction)) return null;
    if (![camera.position, camera.forward, camera.up].every(v =>
        Array.isArray(v) && v.length === 3 && v.every(Number.isFinite))) return null;
    if ([camera.up, camera.forward].some(v => Math.abs(Math.hypot(...v) - 1) > 1e-4) ||
        Math.abs(camera.up.reduce((s, x, i) => s + x * camera.forward[i], 0)) > 1e-4) return null;
    views.set(direction, camera);
    captures.set(i, views);
  }
  const directions = paired ? ["a", "b"].flatMap(lens =>
    ["mid", "left", "right", "up", "down"].map(view => lens + "_" + view)) : ["main"];
  const steps = [...captures.keys()].sort((a, b) => a - b).map(i => ({
    index: i, time: times[i], frame: sourceFrames[i], views: captures.get(i),
  }));
  if (steps.length < 2 || steps.some(s => directions.some(k => !s.views.has(k)))) return null;
  return { steps, directions, selected };
}

export function trackSegments(steps, direction) {
  const points = [];
  for (let i = 1; i < steps.length; i++) {
    if (steps[i].index !== steps[i - 1].index + 1) continue;
    points.push(...steps[i - 1].views.get(direction).position, ...steps[i].views.get(direction).position);
  }
  return points;
}

export function exposureTime(seconds) {
  const cs = Math.round(seconds * 100);
  return [Math.floor(cs / 6000), Math.floor(cs / 100) % 60].map(x =>
    String(x).padStart(2, "0")).join(":") + "." + String(cs % 100).padStart(2, "0");
}
