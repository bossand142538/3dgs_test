// Position along the measured track. Clamp beyond the first/last exposure.
export function locationAt(track, t) {
  let lo = 0,
    hi = track.length - 1;
  while (hi - lo > 1) {
    const mid = (hi + lo) >> 1;
    if (track[mid][0] < t) lo = mid;
    else hi = mid;
  }
  const a = track[lo],
    b = track[hi];
  const u = Math.max(0, Math.min(1, (t - a[0]) / (b[0] - a[0])));
  return [1, 2, 3].map((i) => a[i] + (b[i] - a[i]) * u);
}

// Keep a single global camera. Only the weights of its local radiance fields
// change during the transition. Pre-fetch in both directions, even when paused.
export function plan(parts, t) {
  const index = parts.findIndex((b, i) => t < b.to || i === parts.length - 1);
  const active = [],
    wanted = [index];
  let weight = 1;
  for (const i of [index - 1, index + 1]) {
    if (!parts[i]) continue;
    const delta = Math.abs(t - parts[Math.max(i, index)].from);
    if (delta < 16) wanted.push(i);
    const span = Math.min(1.25, ...[parts[index], parts[i]].map((p) => (p.to - p.from) / 3));
    if (delta < span) {
      const x = (1 - delta / span) * 0.5;
      const mix = x * x * (3 - 2 * x);
      active.push([i, mix]);
      weight -= mix;
    }
  }
  active.unshift([index, weight]);
  return { index, wanted, active };
}

// Unwrap the horizontal tangent in a fixed basis, then limit turn speed in
// source time. Heading at a given timestamp is independent of seek direction.
export function headings(track, up, pace) {
  const cross = ([x, y, z], [a, b, c]) => [y * c - z * b, z * a - x * c, x * b - y * a];
  const dot = (a, b) => a.reduce((s, x, i) => s + x * b[i], 0);
  const v = cross(up, Math.abs(up[0]) < 0.8 ? [1, 0, 0] : [0, 1, 0]);
  const x = v.map((a) => a / Math.hypot(...v)),
    y = cross(up, x);
  const samples = [];
  const fps = 10,
    turn = (Math.PI * 0.42) / fps;
  let yaw;
  for (let i = 0; i <= Math.ceil(track.at(-1)[0] * fps); i++) {
    const t = i / fps;
    const past = locationAt(track, t - 1.2);
    const delta = locationAt(track, t + 1.6).map((a, j) => a - past[j]);
    const dx = dot(delta, x),
      dy = dot(delta, y);
    if (Math.hypot(dx, dy) > 0.38 * pace) {
      const target = Math.atan2(dy, dx);
      if (yaw == null) yaw = target;
      const diff = target - yaw;
      yaw += Math.max(-turn, Math.min(turn, Math.atan2(Math.sin(diff), Math.cos(diff))));
    }
    samples.push(yaw);
  }
  const first = samples.find(Number.isFinite) ?? 0;
  const smooth = samples.map((_, i) => {
    let sum = 0;
    for (let j = -5; j <= 5; j++) sum += samples[Math.min(i + j, samples.length - 1)] ?? first;
    return sum / 11;
  });
  return (time) => {
    const t = Math.max(0, Math.min(time * fps, smooth.length - 1)),
      i = Math.floor(t);
    const a = smooth[i] + (t - i) * ((smooth[i + 1] ?? smooth[i]) - smooth[i]);
    return x.map((k, j) => k * Math.cos(a) + y[j] * Math.sin(a));
  };
}
