// Project onto the nearest measured segment. Prefer the current branch at
// crossings, so looking around or passing a hairpin doesn't teleport the clock.
export function nearestTime(track, position, time, pace) {
  let best = Infinity,
    chosen = time;
  const [x, y, z] = position;
  for (let i = 1; i < track.length; i++) {
    const a = track[i - 1],
      b = track[i];
    const dx = b[1] - a[1],
      dy = b[2] - a[2],
      dz = b[3] - a[3];
    const px = x - a[1],
      py = y - a[2],
      pz = z - a[3];
    const u = Math.max(
      0,
      Math.min(1, (dx * px + dy * py + dz * pz) / (dx * dx + dy * dy + dz * dz || 1)),
    );
    const t = a[0] + u * (b[0] - a[0]);
    const distance = (px - dx * u) ** 2 + (py - dy * u) ** 2 + (pz - dz * u) ** 2;
    const score = distance + (Math.min(2, Math.abs(t - time) * 0.08) * pace) ** 2;
    if (score < best) {
      best = score;
      chosen = t;
    }
  }
  return chosen;
}
