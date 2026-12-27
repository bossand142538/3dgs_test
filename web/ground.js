// Quantized columns of opaque Gaussian centers. Coordinates in this module are
// in grid cells. A single isolated splat is not a floor or a wall.
export class SurfaceGrid {
  columns = new Map();
  add(x, y, h) {
    const key = Math.round(x) + Math.round(y) * 1048576;
    if (Math.abs(x) > 500000 || Math.abs(y) > 500000 || !Number.isFinite(h)) return;
    let column = this.columns.get(key);
    if (!column) this.columns.set(key, (column = []));
    column.push(Math.round(h));
  }
  visit(x, y, radius, fn) {
    for (let i = Math.ceil(x - radius); i <= x + radius; i++) {
      for (let j = Math.ceil(y - radius); j <= y + radius; j++) {
        if ((i - x) ** 2 + (j - y) ** 2 > radius ** 2) continue;
        const column = this.columns.get(i + j * 1048576);
        if (column) fn(column);
      }
    }
  }
  floor(x, y, expected, range, search = 2.2) {
    const votes = new Map();
    this.visit(x, y, search, (column) => {
      const unique = new Set();
      for (const h of column) if (Math.abs(h - expected) <= range) unique.add(h);
      for (const h of unique) votes.set(h, (votes.get(h) || 0) + 1);
    });
    let best = null,
      score = 0;
    for (const [h, n] of votes) {
      const support = n + 0.45 * ((votes.get(h - 1) || 0) + (votes.get(h + 1) || 0));
      const value = support / (1 + 0.25 * Math.abs(h - expected));
      if (support >= 3 && value > score) {
        best = h;
        score = value;
      }
    }
    return best;
  }
  blocked(x, y, floor, eye) {
    let count = 0,
      low = Infinity,
      high = -Infinity;
    this.visit(x, y, Math.max(1.15, 0.15 * eye), (column) => {
      for (const h of column) {
        if (h <= floor + Math.max(1.5, eye * 0.14) || h > floor + eye * 1.1) continue;
        count++;
        low = Math.min(low, h);
        high = Math.max(high, h);
      }
    });
    return count >= 5 && (high - low >= 2 || count >= 12);
  }
}

// Sweep in sub-cell steps, including for large wheel events. Reject unsupported
// drops and tall steps. Keep the same eye height when changing sections.
export function sweep(grids, from, dx, dy, eye) {
  const steps = Math.max(1, Math.ceil(Math.hypot(dx, dy) * 2));
  let { x, y, h } = from;
  for (let i = 0; i < steps; i++) {
    const nx = x + dx / steps,
      ny = y + dy / steps;
    const levels = grids
      .map((g) => g.floor(nx, ny, h, Math.max(1, eye * 0.16)))
      .filter((v) => v != null);
    if (!levels.length) return { x, y, h, reason: "ไม่พบพื้นข้างหน้า" };
    const level = levels.sort((a, b) => Math.abs(a - h) - Math.abs(b - h))[0];
    if (grids.some((g) => g.blocked(nx, ny, level, eye))) return { x, y, h, reason: "พบสิ่งกีดขวาง" };
    x = nx;
    y = ny;
    h = level;
  }
  return { x, y, h, reason: "" };
}
