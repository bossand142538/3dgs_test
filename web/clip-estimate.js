// Read only box headers and the time scale. The two fisheye streams need
// not be playable in the browser. The actual worker still uses decoded PTS.
export async function movieDuration(file) {
  let remaining = 96;
  async function find(start, end, type) {
    let at = start;
    while (at + 8 <= end && remaining-- > 0) {
      const head = new DataView(await file.slice(at, Math.min(end, at + 16)).arrayBuffer());
      const code = head.getUint32(4);
      let size = head.getUint32(0);
      const header = size === 1 ? 16 : 8;
      if (size === 1) size = Number(head.getBigUint64(8));
      if (size === 0) size = end - at;
      if (size < header || !Number.isSafeInteger(at + size) || at + size > end) return;
      if (code === type) return [at + header, at + size];
      at += size;
    }
  }
  try {
    const movie = await find(0, file.size, 0x6d6f6f76); // moov
    if (!movie) return;
    const header = await find(...movie, 0x6d766864); // mvhd
    if (!header) return;
    const [at, end] = header;
    const h = new DataView(await file.slice(at, Math.min(end, at + 32)).arrayBuffer());
    const version = h.getUint8(0);
    if (version > 1) return;
    const scale = h.getUint32(version ? 20 : 12);
    const duration = version ? Number(h.getBigUint64(24)) : h.getUint32(16);
    if (scale > 0 && duration > 0 && Number.isSafeInteger(duration) &&
        (version || duration !== 0xffffffff)) return duration / scale;
  } catch {
    // A missing or unreadable header should not prevent importing a clip.
  }
}

// Approximate *input* storage only. Never reduce sampling or resolution
// in response to an estimate. JPEG sizes vary with the source.
export function estimateInputs(bytes, count, detailEdge, profiles) {
  if (!Number.isSafeInteger(count) || count <= 0) return;
  const samples = profiles.map(p => p.base + (detailEdge ? p.detail * detailEdge ** 2 : 0))
    .filter(x => Number.isFinite(x) && x > 0).sort((a, b) => a - b);
  if (!samples.length) return;
  const unit = (samples[(samples.length - 1) >> 1] + samples[samples.length >> 1]) / 2;
  return bytes + count * unit;
}
