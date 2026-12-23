// Read at most 192 KiB, even for multi-gigabyte clips.
export async function videoSample(size, read) {
  const length = Math.min(65536, size);
  const last = size - length;
  const bytes = new Uint8Array(length * 3);
  for (const [i, offset] of [0, Math.floor(last / 2), last].entries()) {
    const chunk = await read(offset, length);
    if (chunk.byteLength !== length) throw new Error("อ่านวิดีโอไม่ครบ กรุณาลองอีกครั้ง");
    bytes.set(new Uint8Array(chunk), i * length);
  }
  const hash = await crypto.subtle.digest("SHA-256", bytes);
  return Array.from(new Uint8Array(hash), b => b.toString(16).padStart(2, "0")).join("");
}
