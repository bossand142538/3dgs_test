// The standalone viewer must also work from file:// with no server or CDN.
export function decodeScene(base64) {
  if (Uint8Array.fromBase64) return Uint8Array.fromBase64(base64);
  const size = base64.length / 4 * 3 - (base64.endsWith("==") ? 2 : base64.endsWith("=") ? 1 : 0);
  const bytes = new Uint8Array(size);
  // Avoid creating both a full binary string and an array of individual characters.
  const block = 4 * 1024 * 1024;
  for (let at = 0; at < base64.length; at += block) {
    const part = atob(base64.slice(at, at + block));
    for (let i = 0; i < part.length; i++) bytes[at / 4 * 3 + i] = part.charCodeAt(i);
  }
  return bytes;
}

export function decodeSceneChunks(chunks, size) {
  const bytes = new Uint8Array(size);
  let at = 0;
  for (const chunk of chunks) {
    const part = decodeScene(chunk.textContent);
    bytes.set(part, at);
    at += part.length;
    chunk.textContent = "";
    chunk.remove();
  }
  if (at !== size) throw Error("ข้อมูลโมเดลออฟไลน์ไม่ครบ");
  return bytes;
}

// Keep each Colab response small. Its proxy may strip Range, so send explicit
// offsets too and verify each part before handing the exact bytes to Spark.
export async function readScene(name, size, progress) {
  if (!["scene.ply", "scene.spz"].includes(name) || !Number.isSafeInteger(size) || size <= 0) {
    throw Error("ข้อมูลขนาดโมเดลไม่ถูกต้อง");
  }
  const bytes = new Uint8Array(size);
  const block = 4 * 1024 * 1024;
  for (let at = 0; at < size; at += block) {
    const n = Math.min(block, size - at);
    for (let attempt = 0; ; attempt++) {
      try {
        const response = await fetch(name + "?at=" + at + "&bytes=" + n, {
          headers: {Range: "bytes=" + at + "-" + (at + n - 1)},
          cache: "no-store",
        });
        const range = response.headers.get("Content-Range");
        if (!response.ok || (range && range !== "bytes " + at + "-" + (at + n - 1) + "/" + size)) {
          await response.body?.cancel();
          throw Error("เปิดข้อมูลโมเดลใน Colab ไม่ได้");
        }
        const chunk = new Uint8Array(await response.arrayBuffer());
        if (chunk.length !== n) throw Error("ข้อมูลโมเดลไม่ครบ");
        bytes.set(chunk, at);
        break;
      } catch (error) {
        if (attempt >= 2) throw error;
        await new Promise(resolve => setTimeout(resolve, 350 * (attempt + 1)));
      }
    }
    progress(at + n, size);
  }
  return bytes;
}
