import assert from "node:assert/strict";
import { test } from "node:test";
import { decodeScene, decodeSceneChunks, readScene } from "../web/scene-bytes.js";

test("large offline chunks are released after decoding and truncation is detected", () => {
  let removed = 0;
  const parts = ["AAEC", "AwQ="].map(textContent => ({textContent, remove() { removed++; }}));
  assert.deepEqual([...decodeSceneChunks(parts, 5)], [0, 1, 2, 3, 4]);
  assert.equal(removed, 2);
  assert.equal(parts[0].textContent, "");
  assert.throws(() => decodeSceneChunks([], 5));
});

test("offline decoder preserves binary data across chunks with either browser API", () => {
  const native = Uint8Array.fromBase64;
  try {
    for (const length of [1, 2, 3, 3 * 1024 * 1024 + 2]) {
      const bytes = Buffer.alloc(length, 243);
      const base64 = bytes.toString("base64");
      Uint8Array.fromBase64 = native;
      assert.deepEqual(Buffer.from(decodeScene(base64)), bytes);
      Uint8Array.fromBase64 = undefined;
      assert.deepEqual(Buffer.from(decodeScene(base64)), bytes);
    }
  } finally {
    Uint8Array.fromBase64 = native;
  }
});

test("Colab stream requests exact chunks and tolerates stripped Range headers", async t => {
  const n = 4 * 1024 * 1024;
  const size = n + 17;
  const progress = [];
  const fetch = t.mock.method(globalThis, "fetch", async (url, options) => {
    const query = new URL(url, "http://localhost/").searchParams;
    const at = Number(query.get("at"));
    const count = Number(query.get("bytes"));
    assert.equal(options.headers.Range, "bytes=" + at + "-" + (at + count - 1));
    if (at === 0) return new Response(new Uint8Array(n).fill(87), {status: 200});
    return new Response(new Uint8Array(17).fill(23), {
      status: 206, headers: {"Content-Range": "bytes " + n + "-" + (size - 1) + "/" + size},
    });
  });
  const bytes = await readScene("scene.spz", size, count => progress.push(count));
  assert.equal(fetch.mock.callCount(), 2);
  assert.deepEqual(progress, [n, size]);
  assert.equal(bytes.length, size);
  assert.equal(bytes[n - 1], 87);
  assert.equal(bytes[n], 23);
});

test("invalid model paths and invalid sizes cannot trigger a fetch", async t => {
  const fetch = t.mock.method(globalThis, "fetch", async () => {});
  await assert.rejects(readScene("../logs", 3, () => {}));
  await assert.rejects(readScene("scene.ply", -1, () => {}));
  await assert.rejects(readScene("scene.spz", 1.5, () => {}));
  assert.equal(fetch.mock.callCount(), 0);
});
