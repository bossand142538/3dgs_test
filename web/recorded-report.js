import { createHash } from "node:crypto";
import { readFile } from "node:fs/promises";
import path from "node:path";

export async function recorded(root, evidence, file, limit = 4 * 1024 ** 2) {
  const expected = evidence?.[file];
  if (!Number.isSafeInteger(expected?.bytes) || expected.bytes < 1 || expected.bytes > limit) return;
  try {
    const data = await readFile(path.join(root, file));
    if (data.length !== expected.bytes || createHash("sha256").update(data).digest("hex") !== expected.sha256) return;
    return JSON.parse(data);
  } catch {
    return undefined;
  }
}
