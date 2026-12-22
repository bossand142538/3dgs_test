import { createHash } from "node:crypto";
import { readFile } from "node:fs/promises";
import path from "node:path";

const positive = n => Number.isSafeInteger(n) && n > 0;
const fraction = n => Number.isFinite(n) && n >= 0 && n <= 1;

// Only display measurements recorded when the automatic scene was published.
// An old job with no pose test is still viewable with its original details.
export async function cameraReview(root, evidence) {
  async function recorded(file) {
    const expected = evidence?.[file];
    if (!positive(expected?.bytes) || expected.bytes > 4 * 1024 ** 2) return;
    try {
      const data = await readFile(path.join(root, file));
      if (data.length !== expected.bytes || createHash("sha256").update(data).digest("hex") !== expected.sha256) return;
      return JSON.parse(data);
    } catch {
      return undefined;
    }
  }

  const [loop, support, lens] = await Promise.all([
    recorded("loop-closure.json"), recorded("sfm/pose-support.json"), recorded("sfm/lens-review.json"),
  ]);
  const result = {};
  const from = loop?.original?.validation?.revisits;
  const to = loop?.candidate?.validation?.revisits;
  if (loop?.accepted && positive(from?.pairs) && from.pairs === to?.pairs &&
      fraction(from.agreement) && fraction(to.agreement)) {
    result.revisits = { pairs: from.pairs, before: from.agreement, after: to.agreement };
  }
  const initial = support?.before?.captures;
  const final = support?.after?.captures;
  if (support?.applied && positive(initial) && positive(final) && final > initial &&
      positive(support?.extra?.selected)) {
    result.recovered = { added: final - initial, support: support.extra.selected };
  }
  if (lens?.applied && positive(lens?.reservedTracks)) {
    result.lensTracks = lens.reservedTracks;
  }
  return Object.keys(result).length ? result : undefined;
}
