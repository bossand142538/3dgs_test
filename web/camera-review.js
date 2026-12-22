import { recorded } from "./recorded-report.js";

const positive = n => Number.isSafeInteger(n) && n > 0;
const fraction = n => Number.isFinite(n) && n >= 0 && n <= 1;

export async function hasCaptureClock(root, evidence) {
  if (!evidence?.["sampling.json"]) return false;
  // New jobs record this file only for decoded PTS. Older jobs have a
  // separate live camera list; check their original clock before linking it.
  if (evidence["camera-track.json"]) return true;
  return (await recorded(root, evidence, "sampling.json"))?.clock === "decoded";
}

// Only display measurements recorded when the automatic scene was published.
// An old job with no pose test is still viewable with its original details.
export async function cameraReview(root, evidence) {
  const [loop, support, lens] = await Promise.all([
    recorded(root, evidence, "loop-closure.json"), recorded(root, evidence, "sfm/pose-support.json"), recorded(root, evidence, "sfm/lens-review.json"),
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
