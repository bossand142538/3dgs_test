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
  const [loop, support, lens, sample, masks] = await Promise.all([
    recorded(root, evidence, "loop-closure.json"), recorded(root, evidence, "sfm/pose-support.json"), recorded(root, evidence, "sfm/lens-review.json"),
    recorded(root, evidence, "sampling.json"), recorded(root, evidence, "silhouette-review.json"),
  ]);
  const result = {};
  const edge = masks?.edgeReview;
  if (positive(edge?.checked) && positive(sample?.selected) && edge.checked <= sample.selected &&
      Number.isSafeInteger(edge.extended) && edge.extended >= 0 && edge.extended <= edge.checked &&
      edge.newPixels && !Array.isArray(edge.newPixels) && typeof edge.newPixels === "object" &&
      Object.keys(edge.newPixels).length === edge.extended && Object.values(edge.newPixels).every(positive)) {
    result.edgeMasks = { checked: edge.checked, extended: edge.extended };
  }
  const motion = sample?.motionSampling;
  if (sample?.clock === "decoded" && positive(motion?.initialSelected) &&
      positive(sample.selected) && sample.selected > motion.initialSelected &&
      Number.isFinite(motion.rate) && motion.rate > 0 && motion.rate <= 8 &&
      fraction(motion.spacing) && motion.spacing < motion.initialSpacing) {
    result.motionSampling = { initial: motion.initialSelected, selected: sample.selected, rate: motion.rate };
  }
  const from = loop?.original?.validation?.revisits;
  const to = loop?.candidate?.validation?.revisits;
  if (loop?.accepted === true && positive(from?.pairs) && from.pairs === to?.pairs &&
      fraction(from.agreement) && fraction(to.agreement)) {
    result.revisits = { pairs: from.pairs, before: from.agreement, after: to.agreement };
    const early = loop.original.validation.local;
    const late = loop.candidate.validation.local;
    if (positive(early?.pairs) && early.pairs === late?.pairs &&
        fraction(early.agreement) && fraction(late.agreement)) {
      result.local = { pairs: early.pairs, before: early.agreement, after: late.agreement };
    }
    if (loop.selected === "resection" && positive(loop.resection?.anchors) &&
        positive(loop.resection.recheckedPairs)) {
      result.resection = { anchors: loop.resection.anchors, pairs: loop.resection.recheckedPairs };
    }
  } else if (loop?.accepted === false && loop.selected && !loop.candidate &&
             positive(from?.pairs) && from.pairs >= 6 && fraction(from.agreement)) {
    // Expose weak returns as measured. A rejected alternative isn't a result.
    result.unchanged = { pairs: from.pairs, agreement: from.agreement };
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
