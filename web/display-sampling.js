// Match the z-depth sort and footprint cutoffs in the MLX projection/rasterizer.
export const trainedProjection = Object.freeze({
  sortRadial: false,
  maxStdDev: 3.33,
  minAlpha: 1 / 255,
});

// Match x4.active_region.display_variance using actual drawing-buffer pixels.
export function displayKernel(settings, projection, width, height) {
  const area = projection[0] * projection[5] * width * height / 4;
  const ratio = area / settings.focalArea;
  const strength = settings.strength;
  if (!(ratio > 0 && Number.isFinite(ratio) && strength >= 0 && strength <= 1)) {
    throw new Error("ข้อมูลการฉายภาพไม่ถูกต้อง");
  }
  const preBlurAmount = 0.3 * Math.min(1, ratio) * strength;
  return {preBlurAmount, blurAmount: 0.3 - preBlurAmount};
}
