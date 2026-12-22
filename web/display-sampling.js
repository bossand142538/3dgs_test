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

// Use the same intrinsics and footprint for every recorded view, including
// the camera inspector and the standalone gallery viewer.
export function fitProjection(camera, renderer, spark, shot, automatic, w, h) {
  camera.aspect = w / h;
  // Preserve the vertical capture angle, widening it slightly on narrow screens.
  const framing = Math.max(1, Math.sqrt(shot.imageAspect / camera.aspect));
  camera.fov = Math.min(75, shot.fov * framing);
  if (automatic) {
    // Match the calibrated image on a wider canvas. For panoramic walk
    // mode limit horizontal stretching near the edges of the viewport.
    const horizontal = automatic.camera === "x4" ? 102 :
      360 / Math.PI * Math.atan(Math.tan(shot.fov * Math.PI / 360) * shot.imageAspect);
    const vertical = 360 / Math.PI * Math.atan(Math.tan(horizontal * Math.PI / 360) / camera.aspect);
    camera.fov = Math.min(camera.fov, vertical);
    const density = Math.min(window.devicePixelRatio, 2, Math.sqrt(4_000_000 / (w * h)));
    if (renderer.getPixelRatio() !== density) renderer.setPixelRatio(density);
  }
  camera.updateProjectionMatrix();
  if (shot.principalPoint) {
    const [cx, cy] = shot.principalPoint;
    const scale = Math.tan(shot.fov * Math.PI / 360) / Math.tan(camera.fov * Math.PI / 360);
    const proj = camera.projectionMatrix.elements;
    proj[0] *= shot.focalRatio || 1;
    proj[8] = (1 - 2 * cx) * scale * shot.imageAspect / camera.aspect;
    proj[9] = (2 * cy - 1) * scale;
    camera.projectionMatrixInverse.copy(camera.projectionMatrix).invert();
  }
  renderer.setSize(w, h, false);
  if (automatic?.display) {
    const {width, height} = renderer.domElement;
    Object.assign(spark, displayKernel(automatic.display, camera.projectionMatrix.elements, width, height));
  }
}
