import { Box3, Vector3 } from "three";
import { SplatMesh } from "@sparkjsdev/spark";

export async function importModel() {
  const file = window.parent.getStudioModel?.();
  if (!file) throw Error("Select a model in Studio");
  const mesh = new SplatMesh({
    fileBytes: new Uint8Array(await file.arrayBuffer()),
    fileName: file.name,
    extSplats: true,
    raycastable: false,
  });
  try {
    await mesh.initialized;
    mesh.rotation.x = new URLSearchParams(location.search).get("flip") === "1" ? 0 : Math.PI;
    const axes = [[], [], []],
      stride = Math.max(1, Math.floor(mesh.numSplats / 20000));
    for (let i = 0; i < mesh.numSplats; i += stride) {
      const point = mesh.splats.getSplat(i).center.clone().applyQuaternion(mesh.quaternion);
      if (!Number.isFinite(point.lengthSq())) continue;
      point.toArray().forEach((v, k) => axes[k].push(v));
    }
    if (!axes[0].length) throw Error("Empty model");
    for (const axis of axes) axis.sort((a, b) => a - b);
    const point = (q) => new Vector3(...axes.map((a) => a[Math.floor(q * (a.length - 1))]));
    const box = new Box3(point(0.03), point(0.97));
    const focus = box.getCenter(new Vector3()),
      size = box.getSize(new Vector3());
    const radius =
      Math.max(size.x / Math.max(innerWidth / Math.max(innerHeight - 200, 1), 0.25), size.y, 0.01) +
      size.z / 2;
    const view = { fov: 60, imageAspect: 1, time: 0 };
    return {
      title: file.name,
      video: { name: file.name },
      stats: {},
      radius,
      up: [0, 1, 0],
      focus: focus.toArray(),
      models: [{ id: "file", model: file.name, splats: mesh.numSplats }],
      imported: mesh,
      shots: [
        {
          ...view,
          name: "ภาพรวม",
          position: focus
            .clone()
            .add(new Vector3(0, radius * 0.15, radius))
            .toArray(),
          target: focus.toArray(),
        },
        {
          ...view,
          name: "ดูจากด้านใน",
          position: focus.toArray(),
          target: focus
            .clone()
            .add(new Vector3(0, 0, -radius * 0.5))
            .toArray(),
        },
      ],
    };
  } catch (error) {
    mesh.dispose();
    throw error;
  }
}
