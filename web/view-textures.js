import {
  BufferGeometry,
  DoubleSide,
  Float32BufferAttribute,
  Mesh,
  MeshBasicMaterial,
  Scene,
  SRGBColorSpace,
  TextureLoader,
  Vector3,
} from "three";

function proxyGeometry(info, view, buffer) {
  const [w, h] = info.size;
  const [gw, gh] = info.grid;
  if (buffer.byteLength !== gw * gh * 3 || info.xs.length !== gw || info.ys.length !== gh) {
    throw new Error("Invalid depth grid");
  }
  const encoded = new Uint16Array(buffer, 0, gw * gh);
  const confidence = new Uint8Array(buffer, gw * gh * 2);
  const color = new Float32Array(encoded.length * 4).fill(1);
  const xyz = new Float32Array(encoded.length * 3);
  const uv = new Float32Array(encoded.length * 2);
  const K = view.K,
    R = view.rotation,
    c = view.center;
  const indices = [];
  function triangle(a, b, e) {
    const lo = Math.min(encoded[a], encoded[b], encoded[e]);
    if (lo && Math.max(encoded[a], encoded[b], encoded[e]) < lo * 1.1) indices.push(a, b, e);
  }
  for (let y = 0; y < gh; ++y) {
    for (let x = 0; x < gw; ++x) {
      const i = y * gw + x,
        z = encoded[i] * view.step;
      color[i * 4 + 3] = confidence[i] / 255;
      const u = info.xs[x],
        v = info.ys[y];
      const px = (z * (u - K[0][2])) / K[0][0],
        py = (z * (v - K[1][2])) / K[1][1];
      for (let j = 0; j < 3; ++j) xyz[i * 3 + j] = R[0][j] * px + R[1][j] * py + R[2][j] * z + c[j];
      uv[i * 2] = (u + 0.5) / w;
      uv[i * 2 + 1] = 1 - (v + 0.5) / h;
      if (x && y) {
        triangle(i - gw - 1, i - gw, i);
        triangle(i - gw - 1, i, i - 1);
      }
    }
  }
  const geometry = new BufferGeometry();
  geometry.setAttribute("position", new Float32BufferAttribute(xyz, 3));
  geometry.setAttribute("uv", new Float32BufferAttribute(uv, 2));
  geometry.setAttribute("color", new Float32BufferAttribute(color, 4));
  geometry.setIndex(indices);
  return geometry;
}

// Only the nearest two calibrated photos contribute color. Their depth proxies
// first occlude one another, so the farther layer cannot paint through a nearer one.
export function createViewTextures(indexUrl, requestRender, onError = console.error) {
  let enabled = false,
    manifest,
    started = false,
    sequence = 0;
  const scene = new Scene(),
    cache = new Map(),
    failed = new Set();
  const direction = new Vector3(),
    loader = new TextureLoader();
  const depthMaterial = new MeshBasicMaterial({ side: DoubleSide, colorWrite: false });
  // Allow estimates of the same surface to differ by a few percent while
  // still occluding geometry on the other side of a real depth discontinuity.
  depthMaterial.onBeforeCompile = (shader) => {
    shader.vertexShader = shader.vertexShader.replace(
      "#include <project_vertex>",
      "#include <project_vertex>\n  mvPosition.xyz *= 1.04; gl_Position = projectionMatrix * mvPosition;",
    );
  };
  const base = new URL(indexUrl, window.location.href);
  function loadIndex() {
    if (started) return;
    started = true;
    fetch(base)
      .then(async (response) => {
        if (!response.ok) throw new Error("Missing texture index");
        const data = await response.json();
        if (data.version !== 2 || !Array.isArray(data.views) || data.views.length > 24)
          throw new Error("Invalid texture index");
        manifest = data;
        for (const v of data.views) {
          if (!/^k\d\d$/.test(v.key)) throw new Error("Invalid texture filename");
          v.eye = new Vector3(...v.center);
          v.forward = new Vector3(...v.rotation[2]).normalize();
        }
        requestRender();
      })
      .catch((error) => {
        manifest = undefined;
        onError(error);
      });
  }
  function discard(entry) {
    scene.remove(entry.mesh, entry.occluder);
    entry.mesh.geometry.dispose();
    entry.mesh.material.map.dispose();
    entry.mesh.material.dispose();
  }
  function get(view) {
    let entry = cache.get(view.key);
    if (entry) {
      entry.used = sequence;
      return entry;
    }
    if (failed.has(view.key)) return null;
    entry = { used: sequence };
    cache.set(view.key, entry);
    const target = (suffix) => new URL(view.key + suffix, base).href;
    (async () => {
      const result = await fetch(target(".bin"));
      if (!result.ok) throw new Error("Missing texture depth");
      const g = proxyGeometry(manifest, view, await result.arrayBuffer());
      try {
        const tex = await loader.loadAsync(target(".webp"));
        tex.colorSpace = SRGBColorSpace;
        const mat = new MeshBasicMaterial({
          map: tex,
          vertexColors: true,
          transparent: true,
          depthWrite: false,
          side: DoubleSide,
          forceSinglePass: true,
          polygonOffset: true,
          polygonOffsetFactor: -1,
          polygonOffsetUnits: -1,
          toneMapped: false,
        });
        entry.mesh = new Mesh(g, mat);
        entry.occluder = new Mesh(g, depthMaterial);
        entry.mesh.visible = entry.occluder.visible = false;
        scene.add(entry.mesh, entry.occluder);
        requestRender();
      } catch (error) {
        g.dispose();
        throw error;
      }
    })().catch((error) => {
      cache.delete(view.key);
      failed.add(view.key);
      onError(error);
    });
    return entry;
  }
  return {
    setEnabled(value) {
      enabled = Boolean(value);
      if (enabled) loadIndex();
      requestRender();
    },
    render(renderer, camera) {
      if (!enabled || !manifest) return;
      ++sequence;
      camera.getWorldDirection(direction);
      const ranked = [];
      for (const view of manifest.views) {
        const angle = Math.acos(Math.min(1, Math.max(-1, direction.dot(view.forward))));
        const distance = camera.position.distanceTo(view.eye) / view.median;
        const score = Math.hypot(distance / 0.24, angle / 0.48);
        if (score < 1) ranked.push({ view, score });
      }
      ranked.sort((a, b) => a.score - b.score);
      const active = ranked.slice(0, 2);
      for (const e of cache.values()) if (e.mesh) e.mesh.visible = e.occluder.visible = false;
      const ready = active.map((row) => ({ ...row, entry: get(row.view) })).filter((row) => row.entry?.mesh);
      const stale = [...cache]
        .filter(([, e]) => e.mesh && e.used < sequence)
        .sort((a, b) => a[1].used - b[1].used);
      while (cache.size > 5 && stale.length) {
        const [key, entry] = stale.shift();
        discard(entry);
        cache.delete(key);
      }
      if (!ready.length) return;
      const weights = ready.map((row) => ((1 - row.score) / (0.12 + row.score)) ** 2);
      const sum = weights.reduce((a, b) => a + b, 0);
      const total = 0.82 * (1 - ready[0].score ** 2);
      for (let i = 0; i < ready.length; ++i) {
        const { entry } = ready[i];
        entry.mesh.visible = entry.occluder.visible = true;
        // Destination alpha compositing, with the nearest texture applied last.
        const weight = (total * weights[i]) / sum;
        entry.mesh.material.opacity = i ? weight / (1 - (total * weights[0]) / sum) : weight;
        entry.mesh.renderOrder = 2 - i;
      }
      const clear = renderer.autoClear;
      renderer.autoClear = false;
      try {
        renderer.clearDepth();
        renderer.render(scene, camera);
      } finally {
        renderer.autoClear = clear;
      }
    },
  };
}
