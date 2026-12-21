import { Color, PerspectiveCamera, Scene, Vector3, WebGLRenderer } from "three";
import {
  PagedSplats,
  SparkRenderer,
  SplatFileType,
  SplatMesh,
} from "@sparkjsdev/spark";

const $ = (id) => document.getElementById(id);
const meta = JSON.parse($("meta").textContent);
const offline = location.protocol === "file:";
const state = (key, text) => {
  $("app").dataset.state = key;
  $("state").textContent = text;
};
let localFile,
  sourceReady = false,
  component,
  waypoint = 0,
  generation = 0,
  timer = 0;
let renderer,
  scene,
  spark,
  camera,
  pending = false;
const meshes = new Map(),
  keys = new Set(),
  up = new Vector3(0, 1, 0),
  forward = new Vector3(),
  right = new Vector3();
const timeLabel = (s) =>
  Math.floor(s / 60) + ":" + String(Math.floor(s % 60)).padStart(2, "0");
$("title").textContent = meta.title;
document.title = meta.title + " · Splat Studio";
$("download").hidden = offline;
for (const [i, c] of meta.components.entries())
  $("component").add(new Option("พื้นที่ " + (i + 1), i));
$("component").hidden = meta.components.length < 2;
function notice(text, canRetry = true) {
  state("error", text);
  $("message").hidden = false;
  $("notice").textContent = text;
  $("pickLabel").hidden = !offline;
  $("retry").hidden = !canRetry;
}
async function readAt(offset, length, signal) {
  if (
    !(
      Number.isSafeInteger(offset) &&
      Number.isSafeInteger(length) &&
      offset >= 0 &&
      length >= 0
    )
  )
    throw Error("ตำแหน่งข้อมูลผิดรูปแบบ");
  if (localFile) {
    if (signal?.aborted) throw new DOMException("aborted", "AbortError");
    const out = new Uint8Array(
      await localFile.slice(offset, offset + length).arrayBuffer(),
    );
    if (out.length !== length) throw Error("ไฟล์ ZIP ไม่สมบูรณ์");
    return out;
  }
  const result = new Uint8Array(length),
    chunkSize = 4 * 1024 * 1024;
  for (let p = 0; p < length; p += chunkSize) {
    const n = Math.min(chunkSize, length - p),
      start = offset + p;
    for (let attempt = 0; ; attempt++) {
      try {
        const url = new URL("scene-data.zip", location.href);
        url.searchParams.set("at", String(start));
        url.searchParams.set("bytes", String(n));
        const response = await fetch(url, {
          headers: { Range: "bytes=" + start + "-" + (start + n - 1) },
          signal,
        });
        if (
          !response.ok ||
          (response.status !== 206 &&
            Number(response.headers.get("content-length")) !== n)
        ) {
          await response.body?.cancel();
          throw Error("เซิร์ฟเวอร์ส่งข้อมูลช่วงที่ขอไม่ได้");
        }
        const bytes = new Uint8Array(await response.arrayBuffer());
        if (bytes.length !== n) throw Error("ดาวน์โหลดข้อมูลไม่ครบ");
        result.set(bytes, p);
        break;
      } catch (error) {
        if (signal?.aborted || attempt >= 2) throw error;
        await new Promise((resolve) =>
          setTimeout(resolve, 350 * (attempt + 1)),
        );
      }
    }
  }
  return result;
}
function section(asset, offset, bytes, signal) {
  const n = Math.max(0, Math.min(bytes, asset.bytes - offset));
  return readAt(asset.offset + offset, n, signal);
}
function remove(key) {
  const m = meshes.get(key);
  if (m) {
    scene.remove(m);
    m.dispose();
    meshes.delete(key);
  }
}
function clear() {
  for (const k of [...meshes.keys()]) remove(k);
}
async function addMesh(key, asset, request) {
  let m;
  if (asset.type === "rad") {
    const paging = new PagedSplats({
      fileType: SplatFileType.RAD,
      fetchSource: {
        fetchRange: (signal, start, n) =>
          section(asset, start, n, signal).catch((error) => {
            if (!signal.aborted && request === generation)
              notice("อ่านข้อมูลฉากไม่สำเร็จ · " + error.message);
            throw error;
          }),
      },
    });
    try {
      await paging.getRadMeta();
    } catch (e) {
      paging.dispose();
      throw e;
    }
    m = new SplatMesh({ paged: paging });
  } else {
    const bytes = await section(asset, 0, asset.bytes);
    if (request !== generation) return;
    m = new SplatMesh({
      fileBytes: bytes,
      fileName: "scene." + asset.type,
      raycastable: false,
      extSplats: true,
    });
    if (asset.type === "spz") m.quaternion.set(1, 0, 0, 0);
  }
  try {
    await m.initialized;
  } catch (e) {
    m.dispose();
    throw e;
  }
  if (request !== generation) {
    m.dispose();
    return;
  }
  meshes.set(key, m);
  scene.add(m);
}
function distanceToBlock(block) {
  const pos = camera.position;
  let nearest = Infinity;
  for (const w of block.shots)
    nearest = Math.min(
      nearest,
      (pos.x - w.p[0]) ** 2 + (pos.y - w.p[1]) ** 2 + (pos.z - w.p[2]) ** 2,
    );
  return nearest;
}
function plan() {
  const sorted = [...component.blocks].sort(
    (a, b) => distanceToBlock(a) - distanceToBlock(b),
  );
  const nearCount = { low: 1, normal: 2, high: 3 }[$("quality").value];
  const priority = [],
    desired = new Set();
  for (const [i, b] of sorted.entries()) {
    const detail = b.main.type === "rad" || i < nearCount || !b.coarse;
    const key = b.id + (detail ? "/full" : "/coarse");
    priority.push({ key, asset: detail ? b.main : b.coarse, block: b });
    desired.add(key);
  }
  return { priority, desired };
}
async function refresh() {
  if (!sourceReady || !component || pending) return;
  pending = true;
  const token = generation;
  try {
    // Load the nearest region first. A fallback block retains its old
    // representation until its replacement is ready.
    for (
      let iteration = 0;
      iteration < component.blocks.length + 3;
      iteration++
    ) {
      if (token !== generation) break;
      const { priority, desired } = plan();
      const next = priority.find((p) => !meshes.has(p.key));
      if (!next) {
        for (const k of [...meshes.keys()]) if (!desired.has(k)) remove(k);
        break;
      }
      // Demote distant fallback meshes before promoting another one.
      const demote = priority.find(
        (p) =>
          p.key.endsWith("/coarse") &&
          meshes.has(p.block.id + "/full") &&
          !meshes.has(p.key),
      );
      const item = demote || next;
      await addMesh(item.key, item.asset, token);
      if (token !== generation) break;
      for (const suffix of ["/coarse", "/full"])
        if (item.block.id + suffix !== item.key) remove(item.block.id + suffix);
    }
  } catch (e) {
    if (token === generation) notice("เปิดฉากไม่สำเร็จ · " + e.message);
  } finally {
    pending = false;
    if (token !== generation && sourceReady) refresh();
  }
}
function goTo(index) {
  if (!component) return;
  const shots = component.shots;
  waypoint = Math.max(0, Math.min(shots.length - 1, index));
  const w = shots[waypoint];
  camera.position.fromArray(w.p);
  up.fromArray(w.up).normalize();
  camera.up.copy(up);
  camera.lookAt(new Vector3().fromArray(w.dir).add(camera.position));
  $("timeline").value = waypoint;
  $("time").textContent = timeLabel(w.t);
  $("previous").disabled = waypoint === 0;
  $("next").disabled = waypoint === shots.length - 1;
  refresh();
}
function selectComponent(index) {
  generation++;
  clear();
  component = meta.components[index];
  component.shots ??= component.blocks
    .flatMap((b) => b.shots)
    .sort((a, b) => a.t - b.t);
  $("timeline").max = component.shots.length - 1;
  goTo(0);
  state("loading", "กำลังโหลดพื้นที่");
}
function quality() {
  const mode = $("quality").value;
  spark.lodSplatCount = { low: 450000, normal: 950000, high: 1700000 }[mode];
  renderer.setPixelRatio(
    Math.min(devicePixelRatio, { low: 1, normal: 1.35, high: 1.8 }[mode]),
  );
  resize();
  refresh();
}
function resize() {
  const r = $("canvas").getBoundingClientRect();
  camera.aspect = r.width / r.height;
  camera.updateProjectionMatrix();
  renderer.setSize(r.width, r.height, false);
}
function frame(now) {
  if (document.hidden) return;
  const dt = Math.min(0.08, Math.max(0, (now - timer) / 1000));
  timer = now;
  if (component && keys.size) {
    const speed =
      component.speed *
      dt *
      (keys.has("ShiftLeft") || keys.has("ShiftRight") ? 4 : 1);
    camera.getWorldDirection(forward);
    right.crossVectors(forward, up).normalize();
    camera.position.addScaledVector(
      forward,
      speed * (Number(keys.has("KeyW")) - Number(keys.has("KeyS"))),
    );
    camera.position.addScaledVector(
      right,
      speed * (Number(keys.has("KeyD")) - Number(keys.has("KeyA"))),
    );
  }
  renderer.render(scene, camera);
  if (
    sourceReady &&
    component &&
    $("message").hidden &&
    spark.activeSplats > 0
  ) {
    const label = component.blocks.length;
    if ($("app").dataset.state !== "ready")
      state(
        "ready",
        label.toLocaleString() +
          " ช่วงฉาก · " +
          component.shots.length +
          " ตำแหน่งกล้อง",
      );
    $("app").dataset.rendered = String(spark.activeSplats);
  }
}
async function openSource() {
  try {
    const b = await section(meta.identity, 0, meta.identity.bytes);
    if (new TextDecoder().decode(b) !== meta.id)
      throw Error("ไฟล์ ZIP คนละชุดกับตัวดูนี้");
    sourceReady = true;
    $("message").hidden = true;
    selectComponent(Number($("component").value || 0));
  } catch (e) {
    sourceReady = false;
    notice(e.message);
  }
}
try {
  renderer = new WebGLRenderer({
    antialias: false,
    alpha: false,
    powerPreference: "high-performance",
  });
  scene = new Scene();
  scene.background = new Color(0x151a18);
  camera = new PerspectiveCamera(78, 1, 0.005, 100000);
  spark = new SparkRenderer({
    renderer,
    lodSplatCount: 950000,
    maxPagedSplats: 2621440,
    pagedExtSplats: true,
  });
  scene.add(spark);
  const canvas = renderer.domElement;
  canvas.tabIndex = 0;
  canvas.setAttribute("aria-label", "ฉากสามมิติ");
  $("canvas").append(canvas);
  new ResizeObserver(resize).observe($("canvas"));
  quality();
  renderer.setAnimationLoop(frame);
  const pointer = { id: null, x: 0, y: 0 };
  canvas.onpointerdown = (e) => {
    if (pointer.id !== null) return;
    pointer.id = e.pointerId;
    pointer.x = e.clientX;
    pointer.y = e.clientY;
    canvas.setPointerCapture(e.pointerId);
    canvas.focus({ preventScroll: true });
  };
  canvas.onlostpointercapture = () => {
    pointer.id = null;
  };
  canvas.onpointermove = (e) => {
    if (pointer.id !== e.pointerId) return;
    const scale = (camera.fov * Math.PI) / 180 / canvas.clientHeight;
    camera
      .getWorldDirection(forward)
      .applyAxisAngle(up, -(e.clientX - pointer.x) * scale);
    right.crossVectors(forward, up).normalize();
    const pitch = Math.asin(Math.max(-1, Math.min(1, forward.dot(up))));
    forward.applyAxisAngle(
      right,
      Math.max(-1.54, Math.min(1.54, pitch - (e.clientY - pointer.y) * scale)) -
        pitch,
    );
    camera.lookAt(forward.add(camera.position));
    pointer.x = e.clientX;
    pointer.y = e.clientY;
  };
  canvas.onwheel = (e) => {
    if (!component) return;
    e.preventDefault();
    camera.getWorldDirection(forward);
    camera.position.addScaledVector(
      forward,
      -Math.sign(e.deltaY) * component.speed * 0.15,
    );
  };
  addEventListener("keydown", (e) => {
    if (
      !component ||
      e.altKey ||
      e.metaKey ||
      e.ctrlKey ||
      e.target.closest?.("select,input")
    )
      return;
    if (
      ["KeyW", "KeyA", "KeyS", "KeyD", "ShiftLeft", "ShiftRight"].includes(
        e.code,
      )
    ) {
      e.preventDefault();
      keys.add(e.code);
    }
    if (e.code === "ArrowRight" || e.code === "ArrowLeft") {
      e.preventDefault();
      goTo(waypoint + (e.code === "ArrowRight" ? 1 : -1));
    }
  });
  addEventListener("keyup", (e) => keys.delete(e.code));
  addEventListener("blur", () => keys.clear());
  for (const b of document.querySelectorAll("[data-move]")) {
    b.onpointerdown = (e) => {
      b.setPointerCapture(e.pointerId);
      keys.add(b.dataset.move);
    };
    b.onlostpointercapture = () => keys.delete(b.dataset.move);
  }
  $("previous").onclick = () => goTo(waypoint - 1);
  $("next").onclick = () => goTo(waypoint + 1);
  $("timeline").oninput = (e) => goTo(Number(e.target.value));
  $("component").onchange = (e) => selectComponent(Number(e.target.value));
  $("quality").onchange = quality;
  $("pick").onchange = (e) => {
    localFile = e.target.files[0];
    if (localFile) openSource();
  };
  $("retry").onclick = () => openSource();
  $("expand").onclick = () => {
    if (document.fullscreenElement) document.exitFullscreen();
    else document.documentElement.requestFullscreen().catch(() => {});
  };
  setInterval(() => {
    if ($("message").hidden) refresh();
  }, 850);
  if (offline)
    notice("เลือกไฟล์ scene-data.zip ที่ดาวน์โหลดพร้อมตัวดูนี้", false);
  else openSource();
} catch (e) {
  notice("เปิด WebGL 2 ไม่สำเร็จ · " + e.message, false);
}
