import { BufferGeometry, Float32BufferAttribute, LineBasicMaterial, LineSegments, PerspectiveCamera,
  Points, PointsMaterial, Scene, Vector3, WebGLRenderer } from "three";
import { OrbitControls } from "three/addons/controls/OrbitControls.js";
import { PLYLoader } from "three/addons/loaders/PLYLoader.js";
import { SparkRenderer, SplatMesh } from "@sparkjsdev/spark";
import { fitProjection, trainedProjection } from "./display-sampling.js";

import { cameraTrack } from "./camera-track.js";
import { attachTrack } from "./track-panel.js";

const inspect = new URLSearchParams(location.search).get("track") === "1";
const el = id => document.getElementById(id);
const job = new URLSearchParams(location.search).get("job");
const root = `/api/jobs/${encodeURIComponent(job)}/live/`;
const stages = { queued: "รอประมวลผล", inspect: "กำลังตรวจวิดีโอ", reconstruct: "กำลังหาตำแหน่งกล้อง",
  train: "กำลังเทรน", surface: "กำลังปรับผิว", detail: "กำลังเก็บรายละเอียด", export: "กำลังบันทึกโมเดล",
  done: "สร้างโมเดลเสร็จแล้ว", stopping: "กำลังหยุดงาน", stopped: "หยุดงานแล้ว", error: "ประมวลผลไม่สำเร็จ" };
const phaseNames = { train: "เทรน", detail: "เก็บรายละเอียด", surface: "ปรับผิว" };
const vector = a => new Vector3().fromArray(a);
const fmt = n => n.toLocaleString("th-TH");

function cameraOutlines(cameras, radius) {
  const vertices = [];
  for (const shot of cameras) {
    const origin = vector(shot.position), forward = vector(shot.forward), up = vector(shot.up);
    const depth = radius * .027;
    const halfHeight = depth * Math.tan(Math.min(shot.fov, 100) * Math.PI / 360);
    const right = forward.clone().cross(up).multiplyScalar(halfHeight * shot.aspect);
    up.multiplyScalar(halfHeight);
    const center = origin.clone().addScaledVector(forward, depth);
    const corners = [[-1,-1],[1,-1],[1,1],[-1,1]].map(([x,y]) =>
      center.clone().addScaledVector(right, x).addScaledVector(up, y));
    for (const [i, corner] of corners.entries()) {
      vertices.push(...origin.toArray(), ...corner.toArray(), ...corner.toArray(), ...corners[(i + 1) % 4].toArray());
    }
  }
  const geometry = new BufferGeometry();
  geometry.setAttribute("position", new Float32BufferAttribute(vertices, 3));
  return new LineSegments(geometry, new LineBasicMaterial({ color: 0xff9059 }));
}

function createView(meta, geometry, renderer, track) {
  const viewport = el("live-viewport");
  renderer.setPixelRatio(Math.min(devicePixelRatio, 1.5));
  renderer.setClearColor(0x232322);
  const canvas = renderer.domElement;
  canvas.setAttribute("aria-label", "พรีวิวสามมิติแบบโต้ตอบ");
  viewport.prepend(canvas);
  const scene = new Scene();
  const radius = meta.radius, focus = vector(meta.focus), first = meta.cameras[0];
  const camera = new PerspectiveCamera(60, 1, radius * .0005, radius * 200);
  let controls;
  const cloud = new Points(geometry, new PointsMaterial({ vertexColors: true, size: 2, sizeAttenuation: false }));
  scene.add(cloud);
  let pending = false;
  function draw() {
    if (pending) return;
    pending = true;
    requestAnimationFrame(() => {
      pending = false;
      renderer.render(scene, camera);
    });
  }
  function setPose(position, up, target, fov) {
    // OrbitControls establishes its orbit axis from camera.up at construction.
    controls?.dispose();
    camera.up.copy(up);
    camera.position.copy(position);
    camera.fov = fov;
    camera.updateProjectionMatrix();
    controls = new OrbitControls(camera, canvas);
    controls.minDistance = radius * .002;
    controls.maxDistance = radius * 70;
    controls.target.copy(target);
    controls.addEventListener("change", draw);
    controls.addEventListener("start", () => {
      el("shot").value = "";
      if (track && !cloud.visible) {
        el("track-layer").textContent = "หมุนดูอิสระ";
        el("eye").setAttribute("aria-pressed", "false");
      }
    });
    controls.update();
    draw();
  }
  let updateInspection;
  const observer = new ResizeObserver(() => {
    camera.aspect = viewport.clientWidth / viewport.clientHeight;
    camera.updateProjectionMatrix();
    renderer.setSize(viewport.clientWidth, viewport.clientHeight, false);
    updateInspection?.();
    draw();
  });
  observer.observe(viewport);
  if (track) {
    document.title = "เส้นทางกล้อง · Splat Studio";
    canvas.setAttribute("aria-label", "เส้นทางกล้องสามมิติ");
    const preview = inspectScene({ scene, cloud, renderer, camera, viewport, draw });
    updateInspection = preview.resize;
    attachTrack({ track, scene, setPose, draw, preview });
    return { track: true };
  }
  const outlines = cameraOutlines(meta.cameras, radius);
  scene.add(outlines);
  const select = el("shot");
  select.append(...meta.cameras.map((shot, i) => new Option(shot.name, String(i))));
  select.onchange = () => {
    if (!select.value) return;
    const shot = meta.cameras[Number(select.value)];
    const position = vector(shot.position);
    setPose(position, vector(shot.up), position.clone().addScaledVector(vector(shot.forward), radius * .5),
      Math.min(110, shot.fov));
  };
  el("overview").onclick = () => {
    select.value = "";
    const up = vector(first.up);
    const position = focus.clone().addScaledVector(vector(first.forward), -2.2 * radius)
      .addScaledVector(up, 1.1 * radius);
    setPose(position, up, focus, 60);
  };
  el("poses").onchange = () => { outlines.visible = el("poses").checked; draw(); };
  for (const id of ["shot", "overview", "poses"]) el(id).disabled = false;
  el("overview").click();

  let spark, mesh;
  return {
    async update(model) {
      if (!spark) {
        spark = new SparkRenderer({ renderer, onDirty: draw, accumExtSplats: true, ...trainedProjection });
        scene.add(spark);
      }
      const next = new SplatMesh({ url: root + model.file, extSplats: true, raycastable: false });
      try {
        await next.initialized;
        if (next.numSplats !== model.splats) throw Error("Incomplete snapshot");
      } catch (error) { next.dispose(); throw error; }
      if (mesh) { scene.remove(mesh); mesh.dispose(); }
      mesh = next;
      cloud.visible = false;
      scene.add(mesh);
      draw();
    },
  };
}

function inspectScene({ scene, cloud, renderer, camera, viewport, draw }) {
  const base = new URL(root + "../scene/", location.origin);
  const { near, far } = camera;
  let data, spark, model, pending, active;
  async function open() {
    const response = await fetch(new URL("scene.json", base));
    if (!response.ok) throw Error("Missing scene");
    data = await response.json();
    const variant = data.models.find(item => item.id === data.defaultModel);
    if (!variant || variant.model !== "model.spz") throw Error("No automatic checkpoint");
    const mesh = new SplatMesh({
      url: new URL(variant.model, base).href, extSplats: true, raycastable: false,
    });
    try {
      await mesh.initialized;
      if (mesh.numSplats !== variant.splats) throw Error("Incomplete checkpoint");
      if (variant.rotation) mesh.quaternion.fromArray(variant.rotation);
      spark = new SparkRenderer({ renderer, onDirty: draw, accumExtSplats: true,
        ...(data.automatic?.display ? trainedProjection : {}) });
      scene.add(mesh, spark);
      model = mesh;
    } catch (e) { mesh.dispose(); throw e; }
  }
  function resize() {
    if (!active || !model || !viewport.clientWidth || !viewport.clientHeight) return;
    const reference = data.shots[0];
    const shot = { ...reference, imageAspect: active.aspect, fov: active.fov,
      focalRatio: active.focalRatio ?? reference.focalRatio,
      principalPoint: active.principalPoint ?? reference.principalPoint };
    fitProjection(camera, renderer, spark, shot, data.automatic, viewport.clientWidth, viewport.clientHeight);
    draw();
  }
  function show(shot) {
    active = shot;
    cloud.visible = !active;
    if (model) model.visible = spark.visible = Boolean(active);
    camera.near = active ? data.radius * .006 : near;
    camera.far = active ? Math.max(data.radius * 50, data.farClip || 0) : far;
    camera.updateProjectionMatrix();
    if (active) el("eye").setAttribute("aria-pressed", "true");
    el("track-layer").textContent = active ? "โมเดลที่เผยแพร่" : "จุดจากภาพจริง";
    resize();
  }
  async function load() {
    if (model) return true;
    notice("กำลังเปิดโมเดลที่เผยแพร่…");
    try {
      pending ??= open();
      await pending;
      notice();
      return true;
    } catch (error) {
      console.warn("Camera inspection", error);
      pending = null;
      notice("เปิดโมเดลไม่สำเร็จ ลองกดมองจากกล้องอีกครั้ง");
      return false;
    }
  }
  return { resize, show, load };
}

function notice(message = "") {
  el("notice").textContent = message;
  el("notice").hidden = !message;
}

async function getJson(name) {
  const res = await fetch(root + name, { cache: "no-store" });
  if (!res.ok) throw Object.assign(Error(res.statusText), { status: res.status });
  return res.json();
}

let view, revision, noWebGL = false;
async function poll() {
  let again = true;
  try {
    const state = await getJson("state");
    el("filename").textContent = state.name;
    el("filename").title = state.name;
    el("stage").dataset.state = state.stage === "done" ? "ready" : state.stage;
    el("stage").textContent = stages[state.stage] || state.stage;
    const finished = ["done", "error", "stopped"].includes(state.stage);
    if (state.stage === "done") {
      el("finished").href = `./viewer.html?job=${encodeURIComponent(job)}`;
      el("finished").hidden = false;
    }
    if (state.cameras && !view && !noWebGL) {
      const [meta, geometry] = await Promise.all([getJson("cameras.json"), new PLYLoader().loadAsync(root + "points.ply")]);
      let renderer;
      try { renderer = new WebGLRenderer({ antialias: true }); }
      catch { noWebGL = true; }
      if (renderer) {
        let sample = null;
        if (inspect && state.stage === "done") {
          try { sample = await getJson("clock.json"); }
          catch (error) {
            renderer.dispose();
            geometry.dispose();
            if (error.status !== 404 && error.status !== 409) throw error;
            notice(error.status === 409 ? "ข้อมูลเส้นทางกล้องเปลี่ยนไปจากตอนสร้างฉาก" : "งานนี้ไม่มีเวลาจากกล้องที่ตรวจสอบได้");
            again = false;
            return;
          }
        }
        const track = sample && cameraTrack(sample.cameras ?? meta.cameras, sample);
        if (sample && !track) {
          renderer.dispose();
          geometry.dispose();
          notice("เวลาจากกล้องไม่ครบ จึงแสดงเส้นทางที่ตรงกับเฟรมไม่ได้");
          again = false;
          return;
        }
        view = createView(meta, geometry, renderer, track);
        el("revision").textContent = `${fmt(meta.cameras.length)} มุมกล้อง · ${fmt(meta.points)} จุด`;
      }
    }
    if (view && !view.track && state.model && state.model.file !== revision) {
      await view.update(state.model);
      revision = state.model.file;
      el("revision").textContent = `${phaseNames[state.model.phase]} รอบที่ ${fmt(state.model.step)} · ${fmt(state.model.splats)} splats`;
    }
    notice(noWebGL ? "เปิด WebGL 2 ในเบราว์เซอร์เพื่อสำรวจพรีวิว 3D" : state.error ||
      (view ? "" : finished ? "งานนี้ไม่มีข้อมูลพรีวิว 3D" : "รอตำแหน่งกล้องจาก COLMAP…"));
    again = !finished;
  } catch (error) {
    if (error.status === 404) {
      el("stage").textContent = "ไม่พบงาน";
      el("stage").dataset.state = "error";
      notice("ไม่พบงานนี้");
      again = false;
    } else {
      notice("โหลดข้อมูลพรีวิวไม่สำเร็จ กำลังลองอีกครั้ง…");
      console.warn("Live preview", error);
    }
  }
  if (again) setTimeout(poll, 2500);
}
poll();
