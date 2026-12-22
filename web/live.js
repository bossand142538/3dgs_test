import { BufferGeometry, Float32BufferAttribute, LineBasicMaterial, LineSegments, PerspectiveCamera,
  Points, PointsMaterial, Scene, Vector3, WebGLRenderer } from "three";
import { OrbitControls } from "three/addons/controls/OrbitControls.js";
import { PLYLoader } from "three/addons/loaders/PLYLoader.js";
import { SparkRenderer, SplatMesh } from "@sparkjsdev/spark";
import { trainedProjection } from "./display-sampling.js";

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

function createView(meta, geometry, renderer) {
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
  const outlines = cameraOutlines(meta.cameras, radius);
  scene.add(cloud, outlines);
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
    controls.addEventListener("start", () => { el("shot").value = ""; });
    controls.update();
    draw();
  }
  const observer = new ResizeObserver(() => {
    camera.aspect = viewport.clientWidth / viewport.clientHeight;
    camera.updateProjectionMatrix();
    renderer.setSize(viewport.clientWidth, viewport.clientHeight, false);
    draw();
  });
  observer.observe(viewport);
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
        view = createView(meta, geometry, renderer);
        el("revision").textContent = `${fmt(meta.cameras.length)} มุมกล้อง · ${fmt(meta.points)} จุด`;
      }
    }
    if (view && state.model && state.model.file !== revision) {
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
