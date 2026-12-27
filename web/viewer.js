import {importModel} from "./import-model.js";
import {cameraTrack} from "./camera-track.js";
import {readRoute,streamRoute} from "./route-stream.js";
import { walkControls } from "./walk.js";
import { SparkRenderer, SplatMesh } from "@sparkjsdev/spark";
import { Color, PerspectiveCamera, Scene, Vector3, WebGLRenderer } from "three";
import { OrbitControls } from "three/addons/controls/OrbitControls.js";
import { createViewTextures } from "./view-textures.js";
import { farLimit, fitProjection, nearLimit, trainedProjection } from "./display-sampling.js";
import { decodeScene, decodeSceneChunks, readScene } from "./scene-bytes.js";
import { renderProcessing } from "./processing.js";
import { renderRouteLinks } from "./route-links.js";

const byId = (id) => document.getElementById(id);
const viewport = byId("viewport");
const status = byId("status");
const notice = byId("notice");
const noticeText = byId("notice-text");
const progress = byId("load-progress");
const reset = byId("reset");
const orbit = byId("orbit");
const fullscreen = byId("fullscreen");
const poster = byId("poster");
const reload = byId("reload");
const modelPicker = byId("model-picker");
const download = byId("download");
const downloadGlb = byId("download-glb");
const number = new Intl.NumberFormat("en-US");

const requestedScene = new URLSearchParams(window.location.search).get("scene");
const sceneId = requestedScene && /^[A-Za-z0-9_-]{1,64}$/.test(requestedScene) ? requestedScene : null;
const job = new URLSearchParams(location.search).get("job");
const jobId = /^[0-9a-f-]{36}$/.test(job || "") ? job : null;
const embedded = document.getElementById("embedded-scene");
const snapshot = embedded ? JSON.parse(embedded.textContent) : null;
if (snapshot?.scene?.processing?.navigation) {
  renderRouteLinks(byId("route-links"), snapshot.scene.processing.navigation);
}
if (embedded) embedded.textContent = "";
const isRoute = Boolean(snapshot?.walk || (!snapshot && new URLSearchParams(location.search).has("route")));
const isImport=!snapshot && new URLSearchParams(location.search).has("import");
const sceneRoot = snapshot ? null : new URL(jobId ? `/api/jobs/${jobId}/scene/` : `${import.meta.env.BASE_URL}scene/${sceneId ? `${sceneId}/` : ""}`, window.location.origin);
const asset = (file) => snapshot ? snapshot.assets[file] : new URL(file, sceneRoot).href;

byId("pipeline-link").hidden = Boolean(sceneId || jobId || isRoute);
byId("downloads").addEventListener("click", (event) => {
  if (event.target.closest("a")) byId("downloads").hidePopover();
});

function updateStatus(label, state) {
  status.textContent = label;
  status.dataset.state = state;
}

function showMessage(message) {
  noticeText.textContent = message;
  notice.hidden = false;
}

function timestamp(seconds) {
  const mins = Math.floor(seconds / 60);
  const secs = (seconds % 60).toFixed(1).padStart(4, "0");
  return `${mins}:${secs}`;
}

function showStats(meta) {
  const { video, stats } = meta;
  const title = meta.title || "ฉาก 3 มิติ";
  document.title = `${title} · Splat Studio`;
  byId("scene-title").textContent = title;
  byId("scene-title").title = title;
  byId("video-name").textContent = video.name || "input.mp4";
  byId("video-info").textContent = isImport
    ? "ไฟล์ในเครื่อง · ไม่มีเส้นทางกล้องสำหรับ Auto Tour"
    : meta.route ? meta.route.parts.length + " ช่วง · " + timestamp(video.duration)
    : `${video.width} × ${video.height} · ${video.duration.toFixed(1)} วินาที`;
  byId("frames").textContent = `${number.format(stats.frames)} / ${number.format(stats.sampledFrames)}`;
  const measured = data => {
    const camera = meta.automatic?.camera || (/\.insv$/i.test(video.name) ? "x4" : "perspective");
    renderProcessing(byId("model-processing"), data, camera);
    byId("frames").parentElement.hidden = Number.isInteger(data?.counts?.registeredCaptures);
  };
  if (meta.processing) measured(meta.processing);
  else if (!snapshot && jobId) {
    // Older signed jobs have measured clocks beside the published scene.
    // Load those without touching the saved model or blocking WebGL.
    fetch(`/api/jobs/${jobId}/processing`, {cache: "no-store"})
      .then(response => response.ok ? response.json() : null).then(measured).catch(() => {});
  }
  byId("points").parentElement.hidden = !Number.isFinite(stats.points);
  byId("error").parentElement.hidden = !Number.isFinite(stats.reprojectionError);
  if (Number.isFinite(stats.points)) byId("points").textContent = number.format(stats.points);
  if (Number.isFinite(stats.reprojectionError)) byId("error").textContent = `${stats.reprojectionError.toFixed(2)} px`;
  if (meta.method === "sharp") {
    byId("frames-label").textContent = "เฟรมต้นแบบ";
    byId("resolution-label").textContent = "ความละเอียดต้นแบบ";
    byId("steps").parentElement.hidden = true;
    byId("view-label").textContent = "มุมใกล้ภาพต้นแบบ";
  }
  if (meta.surfaceNote) byId("view-label").textContent = meta.surfaceNote;
}

function modelOptions(meta) {
  if (meta.models) return meta.models;
  if (!meta.model) return [];
  const { splats, steps, engine } = meta.stats;
  return [{
    id: "540p", width: 960, height: 540, splats, steps, engine,
    model: meta.model, download: meta.download, rotation: meta.modelRotation,
  }];
}

function showModelStats(model, evalFrames) {
  byId("resolution").textContent = `${model.width} × ${model.height}`;
  byId("splats").textContent = number.format(model.splats);
  for (const [id, key] of [["pruned", "removedSplats"], ["softened", "softenedSplats"],
                           ["stereo-seeds", "stereoSeeds"], ["plane-seeds", "interpolatedSeeds"]]) {
    const stat = byId(id);
    const count = model.surfaceEvidence?.[key];
    stat.parentElement.hidden = !Number.isFinite(count);
    if (Number.isFinite(count)) stat.textContent = number.format(count);
  }
  byId("steps-label").textContent = model.surfaceEvidence || (!jobId && !["540p", "cuda", "automatic"].includes(model.id)) ? "รอบเทรนเพิ่ม" : "รอบเทรน";
  byId("steps").textContent = number.format(model.steps);
  byId("engine").textContent = model.engine;
  byId("quality").hidden = !Number.isFinite(model.evalPsnr);
  if (!byId("quality").hidden) {
    byId("quality-label").textContent = model.evalSize ? `PSNR ทดสอบที่ ${model.evalSize} px` : "PSNR ทดสอบที่ 1080p";
    byId("quality-label").title = model.evalSize ? `วัดจาก ${evalFrames} มุมที่กันไว้ทดสอบ` : `วัดจาก ${evalFrames} เฟรมที่กันไว้ เทียบทั้งสองโมเดลที่ 1920 × 1080`;
    byId("psnr").textContent = `${model.evalPsnr.toFixed(2)} dB`;
  }
  if(model.id==="file" && isImport){
    for(const id of ["frames","steps","resolution"])byId(id).parentElement.hidden=true;
    byId("engine").textContent="Gaussian Splat";
    return;
  }
  const filename = model.download || model.model;
  download.href = asset(filename);
  download.download = filename;
  download.hidden = !model.download;
  const packed = byId("download-spz");
  packed.hidden = Boolean(snapshot) || !model.model?.endsWith(".spz");
  packed.href = asset(model.model);
  packed.download = model.model;
  const offline = byId("offline");
  offline.hidden = Boolean(snapshot);
  offline.href = "/api/offline?" + new URLSearchParams(jobId ? {job:jobId,model:model.id} : {scene:sceneId || "",model:model.id});
  offline.download = (sceneId || jobId || "scene") + ".html";
  if (snapshot?.stream) {
    download.hidden = offline.hidden = false;
    download.href = download.download = "scene.ply";
    offline.href = offline.download = "viewer.html";
    packed.hidden = model.model !== "scene.spz";
    packed.href = packed.download = "scene.spz";
  }
  downloadGlb.hidden = !model.glb;
  byId("export").hidden = !document.querySelector("#downloads a:not([hidden])");
  if (model.glb) {
    downloadGlb.href = asset(model.glb);
    downloadGlb.download = model.glb;
  }
}

function renderTimeline(shots) {
  const strip = byId("views");
  return new Map(shots.map((shot) => {
    const button = document.createElement("button");
    button.type = "button";
    button.className = "shot";
    button.disabled = true;
    button.setAttribute("aria-pressed", "false");
    button.setAttribute("aria-label", `มุมกล้อง ${timestamp(shot.time)}`);

    if(isImport){
      button.classList.add("route-stop");
      button.setAttribute("aria-label",shot.name);
      button.textContent=shot.name;
      strip.append(button);
      return [shot.name,button];
    }
    if(shot.part!=null){
      button.classList.add("route-stop");
      button.textContent="ช่วง "+(shot.part+1);
      const time=document.createElement("small");
      time.textContent=timestamp(shot.time);
      button.append(time);
      strip.append(button);
      return [shot.name,button];
    }
    const image = document.createElement("img");
    image.src = asset(shot.image);
    image.alt = "";
    const label = document.createElement("span");
    label.textContent = shot.withheld ? `${timestamp(shot.time)} · กันไว้ทดสอบ` : timestamp(shot.time);
    button.append(image, label);
    strip.append(button);
    return [shot.name, button];
  }));
}

async function readMetadata() {
  if(isImport){
    document.querySelector(".site-nav").hidden=true;
    document.querySelector(".brand").target="_top";
    return importModel();
  }
  if(isRoute) return readRoute(snapshot?.walk);
  if (snapshot) return snapshot.scene;
  const response = await fetch(asset("scene.json"), { cache: "no-store" });
  if (!response.ok) throw new Error(`Scene metadata returned HTTP ${response.status}`);
  const meta=await response.json();
  if(jobId && meta.automatic){
    try {
      const response=await fetch("/api/jobs/"+jobId+"/live/clock.json");
      const clock=response.ok?await response.json():null;
      const path=clock && cameraTrack(clock.cameras,clock);
      if(path && path.steps.every((s,i)=>!i || (s.index===path.steps[i-1].index+1 && s.time-path.steps[i-1].time<=2))){
        meta.tourShots=path.steps.map(step=>{
          const view=step.views.get(path.directions[0]);
          return {...view,time:step.time,target:view.position.map((v,i)=>v+view.forward[i])};
        });
      }
    }catch{ /* Saved views are still available for older jobs. */ }
  }
  return meta;
}

async function start() {
  const meta = await readMetadata();
  const variants = modelOptions(meta);
  const home = meta.shots.find((shot) => shot.name === meta.homeView) || meta.shots[0];
  const requestedShot = new URLSearchParams(location.search).get("shot");
  const initialShot = meta.shots.find((shot) => shot.name === requestedShot) || home;
  const shots = renderTimeline(meta.shots);
  showStats(meta);
  if(meta.route){
    byId("views-title").textContent="ช่วงเส้นทาง";
    byId("frames-label").textContent="ตำแหน่งกล้อง";
    byId("frames").textContent=number.format(meta.route.track.length);
    byId("resolution").parentElement.hidden=byId("steps").parentElement.hidden=byId("quality").hidden=true;
    byId("splats").textContent=number.format(meta.route.parts.reduce((sum,p)=>sum+p.splats,0));
    byId("engine").textContent="3DGS · Streaming";
  }else if(!isImport){
    poster.src=asset(initialShot.image);
    poster.hidden=false;
  }
  if (snapshot?.stream && location.protocol === "file:") {
    updateStatus("เปิดไฟล์ออฟไลน์", "loading");
    showMessage("ดาวน์โหลดและเปิด viewer.html จากโฟลเดอร์เดียวกันใน Drive เพื่อดูฉากออฟไลน์");
    return;
  }

  if (!variants.length && !meta.route) {
    updateStatus("กำลังเทรนโมเดล", "loading");
    showMessage("ภาพนี้มาจากวิดีโอ  โมเดล 3 มิติกำลังประมวลผล");
    reload.hidden = false;
    async function checkForModel() {
      const latest = await readMetadata().catch(() => null);
      if (latest && modelOptions(latest).length) window.location.reload();
      else setTimeout(checkForModel, 5000);
    }
    setTimeout(checkForModel, 5000);
    return;
  }

  if(!meta.route) showModelStats(variants.find((item) => item.id === meta.defaultModel) || variants[0], meta.evalFrames);
  const renderer = new WebGLRenderer({ alpha: true, powerPreference: "high-performance" });
  renderer.setPixelRatio(Math.min(window.devicePixelRatio, meta.route?1:1.5));
  const sceneBackground = new Color("#232322");
  const isolatedBackground = new Color("#888d81");
  renderer.setClearColor(sceneBackground, 1);
  renderer.domElement.setAttribute("aria-label", `โมเดล 3 มิติแบบโต้ตอบ · ${meta.title || "ฉาก 3 มิติ"}`);
  renderer.domElement.hidden = true;
  viewport.prepend(renderer.domElement);

  const scene = new Scene();
  const camera = new PerspectiveCamera(55, 1, meta.radius * 0.006, meta.route ? meta.route.pace*10000 : farLimit(meta));
  const normalNear = camera.near;
  const clearNear = nearLimit(meta, normalNear);
  const clipInput = byId("clip-near");
  if (clipInput && clearNear !== null) {
    byId("clip-option").hidden = false;
    clipInput.checked = false;
    clipInput.onchange = () => {
      camera.near = clipInput.checked ? clearNear : normalNear;
      resize();
    };
  }
  camera.up.fromArray(meta.up);
  camera.position.fromArray(initialShot.position);
  const focus = new Vector3().fromArray(meta.focus);
  const controls = new OrbitControls(camera, renderer.domElement);
  controls.target.fromArray(initialShot.target);
  controls.cursor.copy(focus);
  controls.minDistance = meta.radius * 0.22;
  controls.maxDistance = meta.radius * 2.4;
  controls.maxTargetRadius = meta.route?Infinity:meta.radius * 1.25;
  controls.rotateSpeed = 0.7;
  controls.enableDamping = true;
  controls.autoRotateSpeed = 0.8;
  controls.enabled = false;

  let pending = false;
  let ready = false;
  let currentShot = initialShot;
  let previousTime = 0;
  const textureInput = byId("view-textures");
  const textures = !meta.automatic && meta.viewTextures ? createViewTextures(asset(meta.viewTextures), requestRender, () => {
    byId("texture-error").hidden = false;
  }) : null;
  textureInput.onchange = () => textures?.setEnabled(textureInput.checked);
  function requestRender() {
    if (!ready || pending) return;
    pending = true;
    requestAnimationFrame((time) => {
      pending = false;
      const delta = Math.min((time - previousTime) / 1000, 0.05);
      previousTime = time;
      if(!walk.active) controls.update(delta);
      if(!walk.tick(delta)) return;
      renderer.render(scene, camera);
      textures?.render(renderer, camera);
      if (controls.autoRotate) requestRender();
    });
  }

  let visibleIndex=-1;
  function routeStatus(message,error,index){
    if(message){
      showMessage(message);
      updateStatus(error?"โหลดไม่สำเร็จ":"กำลังโหลด",error?"error":"loading");
      reload.hidden=!error;
      return;
    }
    if (notice.hidden && visibleIndex === index) return;
    updateStatus("พร้อมสำรวจ", "ready");
    notice.hidden=true;
    reload.hidden=true;
    if(visibleIndex!==index){
      currentShot=meta.shots[index];
      visibleIndex=index;
      byId("view-label").textContent="ช่วง "+(index+1)+" / "+meta.shots.length;
      select(currentShot.name);
    }
  }
  const stream=meta.route?streamRoute(meta.route,scene,requestRender,routeStatus):null;
  if(stream)reload.onclick=stream.retry;
  const walk = walkControls(renderer.domElement,camera,controls,meta,requestRender,() => {
    if(!stream)select();
  },() => spin(false),stream,()=>stream?stream.meshes():activeModel?[activeModel.mesh]:[]);
  const spark = new SparkRenderer({
    renderer, onDirty: requestRender, accumExtSplats: true,
    ...(meta.automatic?.display || meta.route ? trainedProjection : {}),
  });
  scene.add(spark);

  function select(name) {
    const strip = byId("views");
    const selected = shots.get(name);
    if (selected?.getAttribute("aria-pressed") === "true") return;
    strip.querySelector('[aria-pressed="true"]')?.setAttribute("aria-pressed", "false");
    if (selected) {
      selected.setAttribute("aria-pressed", "true");
      const bounds = strip.getBoundingClientRect();
      const tile = selected.getBoundingClientRect();
      if (tile.left < bounds.left || tile.right > bounds.right) {
        strip.scrollLeft += tile.left - bounds.left - (bounds.width - tile.width) / 2;
      }
    }
    const index = selected ? meta.shots.indexOf(currentShot) + 1 : "–";
    byId("shot-number").textContent = `${index} / ${shots.size}`;
  }

  function spin(enabled) {
    controls.autoRotate = enabled;
    orbit.setAttribute("aria-pressed", String(enabled));
    if (enabled) {
      if(!stream){controls.target.copy(focus);select();}
    }
    requestRender();
  }

  function resize() {
    const { clientWidth: w, clientHeight: h } = viewport;
    if (!w || !h) return;
    fitProjection(camera, renderer, spark, currentShot, meta.automatic, w, h);
    requestRender();
  }

  function goToShot(shot) {
    spin(false);
    currentShot = shot;
    walk.jump(shot);
    if (walk.active) {
      camera.up.fromArray(shot.up || meta.up);
      camera.position.fromArray(shot.position);
      camera.lookAt(new Vector3().fromArray(shot.target));
      select(shot.name); resize(); return;
    }
    camera.up.fromArray(shot.up || meta.up);
    camera.position.fromArray(shot.position);
    controls.target.fromArray(shot.target);
    // Clear residual damping immediately when jumping between recorded cameras.
    controls.enableDamping = false;
    controls.update();
    camera.position.fromArray(shot.position);
    controls.target.fromArray(shot.target);
    controls.update();
    controls.enableDamping = true;
    select(shot.name);
    resize();
  }

  const modelCache = new Map();
  const modelButtons = new Map();
  let activeModel;
  let latestRequest = 0;

  async function loadModel(variant) {
    if(meta.imported)return meta.imported;
    if (modelCache.has(variant.id)) return modelCache.get(variant.id);
    let source;
    if (snapshot?.stream) {
      progress.hidden = false;
      progress.max = snapshot.stream.bytes;
      progress.value = 0;
      const fileBytes = await readScene(variant.model, snapshot.stream.bytes, loaded => {
        progress.value = loaded;
      });
      source = {fileBytes, fileName: variant.model};
    } else if (snapshot) {
      const fileBytes = snapshot.modelBytes
        ? decodeSceneChunks(document.querySelectorAll("script.splat-chunk"), snapshot.modelBytes)
        : decodeScene(snapshot.model);
      source = {fileBytes, fileName: variant.model};
      snapshot.model = null;
    } else {
      source = {url: asset(variant.model)};
    }
    const mesh = new SplatMesh({
      ...source,
      extSplats: true,
      raycastable: false,
      onProgress(event) {
        if (ready || !event.lengthComputable || event.total <= 0) return;
        progress.hidden = false;
        progress.max = event.total;
        progress.value = event.loaded;
        if (event.loaded === event.total) showMessage("กำลังเปิดโมเดล 3 มิติ…");
      },
    });
    const loaded = mesh.initialized.then(() => {
      if (mesh.numSplats !== variant.splats) throw new Error(`Unexpected splat count for ${variant.id}`);
      if (variant.rotation) mesh.quaternion.fromArray(variant.rotation);
      if (variant.model.endsWith(".spz") && [2, 4, 8, 16].includes(variant.spzWorldScale)) {
        mesh.scale.setScalar(variant.spzWorldScale);
      }
      return mesh;
    }).catch((error) => {
      modelCache.delete(variant.id);
      mesh.dispose();
      throw error;
    });
    modelCache.set(variant.id, loaded);
    return loaded;
  }

  async function activateModel(variant) {
    const request = ++latestRequest;
    if (activeModel?.id === variant.id) {
      updateStatus("พร้อมสำรวจ", "ready");
      return;
    }
    if (ready) spin(false);
    const label = variant.label || variant.id;
    updateStatus(`กำลังโหลด ${label}`, "loading");
    try {
      const mesh = await loadModel(variant);
      if (request !== latestRequest) return;
      if (activeModel) scene.remove(activeModel.mesh);
      scene.add(mesh);
      activeModel = { id: variant.id, mesh };
      walk.resetGround();
      const hasTextures = Boolean(textures && !variant.isolated);
      byId("texture-option").hidden = !hasTextures;
      textures?.setEnabled(hasTextures && textureInput.checked);
      renderer.setClearColor(variant.isolated ? isolatedBackground : sceneBackground, 1);
      for (const [id, button] of modelButtons) {
        button.setAttribute("aria-pressed", String(id === variant.id));
      }
      const preview = Object.hasOwn(variant, "preview") ? variant.preview : meta.preview;
      byId("flight").hidden = Boolean(snapshot) || !preview;
      if (!snapshot && preview) byId("flight").href = asset(preview);
      showModelStats(variant, meta.evalFrames);
      updateStatus("พร้อมสำรวจ", "ready");
      requestRender();
    } catch (error) {
      if (request !== latestRequest) return;
      if (!activeModel) throw error;
      console.error(error);
      updateStatus(`โหลด ${label} ไม่สำเร็จ`, "error");
    }
  }

  if (variants.length > 1) {
    for (const variant of variants) {
      const button = document.createElement("button");
      button.type = "button";
      button.className = "model-choice";
      button.textContent = variant.label || (variant.id === "1080p" ? "1080p ใหม่" : `${variant.id} เดิม`);
      button.setAttribute("aria-pressed", "false");
      button.addEventListener("click", () => activateModel(variant));
      modelButtons.set(variant.id, button);
      modelPicker.append(button);
    }
  }
  const defaultVariant = variants.find((variant) => variant.id === meta.defaultModel) || variants[0];
  if(!stream)await activateModel(defaultVariant);
  if (variants.length > 1) {
    byId("view-label").hidden = true;
    modelPicker.hidden = false;
  }

  controls.addEventListener("change", requestRender);
  controls.addEventListener("start", () => {
    spin(false);
    if(!stream)select();
  });
  reset.addEventListener("click", () => goToShot(home));
  orbit.addEventListener("click", () => { walk.set(false); spin(!controls.autoRotate); });
  function updateFullscreenLabel() {
    const expanded = document.fullscreenElement === viewport || viewport.classList.contains("expanded");
    const label = expanded ? "ออกจากเต็มจอ" : "เต็มจอ";
    fullscreen.title = label;
    fullscreen.setAttribute("aria-label", label);
  }
  function expandViewport(expanded) {
    viewport.classList.toggle("expanded", expanded);
    document.body.classList.toggle("viewer-expanded", expanded);
    updateFullscreenLabel();
  }
  fullscreen.addEventListener("click", async () => {
    if (document.fullscreenElement === viewport) {
      await document.exitFullscreen();
    } else if (viewport.classList.contains("expanded")) {
      expandViewport(false);
    } else if (document.fullscreenEnabled && viewport.requestFullscreen) {
      await viewport.requestFullscreen().catch(() => expandViewport(true));
    } else {
      expandViewport(true);
    }
  });
  document.addEventListener("fullscreenchange", updateFullscreenLabel);
  document.addEventListener("keydown", (event) => {
    if (event.key === "Escape" && viewport.classList.contains("expanded")) {
      expandViewport(false);
    }
  });
  for (const shot of meta.shots) {
    const button = shots.get(shot.name);
    button.addEventListener("click", () => {
      goToShot(shot);
      if (walk.active) renderer.domElement.focus({preventScroll:true});
    });
    button.disabled = false;
  }

  function stepCamera(direction) {
    const index = meta.shots.indexOf(currentShot);
    goToShot(meta.shots[(index + direction + meta.shots.length) % meta.shots.length]);
  }
  byId("prev").onclick = () => stepCamera(-1);
  byId("next").onclick = () => stepCamera(1);
  byId("prev").disabled = byId("next").disabled = meta.shots.length < 2;
  window.addEventListener("keydown", e => {
    if (!ready || e.ctrlKey || e.metaKey || e.altKey || e.target.closest?.("input,select,textarea")) return;
    if (!["ArrowLeft","ArrowRight"].includes(e.key)) return;
    e.preventDefault();
    stepCamera(e.key === "ArrowRight" ? 1 : -1);
  });
  ready = true;
  controls.enabled = true;
  byId("walk-mode").disabled=byId("walk").disabled=false;
  walk.set(true);
  goToShot(initialShot);
  new ResizeObserver(resize).observe(viewport);
  renderer.domElement.hidden = false;
  poster.hidden = true;
  notice.hidden = !stream;
  reset.disabled = false;
  orbit.disabled = false;
  fullscreen.disabled = false;
}

reload.onclick=()=>window.location.reload();

start().catch((error) => {
  console.error(error);
  updateStatus("โหลดไม่สำเร็จ", "error");
  showMessage(isImport ? "กรุณาเลือกไฟล์ Gaussian Splat .spz หรือ .ply ที่สมบูรณ์" : isRoute ? "เปิดเส้นทางไม่ได้ · "+error.message : snapshot?.stream
    ? "ตรวจการเชื่อมต่อ Colab และ WebGL 2 หรือดาวน์โหลด viewer.html จาก Drive แล้วเปิดในเบราว์เซอร์"
    : "เปิดโมเดลไม่ได้ กรุณาตรวจว่าเบราว์เซอร์รองรับ WebGL 2 แล้วลองใหม่");
  progress.hidden = true;
  reload.hidden = false;
});
