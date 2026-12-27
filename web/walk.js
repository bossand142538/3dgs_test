import { Vector3, Quaternion, Matrix4 } from "three";
import { terrain } from "./terrain.js";
import { nearestTime } from "./path-position.js";
import { locationAt } from "./walk-track.js";

const $ = (id) => document.getElementById(id);
const clock = (t) => Math.floor(t / 60) + ":" + String(Math.floor(t % 60)).padStart(2, "0");
const clamp = (x, a, b) => Math.max(a, Math.min(x, b));
const vec = (a) => new Vector3().fromArray(a);
const travelSpeeds = [0.5, 1, 2, 4];
const flightSpeeds = [...travelSpeeds, 8, 16, 32];
const movementKeys = ["KeyW", "KeyA", "KeyS", "KeyD"];

// Prefer the recorded track. Older scenes only have selected camera views.
function scenePath(meta, up) {
  const shots = (meta.tourShots || meta.shots)
    .filter((s) => Number.isFinite(s.time))
    .sort((a, b) => a.time - b.time)
    .filter((s, i, list) => !i || s.time > list[i - 1].time);
  if (shots.length < 2) return null;
  const track = shots.map((s) => [s.time - shots[0].time, ...s.position]);
  const rotations = shots.map((s) =>
    new Quaternion().setFromRotationMatrix(new Matrix4().lookAt(vec(s.position), vec(s.target), up)),
  );
  const duration = track.at(-1)[0];
  const rate = track
    .slice(1)
    .map((p, i) => vec(p.slice(1)).distanceTo(vec(track[i].slice(1))) / (p[0] - track[i][0]))
    .filter((v) => v > 0)
    .sort((a, b) => a - b);
  const pace = clamp(
    rate[Math.floor(rate.length / 2)] || meta.radius * 0.2,
    meta.radius * 0.025,
    meta.radius,
  );
  function sample(t) {
    let i = 1;
    while (i < track.length - 1 && track[i][0] < t) i++;
    const u = clamp((t - track[i - 1][0]) / (track[i][0] - track[i - 1][0]), 0, 1);
    const position = locationAt(track, t);
    const dir = new Vector3(0, 0, -1).applyQuaternion(rotations[i - 1].clone().slerp(rotations[i], u));
    return { position, target: dir.add(vec(position)).toArray() };
  }
  return { track, sample, duration, pace, offset: shots[0].time };
}

export function walkControls(
  canvas,
  camera,
  orbit,
  meta,
  requestRender,
  manual,
  stopSpin,
  stream,
  meshes,
) {
  const button = $("walk"),
    picker = $("walk-mode"),
    play = $("tour-play"),
    seek = $("tour-seek"),
    speed = $("walk-speed"),
    slower = $("speed-down"),
    faster = $("speed-up"),
    boost = $("walk-boost");
  const up = vec(meta.up).normalize(),
    forward = new Vector3(),
    right = new Vector3();
  const path = meta.route || scenePath(meta, up);
  const pace = path?.pace || meta.radius * 0.2;
  const duration = path?.duration || 0;
  const keys = new Set();
  let active = false,
    pointer = null,
    mode = "free",
    playing = false,
    time = 0,
    seekTo = null,
    waiting = false;
  let yaw = 0,
    pitch = 0;
  const hint = (text) => {
    const box = $("walk-hint");
    if (box.textContent !== text) box.textContent = text;
    box.hidden = !text;
  };
  const ground = terrain(up, pace, meshes, requestRender, hint);
  const selectedSpeed = { free: 1, real: 1, tour: 1 };
  let boosting = false;
  let movementStart = 0;
  const scale = () => selectedSpeed[mode] * (boosting ? 3 : 1);
  function updateBoost(held) {
    boosting = held && active;
    boost.hidden = !boosting;
    if (boosting) boost.textContent = "Shift · เร่งชั่วคราว " + scale() + "×";
  }
  function setSpeed(value) {
    selectedSpeed[mode] = value;
    speed.value = String(value);
    slower.disabled = speed.selectedIndex === 0;
    faster.disabled = speed.selectedIndex === speed.options.length - 1;
    updateBoost(boosting);
  }
  function showSpeeds() {
    $("speed-control").hidden = !active;
    const levels = mode === "free" ? flightSpeeds : travelSpeeds;
    speed.replaceChildren(...levels.map((n) => new Option(n + "×", String(n))));
    setSpeed(selectedSpeed[mode]);
  }
  function changeSpeed(direction) {
    const index = clamp(speed.selectedIndex + direction, 0, speed.options.length - 1);
    setSpeed(Number(speed.options[index].value));
    canvas.focus({ preventScroll: true });
  }
  const stepLength = () => (mode === "real" ? pace : meta.route ? pace * 1.5 : meta.radius * 0.8);
  canvas.tabIndex = 0;
  picker.querySelector('[value="tour"]').disabled = !path;
  seek.max = duration;
  $("walk-timebar").hidden = !meta.route;

  function pause() {
    playing = false;
    play.textContent = "▶ เล่น";
    play.setAttribute("aria-pressed", "false");
  }
  function toggleTour() {
    if (playing) pause();
    else {
      if (time >= duration) seekTo = 0;
      playing = true;
      play.textContent = "Ⅱ หยุด";
      play.setAttribute("aria-pressed", "true");
    }
    requestRender();
  }
  function set(enabled) {
    if (enabled === active) return;
    if (enabled) {
      stopSpin();
      orbit.enableDamping = false;
      orbit.update();
      orbit.enableDamping = true;
    } else {
      pause();
      seekTo = null;
      camera.getWorldDirection(forward);
      orbit.target.copy(camera.position).addScaledVector(forward, meta.radius * 0.8);
      ground.reset();
      hint("");
      mode = "free";
      play.hidden = true;
      $("walk-timebar").hidden = !meta.route;
    }
    active = enabled;
    showSpeeds();
    picker.value = active ? mode : "orbit";
    orbit.enabled = !active;
    pointer = null;
    keys.clear();
    button.setAttribute("aria-pressed", String(active));
    $("drag-help").textContent = active ? "มองรอบตัว" : "หมุน";
    $("wheel-help").textContent = active ? "เดิน" : "ซูม";
    $("pan-help").hidden = active;
    requestRender();
  }
  function choose(name) {
    set(true);
    seekTo = null;
    mode = picker.value = name;
    showSpeeds();
    keys.clear();
    ground.reset();
    hint("");
    pause();
    yaw = pitch = 0;
    play.hidden = mode !== "tour";
    $("walk-timebar").hidden = !path || (!meta.route && mode !== "tour");
    $("wheel-help").textContent = mode === "tour" ? "เลื่อนเวลา" : "เดิน";
    if (mode === "tour" && path) {
      time = nearestTime(path.track, camera.position.toArray(), time, pace);
      toggleTour();
    } else {
      camera.up.copy(up);
      camera.lookAt(camera.position.clone().add(camera.getWorldDirection(forward)));
    }
    canvas.focus({ preventScroll: true });
    requestRender();
  }
  function move(a, b) {
    if (waiting) return;
    camera.getWorldDirection(forward);
    if (mode === "real") forward.projectOnPlane(up).normalize();
    right.crossVectors(forward, up).normalize();
    const delta = forward.multiplyScalar(a).addScaledVector(right, b);
    if (mode === "real") ground.move(camera.position, delta);
    else camera.position.add(delta);
    manual();
    requestRender();
  }
  function jump(shot) {
    keys.clear();
    ground.reset();
    hint("");
    yaw = pitch = 0;
    seekTo = null;
    time = clamp(shot.time - (path?.offset || 0), 0, duration);
  }

  picker.onchange = () => choose(picker.value);
  play.onclick = () => {
    toggleTour();
    canvas.focus({ preventScroll: true });
  };
  seek.oninput = () => {
    seekTo = Number(seek.value);
    yaw = pitch = 0;
    keys.clear();
    ground.reset();
    set(true);
    requestRender();
  };
  seek.onchange = () => canvas.focus({ preventScroll: true });
  slower.onclick = () => changeSpeed(-1);
  faster.onclick = () => changeSpeed(1);
  speed.onchange = () => {
    setSpeed(Number(speed.value));
    canvas.focus({ preventScroll: true });
  };
  button.onclick = () => {
    set(!active);
    canvas.focus({ preventScroll: true });
  };
  window.addEventListener("keydown", (e) => {
    if (
      button.disabled ||
      e.altKey ||
      e.metaKey ||
      e.ctrlKey ||
      e.target.closest?.("input,select,textarea,[contenteditable=true]")
    )
      return;
    if (e.code === "Space" && mode === "tour" && !e.target.closest?.("button")) {
      e.preventDefault();
      if (!e.repeat) toggleTour();
      return;
    }
    if (e.code.startsWith("Shift")) {
      if (!e.repeat) updateBoost(true);
      return;
    }
    if (
      active &&
      ["Equal", "NumpadAdd", "Minus", "NumpadSubtract", "Digit0", "Numpad0"].includes(e.code)
    ) {
      e.preventDefault();
      if (e.repeat) return;
      if (e.code.endsWith("0")) setSpeed(1);
      else changeSpeed(e.code === "Equal" || e.code === "NumpadAdd" ? 1 : -1);
      return;
    }
    if (!movementKeys.includes(e.code)) return;
    e.preventDefault();
    set(true);
    if (mode === "tour") choose("free");
    if (!keys.size) {
      movementStart = performance.now();
      updateBoost(e.shiftKey);
    }
    if (!keys.has(e.code)) {
      // A tap should still be precise at the highest sustained flight speeds.
      const step = stepLength() * 0.01125 * Math.min(scale(), 12);
      move(
        step * (Number(e.code === "KeyW") - Number(e.code === "KeyS")),
        step * (Number(e.code === "KeyD") - Number(e.code === "KeyA")),
      );
    }
    keys.add(e.code);
    requestRender();
  });
  window.addEventListener("keyup", (e) => {
    keys.delete(e.code);
    if (e.code.startsWith("Shift")) updateBoost(e.shiftKey);
  });
  function clearInput() {
    keys.clear();
    updateBoost(false);
  }
  window.addEventListener("blur", clearInput);
  document.addEventListener("visibilitychange", () => {
    if (document.hidden) clearInput();
  });
  canvas.addEventListener("pointerdown", (e) => {
    if (!active || e.button !== 0 || pointer) return;
    canvas.focus({ preventScroll: true });
    pointer = { id: e.pointerId, x: e.clientX, y: e.clientY };
    canvas.setPointerCapture(e.pointerId);
  });
  canvas.addEventListener("lostpointercapture", () => {
    pointer = null;
  });
  function look(dx, dy) {
    camera.getWorldDirection(forward).applyAxisAngle(up, dx);
    right.crossVectors(forward, up).normalize();
    const angle = Math.asin(clamp(forward.dot(up), -1, 1));
    forward.applyAxisAngle(right, clamp(angle + dy, -1.54, 1.54) - angle);
    camera.up.copy(up);
    camera.lookAt(forward.add(camera.position));
  }
  canvas.addEventListener("pointermove", (e) => {
    if (!active || pointer?.id !== e.pointerId) return;
    const factor = (camera.fov * Math.PI) / (180 * canvas.clientHeight);
    const dx = (e.clientX - pointer.x) * factor,
      dy = (e.clientY - pointer.y) * factor;
    if (mode === "tour") {
      yaw += dx;
      pitch = clamp(pitch + dy, -1.54, 1.54);
    } else look(dx, dy);
    pointer.x = e.clientX;
    pointer.y = e.clientY;
    manual();
    requestRender();
  });
  canvas.addEventListener(
    "wheel",
    (e) => {
      if (!active) return;
      e.preventDefault();
      const delta = clamp(
        e.deltaY * (e.deltaMode === 1 ? 16 : e.deltaMode === 2 ? canvas.clientHeight : 1),
        -160,
        160,
      );
      if (mode === "tour") {
        seekTo = clamp((seekTo ?? time) - delta * 0.012, 0, duration);
        requestRender();
      } else move(-delta * 0.001 * stepLength() * scale(), 0);
    },
    { passive: false },
  );

  function tick(dt) {
    const a = Number(keys.has("KeyW")) - Number(keys.has("KeyS"));
    const b = Number(keys.has("KeyD")) - Number(keys.has("KeyA"));
    if (active && mode !== "tour" && (a || b)) {
      // Do not charge an idle frame's elapsed time to a new key press.
      const heldSeconds = (performance.now() - movementStart) / 1000;
      const step = (Math.min(dt, heldSeconds) * stepLength() * scale()) / Math.hypot(a, b);
      move(a * step, b * step);
    }
    const follows = mode === "tour" || seekTo != null;
    let next = seekTo ?? time;
    if (playing && seekTo == null && !waiting) next = Math.min(duration, time + dt * scale());
    if (!follows && stream) next = nearestTime(path.track, camera.position.toArray(), time, pace);
    if (stream && !stream.sync(next)) {
      if (follows) seekTo = next;
      waiting = true;
      return false;
    }
    if (waiting && keys.size) requestRender();
    waiting = false;
    time = next;
    if (follows) {
      const sample = path.sample(time);
      camera.position.fromArray(sample.position);
      camera.up.copy(up);
      camera.lookAt(vec(sample.target));
      if (mode === "tour") look(yaw, pitch);
      if (time >= duration) pause();
      if (playing) requestRender();
      if (mode === "real") ground.reset();
      seekTo = null;
    }
    if (active && mode === "real") ground.tick(camera.position, dt);
    if (!$("walk-timebar").hidden) {
      seek.value = time;
      const text = clock(time) + " / " + clock(duration);
      if ($("walk-clock").textContent !== text) $("walk-clock").textContent = text;
    }
    return true;
  }
  return {
    set,
    jump,
    tick,
    resetGround: () => ground.reset(),
    get active() {
      return active;
    },
  };
}
