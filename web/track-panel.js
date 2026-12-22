import {
  ArrowHelper, Box3, BufferGeometry, Float32BufferAttribute, Group, LineBasicMaterial, LineSegments,
  Points, PointsMaterial, Vector3,
} from "three";
import { exposureTime, trackSegments } from "./camera-track.js";

const el = id => document.getElementById(id);
const names = { mid: "กลาง", left: "ซ้าย", right: "ขวา", up: "บน", down: "ล่าง" };
const vector = a => new Vector3().fromArray(a);
const count = n => n.toLocaleString("th-TH");
function geometry(positions) {
  const data = new BufferGeometry();
  data.setAttribute("position", new Float32BufferAttribute(positions, 3));
  return data;
}

// This inspection uses the sparse, photographed landmarks. The separate
// viewer and exports always use the selected trained checkpoint.
export function attachTrack({ track, scene, setPose, draw, preview }) {
  const { steps, directions, selected } = track;
  const selector = el("track-direction"), slider = el("track-position");
  el("track-tools").hidden = false;
  el("track-label").hidden = false;
  el("live-viewport").setAttribute("aria-label", "เส้นทางกล้องและจุดอ้างอิงจากภาพถ่าย");
  el("overview").disabled = false;
  el("poses").parentElement.hidden = true;
  el("eye").hidden = false;
  el("shot").parentElement.hidden = true;
  el("track-count").textContent = count(steps.length) + " / " + count(selected) + " จังหวะ";
  if (steps.length < selected) {
    el("track-gaps").textContent = "ข้าม " + count(selected - steps.length) + " จังหวะที่หาตำแหน่งไม่ได้";
  }
  slider.max = String(steps.length - 1);
  for (const dir of directions) {
    const [lens, side] = dir.split("_");
    selector.add(new Option(side ? "เลนส์ " + lens.toUpperCase() + " · " + names[side] : "กล้องหลัก", dir));
  }
  selector.hidden = directions.length === 1;

  const overlay = new Group();
  scene.add(overlay);
  const style = { depthTest: false, depthWrite: false, transparent: true };
  const line = new LineSegments(new BufferGeometry(), new LineBasicMaterial({ ...style, color: 0xffbe76 }));
  const dots = new Points(new BufferGeometry(), new PointsMaterial({ ...style, color: 0xff823d, size: 3, sizeAttenuation: false }));
  const marker = new Points(geometry([0, 0, 0]), new PointsMaterial({ ...style, color: 0xffffff, size: 10, sizeAttenuation: false }));
  const arrow = new ArrowHelper(undefined, undefined, 1, 0xffe16a);
  for (const part of arrow.children) Object.assign(part.material, style);
  [line, dots, ...arrow.children, marker].forEach((obj, i) => { obj.renderOrder = i + 1; });
  overlay.add(line, dots, marker, arrow);
  let centre, size;
  const shotAt = i => steps[i].views.get(selector.value);
  function loadDirection() {
    const positions = steps.map((_, i) => vector(shotAt(i).position));
    const bounds = new Box3().setFromPoints(positions);
    centre = bounds.getCenter(new Vector3());
    size = Math.max(0.001, bounds.getSize(new Vector3()).length());
    line.geometry.dispose();
    dots.geometry.dispose();
    line.geometry = geometry(trackSegments(steps, selector.value));
    dots.geometry = new BufferGeometry().setFromPoints(positions);
    arrow.setLength(size * .1, size * .03, size * .018);
  }
  function update() {
    const i = slider.valueAsNumber, shot = shotAt(i), step = steps[i];
    const position = vector(shot.position), forward = vector(shot.forward).normalize();
    el("track-time").textContent = exposureTime(step.time);
    el("track-frame").textContent = "เฟรมต้นฉบับ " + count(step.frame);
    slider.setAttribute("aria-valuetext", el("track-time").textContent + " " + el("track-frame").textContent);
    marker.position.copy(position);
    arrow.position.copy(position);
    arrow.setDirection(forward);
    if (!overlay.visible) {
      setPose(position, vector(shot.up), position.clone().addScaledVector(forward, size * .35), Math.min(110, shot.fov));
      preview.show(shot);
    } else draw();
  }
  function mode(overview) {
    overlay.visible = overview;
    el("overview").setAttribute("aria-pressed", String(overview));
    el("eye").setAttribute("aria-pressed", String(!overview));
    if (overview) {
      preview.show(null);
      const first = steps[0].views.get(directions[0]);
      const up = vector(first.up), forward = vector(first.forward);
      const start = centre.clone().addScaledVector(up, size * 1.15).addScaledVector(forward, -size * .86);
      setPose(start, up, centre, 58);
    }
    update();
  }
  let requested = false;
  el("overview").onclick = () => { requested = false; mode(true); };
  el("eye").onclick = async () => {
    if (!overlay.visible) return update();
    requested = true;
    el("eye").disabled = true;
    const ready = await preview.load();
    el("eye").disabled = false;
    if (ready && requested) mode(false);
    else if (ready) preview.show(null);
  };
  selector.onchange = () => { loadDirection(); update(); };
  slider.oninput = update;
  loadDirection();
  mode(true);
}
