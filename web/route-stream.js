import { Matrix4, Quaternion, Vector3 } from "three";
import { SplatMesh } from "@sparkjsdev/spark";
import { decodeScene } from "./scene-bytes.js";
import { locationAt, plan, headings } from "./walk-track.js";
import { mergeRoute } from "../scripts/colab/route_merge.mjs";

const $ = (id) => document.getElementById(id);
const vec = (values) => new Vector3().fromArray(values);
async function fetchOK(url, options) {
  const res = await fetch(url, options);
  if (!res.ok) throw Error("อ่านไฟล์ไม่ได้ (" + res.status + ")");
  return res;
}

async function route(inline) {
  if (inline) {
    return { meta: inline.parts ? inline : mergeRoute(inline) };
  }
  const names = await (await fetchOK("/api/walks")).json();
  if (!names.length) throw Error("ยังไม่มีเส้นทางที่รวมแล้ว");
  const id = new URLSearchParams(location.search).get("route") || names[0];
  if (!names.includes(id)) throw Error("ไม่พบเส้นทางนี้");
  for (const name of names) $("routes").add(new Option("เส้นทาง " + name, name));
  $("routes").hidden = false;
  $("routes").value = id;
  $("routes").onchange = () => {
    location.search = new URLSearchParams({ route: $("routes").value });
  };
  const base = "/api/routes/" + id + "/";
  const data = await (await fetchOK(base + "walk.json")).json();
  return { meta: data.parts ? data : mergeRoute(data), base };
}

// Treat imported offline pages as data. Never execute their markup or scripts.
export function embeddedBytes(text, part) {
  const start = text.indexOf('id="embedded-scene">');
  const end = text.indexOf("</script>", start);
  if (start < 0 || end < 0) throw Error("ไม่พบข้อมูลโมเดล");
  const data = JSON.parse(text.slice(start + 'id="embedded-scene">'.length, end));
  if (data.model) return decodeScene(data.model);
  if (data.modelBytes !== part.bytes) throw Error("ขนาดโมเดลไม่ตรงกัน");
  const bytes = new Uint8Array(part.bytes);
  let offset = 0;
  for (const match of text.matchAll(
    /<script type="application\/octet-stream" class="splat-chunk">([A-Za-z0-9+/=]+)<\/script>/g,
  )) {
    const chunk = decodeScene(match[1]);
    bytes.set(chunk, offset);
    offset += chunk.length;
  }
  if (offset !== bytes.length) throw Error("ข้อมูลแบ่งส่วนไม่ครบ");
  return bytes;
}

async function modelBytes(base, part, signal) {
  const path = "sections/" + part.id + "/";
  let bytes;
  if (base && part.job) {
    if (!/^[a-f0-9-]{36}$/.test(part.job)) throw Error("รหัสงานไม่ถูกต้อง");
    bytes = new Uint8Array(
      await (await fetchOK("/api/jobs/" + part.job + "/scene/model.spz", { signal })).arrayBuffer(),
    );
  } else if (base) {
    const page = await (await fetchOK(base + path + "viewer.html", { signal })).text();
    bytes = embeddedBytes(page, part);
  } else {
    bytes = new Uint8Array(part.bytes);
    for (let at = 0; at < bytes.length; ) {
      const size = Math.min(4 * 1024 * 1024, bytes.length - at);
      const response = await fetchOK(path + part.model + "?at=" + at + "&bytes=" + size, {
        signal,
        cache: "no-store",
      });
      const piece = new Uint8Array(await response.arrayBuffer());
      if (piece.length !== size) throw Error("ได้รับข้อมูลโมเดลไม่ครบ");
      bytes.set(piece, at);
      at += size;
    }
  }
  if (bytes.length !== part.bytes) throw Error("ขนาดโมเดลไม่ตรงกัน");
  const hash = await crypto.subtle.digest("SHA-256", bytes);
  const hex = Array.from(new Uint8Array(hash), (v) => v.toString(16).padStart(2, "0")).join("");
  if (hex !== part.sha256) throw Error("โมเดลไม่ตรงกับชุดกล้อง");
  return bytes;
}

export async function readRoute(inline) {
  const { base, meta } = await route(inline);
  const { track, parts } = meta;
  if (
    meta.version !== 1 ||
    !parts.length ||
    !parts.every((p) => /^\d{3,6}$/.test(p.id) && ["scene.ply", "scene.spz"].includes(p.model))
  )
    throw Error("ข้อมูลเส้นทางไม่สมบูรณ์");

  const up = parts.reduce((u, p) => u.add(vec(p.up)), new Vector3()).normalize();

  const point = (t) => vec(locationAt(track, t));
  const rates = track
    .slice(1)
    .map((v, i) => vec(v.slice(1)).distanceTo(vec(track[i].slice(1))) / (v[0] - track[i][0]))
    .sort((a, b) => a - b);
  const pace = Math.max(0.0001, rates[Math.floor(rates.length / 2)]);
  const heading = headings(track, up.toArray(), pace);

  const duration = parts.at(-1).to;
  const sample = (t) => {
    const eye = point(t)
      .multiplyScalar(0.5)
      .addScaledVector(point(t - 0.34), 0.25)
      .addScaledVector(point(t + 0.34), 0.25);
    return {
      position: eye.toArray(),
      target: eye.addScaledVector(vec(heading(t)), pace * 3).toArray(),
    };
  };
  const shots = parts.map((p, i) => {
    const time = i === 0 ? 0 : Math.min(p.to, p.from + 1.5);
    return { name: p.id, time, ...sample(time), fov: 76, imageAspect: 1, part: i };
  });
  return {
    title: meta.source,
    video: { name: meta.source, duration },
    stats: { frames: track.length, sampledFrames: track.length },
    radius: pace * 5,
    up: up.toArray(),
    focus: shots[0].target,
    shots,
    route: { base, parts, track, pace, sample, duration },
  };
}

// Draw in the same scene and camera as the ordinary viewer. No second renderer.
export function streamRoute({ base, parts }, scene, redraw, status) {
  const cache = new Map();
  function release(i) {
    const entry = cache.get(i);
    cache.delete(i);
    entry.controller.abort();
    redraw();
    if (entry.mesh) {
      scene.remove(entry.mesh);
      entry.mesh.dispose();
    }
  }
  async function load(i) {
    const part = parts[i],
      controller = new AbortController();
    const entry = { controller };
    cache.set(i, entry);
    let mesh;
    try {
      const fileBytes = await modelBytes(base, part, controller.signal);
      if (controller.signal.aborted) return;
      mesh = new SplatMesh({ fileBytes, fileName: part.model, extSplats: true, raycastable: false });
      await mesh.initialized;
      if (controller.signal.aborted) {
        mesh.dispose();
        return;
      }
      if (mesh.numSplats !== part.splats) throw Error("จำนวนจุดคลาดเคลื่อน");
      const { rotation: r, translation, scale } = part.transform;
      mesh.position.fromArray(translation);
      mesh.quaternion
        .setFromRotationMatrix(new Matrix4().set(...r[0], 0, ...r[1], 0, ...r[2], 0, 0, 0, 0, 1))
        .multiply(new Quaternion().fromArray(part.axis));
      mesh.scale.setScalar(scale * part.units);
      mesh.visible = false;
      redraw();
      entry.mesh = mesh;
      scene.add(mesh);
    } catch (error) {
      mesh?.dispose();
      if (!controller.signal.aborted) entry.error = error.message;
      redraw();
    }
  }

  let current = [];
  function sync(t) {
    const { active, wanted, index } = plan(parts, t);
    for (const i of cache.keys()) if (!wanted.includes(i)) release(i);
    for (const i of wanted) if (!cache.has(i)) load(i);
    const waiting = active.find(([i]) => !cache.get(i).mesh);
    if (waiting) {
      const i = waiting[0],
        error = cache.get(i).error;
      status((error || "กำลังโหลด") + " · ช่วง " + (i + 1), error);
      return false;
    }
    current = active.map(([i]) => cache.get(i).mesh);
    for (const [i, entry] of cache) {
      if (!entry.mesh) continue;
      const w = active.find(([n]) => n === i)?.[1] || 0;
      entry.mesh.visible = w > 0;
      entry.mesh.opacity = w;
    }
    status("", null, index);
    return true;
  }
  function retry() {
    for (const [i, e] of cache) if (e.error) release(i);
    redraw();
  }
  window.addEventListener("pagehide", (e) => {
    if (!e.persisted) for (const i of cache.keys()) release(i);
  });
  return { sync, retry, meshes: () => current };
}
