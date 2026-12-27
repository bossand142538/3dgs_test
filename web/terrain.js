import { Vector3 } from "three";
import { SurfaceGrid, sweep } from "./ground.js";

export function terrain(up, pace, meshes, render, hint) {
  const xAxis = new Vector3()
    .crossVectors(up, Math.abs(up.x) < 0.8 ? new Vector3(1, 0, 0) : new Vector3(0, 1, 0))
    .normalize();
  const yAxis = new Vector3().crossVectors(up, xAxis);
  const unit = pace / 8;
  const maps = new WeakMap();
  let eye = 0,
    feet = null,
    velocity = 0,
    pending = false;
  const building = new Set();
  function build(mesh) {
    const grid = new SurfaceGrid(),
      p = new Vector3();
    mesh.updateMatrixWorld(true);
    const matrix = mesh.matrixWorld.clone();
    const state = { grid, ready: false };
    maps.set(mesh, state);
    building.add(mesh);
    let i = 0;
    function batch() {
      if (maps.get(mesh) !== state) return;
      if (!mesh.parent) {
        maps.delete(mesh);
        building.delete(mesh);
        return;
      }
      try {
        const stop = Math.min(i + 18000, mesh.numSplats);
        for (; i < stop; i++) {
          const splat = mesh.splats.getSplat(i);
          if (splat.opacity < 0.28) continue;
          p.copy(splat.center).applyMatrix4(matrix).divideScalar(unit);
          if (Number.isFinite(p.lengthSq())) grid.add(p.dot(xAxis), p.dot(yAxis), p.dot(up));
        }
        if (i < mesh.numSplats) {
          requestAnimationFrame(batch);
          return;
        }
        state.ready = true;
      } catch (error) {
        state.failed = true;
        console.warn(error);
      }
      building.delete(mesh);
      render();
    }
    requestAnimationFrame(batch);
    return state;
  }
  function ensure(position) {
    const sources = meshes();
    if (!sources.length) return null;
    const states = sources.map((mesh) => maps.get(mesh) || build(mesh));
    if (states.some((s) => !s.ready)) {
      pending = true;
      hint(
        states.some((s) => s.failed)
          ? "อ่านพื้นไม่ได้ ลองใช้ Free Walk"
          : "กำลังคำนวณพื้นและสิ่งกีดขวาง…",
      );
      return null;
    }
    const grids = states.map((s) => s.grid);
    if (pending) {
      hint("");
      pending = false;
    }
    if (!feet) {
      const x = position.dot(xAxis) / unit,
        y = position.dot(yAxis) / unit,
        z = position.dot(up) / unit;
      // Estimate height from the floor below the current eye. The reconstruction
      // has no guaranteed metric scale; pace is the recorded travel speed.
      const h = grids.map((g) => g.floor(x, y, z - 10, 6, 4)).find((v) => v != null);
      if (h == null) {
        hint("ไม่พบพื้น ลองเลือกมุมกล้องอื่นหรือใช้ Free Walk");
        return null;
      }
      eye = z - h;
      feet = { x, y, h };
      hint("");
    }
    return grids;
  }
  return {
    reset() {
      feet = null;
      velocity = 0;
      pending = false;
      for (const mesh of building) maps.delete(mesh);
      building.clear();
    },
    move(position, delta) {
      const grids = ensure(position);
      if (!grids) return;
      feet = sweep(grids, feet, delta.dot(xAxis) / unit, delta.dot(yAxis) / unit, eye);
      position.addScaledVector(xAxis, feet.x * unit - position.dot(xAxis));
      position.addScaledVector(yAxis, feet.y * unit - position.dot(yAxis));
      hint(feet.reason);
    },
    tick(position, dt) {
      if (!ensure(position)) return;
      const remaining = (feet.h + eye) * unit - position.dot(up);
      if (Math.abs(remaining) < unit * 0.001) {
        velocity = 0;
        return;
      }
      velocity = remaining < 0 ? Math.min(velocity, 0) - 7 * pace * dt : pace * 1.4;
      const step = Math.sign(remaining) * Math.min(Math.abs(remaining), Math.abs(velocity) * dt);
      position.addScaledVector(up, step);
      render();
    },
  };
}
