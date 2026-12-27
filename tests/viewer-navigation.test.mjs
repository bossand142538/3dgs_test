import assert from "node:assert/strict";
import test from "node:test";
import { SurfaceGrid, sweep } from "../web/ground.js";
import { nearestTime } from "../web/path-position.js";

const origin = { x: 0, y: 0, h: 0 };
function floor(left, right, height = 0) {
  const grid = new SurfaceGrid();
  for (let x = left; x <= right; x++) for (let y = -4; y <= 4; y++) grid.add(x, y, height);
  return grid;
}

test("manual walk projects to the nearby section without jumping across a crossing", () => {
  const path = [
    [0, -5, 0, 0],
    [10, 5, 0, 0],
    [20, 0, 0, -5],
    [30, 0, 0, 5],
  ];
  assert.equal(nearestTime(path, [0, 0, 0], 4, 1), 5);
  assert.equal(nearestTime(path, [0, 0, 0], 24, 1), 25);
  assert.equal(nearestTime(path, [-4, 0, 0], 3, 1), 1);
});

test("realistic walking carries floor level across adjacent section grids in both directions", () => {
  const grids = [floor(-4, 4), floor(5, 12, 1)];
  const end = sweep(grids, origin, 10, 0, 10);
  assert.deepEqual(end, { x: 10, y: 0, h: 1, reason: "" });
  assert.deepEqual(sweep(grids, end, -10, 0, 10), { ...origin, reason: "" });
});

test("a fast wheel step cannot skip a vertical obstacle", () => {
  const grid = floor(-4, 12);
  for (let z = 2; z <= 10; z++) grid.add(4, 0, z);
  const stopped = sweep([grid], origin, 10, 0, 10);
  assert.ok(stopped.x > 0 && stopped.x < 4);
  assert.equal(stopped.reason, "พบสิ่งกีดขวาง");
});

test("isolated points do not create a floor or prevent walking", () => {
  const grid = floor(-4, 3);
  grid.add(2, 0, 8);
  for (let i = 0; i < 20; i++) grid.add(8, 0, 0);
  const stopped = sweep([grid], origin, 10, 0, 10);
  assert.ok(stopped.x >= 3 && stopped.x < 8);
  assert.equal(stopped.reason, "ไม่พบพื้นข้างหน้า");
});
