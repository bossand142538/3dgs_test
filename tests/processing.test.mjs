import test from "node:test";
import assert from "node:assert/strict";
import { captureBreakdown, elapsedText, measuredStages, stageLabel } from "../web/processing.js";

test("elapsed durations carry correctly across a minute and an hour", () => {
  assert.equal(elapsedText(0), "0 วิ");
  assert.equal(elapsedText(0.002), "<0.01 วิ");
  assert.equal(elapsedText(1.459), "1.46 วิ");
  assert.equal(elapsedText(59.998), "1 นาที");
  assert.equal(elapsedText(3599.6), "1 ชม.");
  assert.equal(elapsedText(3671.3), "1 ชม. 1 นาที 11 วิ");
  assert.equal(elapsedText(null), "");
  assert.equal(elapsedText(-1), "");
});

test("camera timestamps, projected images and evaluated images remain separate", () => {
  const counts = { sampledCaptures: 104, registeredCaptures: 104, totalViews: 1040, scoredViews: 24 };
  assert.deepEqual(captureBreakdown({ counts }, "x4"), [
    ["จัดตำแหน่งกล้องได้", "104 / 104 จังหวะ"],
    ["ภาพจากกล้องเสมือน", "1,040 ภาพ"],
    ["ภาพที่วัดคุณภาพหลังเทรน", "24 ภาพ"],
  ]);
  assert.deepEqual(captureBreakdown({ counts: { sampledCaptures: 19 } }), [["คัดมาจากวิดีโอ", "19 เฟรม"]]);
  assert.deepEqual(captureBreakdown({}), []);
});

test("measured stages preserve zero and reject invalid data", () => {
  const setup = { id: "setup", seconds: 0 };
  const bad = [{seconds: 1}, {id: "bad", seconds: -1}, {id: "bad", seconds: NaN}, null];
  assert.deepEqual(measuredStages([setup, ...bad]), [setup]);
  assert.match(stageLabel("load"), /ภาพฝึก/);
  assert.match(stageLabel("map"), /SfM/);
  assert.equal(stageLabel("future_stage"), "future stage");
});
