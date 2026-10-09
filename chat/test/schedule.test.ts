import { strict as assert } from "node:assert";
import { test } from "node:test";
import { afterStep, matrix } from "../src/chain/schedule.ts";
import type { Header } from "../src/chain/layout.ts";

const start: Header = { phase: 1, layer: 0, position: 0, cursor: 0, epoch: 1, token: 151644, count: 1, emit: 0 };
const key = (h: Header) => `${h.phase}/${h.layer}/${h.cursor}/${h.epoch}`;

test("first-layer steps match the epochs observed on the custom chain", () => {
  // Wave log from the 2026-10-09 run (phase, epoch, cursor), one entry per step.
  const observed = [[1, 1, 0], [2, 2, 0], [2, 3, 1], [2, 4, 2], [2, 5, 3], [2, 6, 4], [3, 7, 0], [3, 8, 2048],
    [3, 9, 4096], [4, 10, 0], [4, 11, 1], [4, 12, 2], [4, 13, 3], [4, 14, 4], [4, 15, 5], [4, 16, 6], [5, 17, 0],
    [5, 18, 16], [15, 19, 0], [15, 20, 1024], [15, 21, 2048]];
  let h = start;
  for (const [phase, epoch, cursor] of observed) {
    assert.deepEqual([h.phase, h.epoch, h.cursor], [phase, epoch, cursor]);
    h = afterStep(h);
  }
});

test("prediction reaches the observed layer-20 header", () => {
  let h = start;
  while (!(h.layer === 20 && h.phase === 8 && h.cursor === 8192)) h = afterStep(h);
  assert.equal(h.epoch, 1254);
});

test("a non-emitting token ends idle and an emitting token ends at the vocabulary", () => {
  for (const emit of [0, 1]) {
    let h: Header = { ...start, emit }, steps = 0;
    const seen = new Set<string>();
    while (h.phase !== 0 && h.phase !== 14) {
      assert(!seen.has(key(h)), "schedule must never revisit a header"); seen.add(key(h));
      h = afterStep(h); steps++;
    }
    assert.equal(h.phase, emit ? 14 : 0);
    assert.equal(h.layer, 35);
    // 1 embed + 36 layers x 61 steps (+ final norm and 75 vocabulary waves).
    assert.equal(steps, 1 + 36 * 61 + (emit ? 5 + 75 : 0));
  }
});

test("only the five weight-matrix phases are matrix waves", () => {
  assert.deepEqual([...Array(17).keys()].filter(matrix), [3, 6, 8, 10, 13]);
});
