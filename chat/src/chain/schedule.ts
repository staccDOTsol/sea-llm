import { blockRows, DIM, FFN, LANES, LAYERS, parallel, stride, total, type Header } from "./layout.ts";

/** The program's matrix phases. Their lanes run as parallel transactions;
 * everything between two matrix waves is a strict dependency chain. */
export const matrix = (phase: number) => [3, 6, 8, 10, 13].includes(phase);

const enter = (h: Header, phase: number): Header => ({ ...h, phase, cursor: 0, epoch: h.epoch + 1, phaseEpoch: h.epoch + 1 });
const bump = (h: Header, cursor: number): Header => ({ ...h, cursor, epoch: h.epoch + 1 });

/** Header after the one step a driver performs at `h`: an `advance` for a
 * sequential phase, or a complete wave plus `merge` for a parallel phase.
 * Mirrors inference/program/src/lib.rs (`advance`, `merge`, `phase`, `bump`).
 * Every instruction still carries its expected epoch, so a wrong prediction
 * fails on-chain instead of changing state. */
export function afterStep(h: Header): Header {
  switch (h.phase) {
    case 1:
      return enter(h, 2);
    case 2:
    case 7:
    case 12:
      return h.cursor === DIM / 1024 ? enter(h, h.phase + 1) : bump(h, h.cursor + 1);
    case 4:
      return h.cursor === 6 ? enter(h, 5) : bump(h, h.cursor + 1);
    case 15:
    case 16: {
      const n = h.phase === 15 ? DIM : FFN;
      return h.cursor + 1024 === n ? enter(h, h.phase === 15 ? 6 : 10) : bump(h, h.cursor + 1024);
    }
    case 11:
      return h.layer + 1 < LAYERS ? enter({ ...h, layer: h.layer + 1 }, 2) : enter(h, h.emit === 1 ? 12 : 0);
  }
  if (!parallel(h.phase)) throw new Error(`Phase ${h.phase} has no driver step`);
  const cursor = h.cursor + Math.min(LANES * stride(h.phase), total(h) - h.cursor);
  if (cursor < total(h)) return bump(h, cursor);
  return enter(h, h.phase === 5 ? 15 : h.phase === 9 ? 16 : h.phase + 1);
}

/** Header after one v2 block merge consuming `blocks` blocks of a matrix phase. */
export function afterBlockMerge(h: Header, blocks: number): Header {
  const cursor = Math.min(total(h), h.cursor + blocks * blockRows(h.phase));
  return cursor < total(h) ? bump(h, cursor) : enter(h, h.phase + 1);
}
