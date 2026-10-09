import { AccountRole, address, type Instruction, type KeyPairSigner } from "@solana/kit";
import { descriptor, DIM, FFN, KV_DIM, tensorFor, type Header, type Shard } from "./layout.ts";
import type { Deployment, SessionKeys, Work } from "./transport.ts";

/** Batched prompt processing: see inference/program/src/batch.rs. */
export const BATCH_MAX = 32,
  BATCH_BLOCKS = 48,
  BATCH_PHASE = 30,
  POS_SIZE = 315_648,
  BB_SIZE = 65_664;
export const STEP = { NORM: 1, ROPE: 2, ATTN: 3, FFN: 4, ACT: 5, FINAL: 6 } as const;
export const batchBlockRows = (phase: number) => (phase === 8 ? 512 : phase === 10 ? 128 : 256);
export const phaseRows = (phase: number) => (phase === 3 ? DIM + 2 * KV_DIM : phase === 8 ? 2 * FFN : DIM);
export const blocksFor = (phase: number) => Math.ceil(phaseRows(phase) / batchBlockRows(phase));
/** Matrix phase whose blocks a per-position step reads, and the step before that phase. */
export const TILE_BEFORE: Record<number, number> = { 3: STEP.NORM, 6: STEP.ATTN, 8: STEP.FFN, 10: STEP.ACT };
// Upper estimates (about 12.7 units per int4 multiply-add, measured) that
// keep every transaction well inside one 151 ms slot.
const TX_UNITS = 12_000_000, ATTENTION_TASK_UNITS = 1_000_000, ATTENTION_BASE_UNITS = 2_000_000;

export type PositionTag = { layer: number; step: number; heads: number };
export type BatchKeys = { positions: string[]; blocks: string[] };

const ro = (key: string) => ({ address: address(key), role: AccountRole.READONLY });
const rw = (key: string) => ({ address: address(key), role: AccountRole.WRITABLE });
const signer = (key: KeyPairSigner) => ({ address: key.address, role: AccountRole.READONLY_SIGNER, signer: key });
const bytes = (...parts: [number, 1 | 2 | 4][]) => {
  const out = new Uint8Array(parts.reduce((n, [, size]) => n + size, 0)), view = new DataView(out.buffer);
  let o = 0;
  for (const [value, size] of parts) {
    if (size === 1) view.setUint8(o, value); else if (size === 2) view.setUint16(o, value, true); else view.setUint32(o, value, true);
    o += size;
  }
  return out;
};
const normDescriptor = (shards: Shard[], layer: number) => descriptor(shards, [3 + layer * 8, 0])!;

export function batchStart(h: Header, session: SessionKeys, deployment: Deployment, tokens: number[], emit: boolean): Instruction {
  return {
    programAddress: address(deployment.program),
    accounts: [rw(session.state), signer(session.authority)],
    data: bytes([22, 1], [h.epoch, 4], [Number(emit), 1], [tokens.length, 1], ...tokens.map(t => [t, 4] as [number, 4])),
  };
}

/** One per-position step. `tokens[j]` is the position's token (fresh norm only). */
export function batchStep(h: Header, session: SessionKeys & BatchKeys, deployment: Deployment, j: number, target: number,
  layer: number, token: number, heads: [number, number] = [0, 0]): Work {
  const { shards } = deployment;
  const state = [ro(session.state), signer(session.authority), ro(deployment.registry), rw(session.positions[j])];
  const block = (phase: number) => session.blocks.slice(0, blocksFor(phase)).map(ro);
  let extra: ReturnType<typeof ro>[] = [], a = 0, b = 0, units = 8_000_000;
  if (target === STEP.NORM && layer === 0) {
    a = descriptor(shards, tensorFor({ ...h, phase: 1, token }))!; b = normDescriptor(shards, 0);
    extra = [ro(shards[a].address), ro(shards[b].address)];
  } else if (target === STEP.NORM) {
    a = normDescriptor(shards, layer); extra = [ro(shards[a].address), ...block(10)];
  } else if (target === STEP.FINAL) extra = block(10);
  else if (target === STEP.ROPE) { a = normDescriptor(shards, layer); extra = [ro(shards[a].address), ...block(3)]; units = 12_000_000; }
  else if (target === STEP.ATTN) {
    extra = session.positions.slice(0, j).map(ro);
    // Per-head work plus a fixed per-transaction cost; without the fixed part a
    // short trailing head group (e.g. heads 27..32 at position 15) ran out.
    units = Math.ceil(((heads[1] - heads[0]) * Math.ceil((h.batchBase! + j + 1) / 16) * ATTENTION_TASK_UNITS + ATTENTION_BASE_UNITS) * 1.5);
  } else if (target === STEP.FFN) { a = normDescriptor(shards, layer); extra = [ro(shards[a].address), ...block(6)]; }
  else if (target === STEP.ACT) { extra = block(8); units = 32_000_000; }
  return {
    payer: session.slicePayers![(j * 8 + heads[0]) % 256], lane: j % 16, computeUnitLimit: units,
    instruction: {
      programAddress: address(deployment.program), accounts: [...state, ...extra],
      data: bytes([23, 1], [h.batchId!, 4], [target, 1], [j, 1], [heads[0], 1], [heads[1], 1], [a, 2], [b, 2]),
    },
  };
}

/** Attention head groups for position j that fit one transaction, excluding heads already done. */
export function headGroups(pos: number, done: number): [number, number][] {
  const perTx = Math.max(1, Math.floor(TX_UNITS / (Math.ceil((pos + 1) / 16) * ATTENTION_TASK_UNITS * 1.3)));
  const groups: [number, number][] = [];
  for (let h = 0; h < 32;) {
    if (done & (1 << h)) { h++; continue; }
    let end = h;
    while (end < 32 && end - h < perTx && !(done & (1 << end))) end++;
    groups.push([h, end]); h = end;
  }
  return groups;
}

/** Every sub-tile of a matrix phase: in-shard row ranges sized for one slot. */
export function batchTiles(h: Header, session: SessionKeys & BatchKeys, deployment: Deployment, layer: number, phase: number, n: number): Work[] {
  const rows = batchBlockRows(phase), total = phaseRows(phase), cols = phase === 10 ? FFN : DIM;
  const perTx = Math.max(1, Math.min(rows, Math.floor(TX_UNITS / (cols * n * 13))));
  const byBlock: Work[][] = [];
  for (let block = 0; block * rows < total; block++) {
    const end = Math.min(total, (block + 1) * rows), tiles: Work[] = [];
    byBlock.push(tiles);
    for (let row = block * rows; row < end;) {
      const tuple = tensorFor({ ...h, phase, layer }, row)!, d = descriptor(deployment.shards, tuple)!;
      const shard = deployment.shards[d];
      const stop = Math.min(end, row + perTx, row + shard.rowStart + shard.rows - tuple[1]);
      tiles.push({
        payer: session.slicePayers![0], lane: block % 16, computeUnitLimit: Math.ceil((stop - row) * cols * n * 17),
        instruction: {
          programAddress: address(deployment.program),
          accounts: [ro(session.state), signer(session.authority), ro(deployment.registry), rw(session.blocks[block]),
            ro(shard.address), ...session.positions.slice(0, n).map(ro)],
          data: bytes([24, 1], [h.batchId!, 4], [layer, 1], [phase, 1], [d, 2], [block, 2], [row - block * rows, 2], [stop - block * rows, 2]),
        },
      });
      row = stop;
    }
  }
  // Tiles of one block write the same account and run one at a time. Order
  // round-robin across blocks so any window of in-flight work spans them all.
  const result: Work[] = [];
  for (let i = 0; byBlock.some(tiles => i < tiles.length); i++)
    for (const tiles of byBlock) if (i < tiles.length) result.push({ ...tiles[i], payer: session.slicePayers![result.length % 256] });
  return result;
}

export function batchFinish(h: Header, session: SessionKeys & BatchKeys, deployment: Deployment, n: number): Instruction {
  return {
    programAddress: address(deployment.program),
    accounts: [rw(session.state), signer(session.authority), ro(deployment.registry), ...session.positions.slice(0, n).map(ro)],
    data: bytes([25, 1], [h.batchId!, 4]),
  };
}

/** Parses a position account header (first 64 bytes) for batch `id`. */
export function positionTag(data: Uint8Array, id: number): PositionTag | undefined {
  const view = new DataView(data.buffer, data.byteOffset, data.byteLength);
  if (view.getUint32(44, true) !== id) return undefined;
  return { layer: view.getUint32(48, true), step: view.getUint32(52, true), heads: view.getUint32(56, true) };
}
/** True when a batch block holds all rows of `phase` at `layer` for batch `id`. */
export function blockComplete(data: Uint8Array, id: number, layer: number, phase: number, block: number): boolean {
  const view = new DataView(data.buffer, data.byteOffset, data.byteLength);
  if (view.getUint32(44, true) !== id || view.getUint32(48, true) !== layer || view.getUint32(52, true) !== phase) return false;
  const len = Math.min(batchBlockRows(phase), phaseRows(phase) - block * batchBlockRows(phase));
  for (let r = 0; r < len; r++) if (!(data[64 + (r >> 3)] & (1 << (r & 7)))) return false;
  return true;
}
