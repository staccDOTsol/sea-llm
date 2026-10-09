import {
  AccountRole,
  address,
  generateKeyPairSigner,
  getAddressDecoder,
  type KeyPairSigner,
  type Instruction,
} from "@solana/kit";
import {
  getCreateAccountInstruction,
  getTransferSolInstruction,
} from "@solana-program/system";
import {
  BLOCKS,
  BLOCK_SIZE,
  blockRows,
  header,
  LANES,
  LANE_SIZE,
  MAX_SEQ,
  parallel,
  STATE_SIZE,
  total,
  type Header,
} from "./layout.ts";
import { afterBlockMerge, afterStep, matrix } from "./schedule.ts";
import {
  BATCH_BLOCKS,
  BATCH_MAX,
  BATCH_PHASE,
  BB_SIZE,
  batchFinish,
  batchStart,
  batchStep,
  batchTiles,
  blockComplete,
  blocksFor,
  headGroups,
  POS_SIZE,
  positionTag,
  STEP,
  type PositionTag,
} from "./batch.ts";
import {
  blockMergeFor,
  blockWorkFor,
  mergeFor,
  interleaveSlices,
  collectSlicesFor,
  sendConfirmed,
  Transport,
  DeliveryUnresolvedError,
  workFor,
  type Deployment,
  type SessionKeys,
  type Work,
} from "./transport.ts";
import { executeWave } from "./wave.ts";
import { TESTNET_GENESIS } from "./network.ts";

const signing = (key: KeyPairSigner, writable = false) => ({
  address: key.address,
  role: writable ? AccountRole.WRITABLE_SIGNER : AccountRole.READONLY_SIGNER,
  signer: key,
});
export type Wallet = {
  authority: KeyPairSigner;
  state: KeyPairSigner;
  workers: KeyPairSigner[];
  payers: KeyPairSigner[];
  sliceWorkers?: KeyPairSigner[];
  slicePayers?: KeyPairSigner[];
  blockWorkers?: KeyPairSigner[];
  /** Batched prompt processing: 32 position accounts and 48 batch blocks. */
  positions?: KeyPairSigner[];
  batchBlocks?: KeyPairSigner[];
};
export async function createWallet(): Promise<Wallet> {
  const keys = await Promise.all(
    Array.from({ length: LANES * 2 + 2 }, () => generateKeyPairSigner()),
  );
  return {
    authority: keys[0],
    state: keys[1],
    workers: keys.slice(2, 2 + LANES),
    payers: keys.slice(2 + LANES),
  };
}
export type EngineOptions = {
  /** Pack dependent steps into single transactions. Requires a chain without
   * the 1.4M compute-unit transaction cap and with 4 KiB v1 transactions. */
  packed?: boolean;
};
const STEP_UNITS = 1_400_000, V1_TRANSACTION_BYTES = 4096;
// A v1 transaction carries at most 64 account addresses, program ids
// included; a block merge also lists state, authority and registry.
const TRANSACTION_ACCOUNTS = 64, BLOCKS_PER_MERGE = 60;
// Batch transactions outstanding at once (about two per banking worker).
const BATCH_IN_FLIGHT = 128;
// A transaction must finish well inside one 151 ms slot or the leader retries
// it in the next slot. Upper estimates per chain instruction, from measured
// costs (about 220-280M units/s on the custom validator).
const CHAIN_UNITS = 24_000_000;
type Step = { instruction: Instruction; units: number };
const stepUnits = (op: number, phase: number) =>
  op === 4 ? (phase === 5 ? 1_000_000 : 500_000) : op === 5 ? (phase === 5 ? 850_000 : 150_000) : op === 13 ? 2_000_000 : 1_100_000;
export class Engine {
  readonly session: SessionKeys;
  private slot = 0n;
  constructor(
    readonly transport: Transport,
    readonly deployment: Deployment,
    readonly wallet: Wallet,
    readonly receipt: (signature: string, lane?: number) => void = () => {},
    readonly options: EngineOptions = {},
  ) {
    if (deployment.genesis !== transport.expectedGenesis)
      throw new Error("Deployment genesis does not match the configured chain");
    this.session = {
      authority: wallet.authority,
      state: wallet.state.address,
      workers: wallet.workers.map((w) => w.address),
      payers: wallet.payers,
      sliceWorkers: wallet.sliceWorkers?.map(worker => worker.address),
      slicePayers: wallet.slicePayers,
      blockWorkers: wallet.blockWorkers?.map(worker => worker.address),
    };
  }
  private async submit(work: Work, signal?: AbortSignal) {
    const control = work.lane === undefined || work.instruction.programAddress === "11111111111111111111111111111111" ||
      [6, 9, 10].includes(work.instruction.data?.[0] ?? -1);
    for (let attempt = 0; ; attempt++) {
      signal?.throwIfAborted();
      try {
        const slot = await sendConfirmed(this.transport, work, signal, (s) =>
          this.receipt(s, work.lane), control || attempt > 0,
        );
        if (slot > this.slot) this.slot = slot;
        return;
      } catch (error) {
        // Only row tiles are idempotent within a fixed epoch. Never blindly
        // re-sign account creation, transfers, token starts or state advances.
        if (!(error instanceof DeliveryUnresolvedError) || ![4, 8, 9, 12, 24].includes(work.instruction.data?.[0] ?? -1) || attempt >= 2) throw error;
      }
    }
  }
  async read(): Promise<Header> {
    const result = await this.transport.rpc
      .getAccountInfo(this.wallet.state.address, {
        encoding: "base64",
        dataSlice: { offset: 0, length: 144 },
        commitment: this.transport.commitment,
        minContextSlot: this.slot,
      })
      .send();
    if (!result.value || result.value.owner !== this.deployment.program)
      throw new Error("Session is not initialized for this program");
    const bytes = Uint8Array.from(atob(result.value.data[0]), (c) =>
      c.charCodeAt(0),
    );
    const decoder = getAddressDecoder();
    if (
      decoder.decode(bytes.slice(8, 40)) !== this.wallet.authority.address ||
      decoder.decode(bytes.slice(40, 72)) !== this.deployment.registry
    )
      throw new Error("Session authority/model mismatch");
    this.slot = result.context.slot;
    return header(bytes);
  }
  async setup(signal?: AbortSignal) {
    await this.transport.checkNetwork();
    const rpc = this.transport.rpc,
      authority = this.wallet.authority,
      programAddress = address(this.deployment.program);
    const [stateRent, laneRent] = await Promise.all([
      rpc.getMinimumBalanceForRentExemption(BigInt(STATE_SIZE)).send(),
      rpc.getMinimumBalanceForRentExemption(BigInt(LANE_SIZE)).send(),
    ]);
    const stateAccount = await rpc
      .getAccountInfo(this.wallet.state.address, {
        encoding: "base64",
        dataSlice: { offset: 0, length: 0 },
      })
      .send();
    if (!stateAccount.value) {
      const needed = stateRent + laneRent * BigInt(LANES) + 35_000_000_000n;
      if ((await rpc.getBalance(authority.address).send()).value < needed)
        throw new Error(
          `Fund this session authority with at least ${(Number(needed) / 1e9).toFixed(3)} ${this.transport.expectedGenesis === TESTNET_GENESIS ? "test" : "chain-native"} SOL: ${authority.address}`,
        );
      const instructions: Instruction[] = [
        getCreateAccountInstruction({
          payer: authority,
          newAccount: this.wallet.state,
          lamports: stateRent,
          space: BigInt(STATE_SIZE),
          programAddress,
        }),
        {
          programAddress,
          accounts: [
            signing(this.wallet.state, true),
            signing(authority),
            {
              address: address(this.deployment.registry),
              role: AccountRole.READONLY,
            },
          ],
          data: Uint8Array.of(0),
        },
      ];
      const signed = await this.transport.sign(
        { payer: authority, instruction: instructions[0] },
        instructions,
      );
      await this.transport.submit(signed, true);
      // Account creation and initialization are atomic. Resolve the signed
      // transaction before continuing; never create a replacement session key.
      await this.confirmExisting(signed, signal);
    }
    await this.read();
    const existingAccounts = await rpc.getMultipleAccounts([
      ...this.wallet.workers.map(worker => worker.address),
      ...this.wallet.payers.map(payer => payer.address),
    ], { encoding: "base64", dataSlice: { offset: 0, length: 64 }, commitment: "confirmed", minContextSlot: this.slot }).send();
    const setupBatches: Instruction[][] = Array.from({ length: 4 }, () => []);
    for (let i = 0; i < LANES; i++) {
      signal?.throwIfAborted();
      const worker = this.wallet.workers[i],
        payer = this.wallet.payers[i];
      const existing = existingAccounts.value[i], batch = setupBatches[Math.floor(i / 4)];
      if (!existing) {
        const instructions: Instruction[] = [
          getCreateAccountInstruction({
            payer: authority,
            newAccount: worker,
            lamports: laneRent,
            space: BigInt(LANE_SIZE),
            programAddress,
          }),
          {
            programAddress,
            accounts: [
              signing(worker, true),
              {
                address: this.wallet.state.address,
                role: AccountRole.READONLY,
              },
              signing(authority),
            ],
            data: Uint8Array.of(1, i),
          },
        ];
        batch.push(...instructions);
      } else {
        const bytes = Uint8Array.from(atob(existing.data[0]), (c) =>
          c.charCodeAt(0),
        );
        if (
          existing.owner !== programAddress ||
          new TextDecoder().decode(bytes.slice(0, 8)) !== "SEALANE2" ||
          getAddressDecoder().decode(bytes.slice(8, 40)) !==
            this.wallet.state.address ||
          new DataView(bytes.buffer).getUint32(40, true) !== i
        )
          throw new Error("Worker/session binding mismatch");
      }
      const balance = existingAccounts.value[LANES + i]?.lamports ?? 0n;
      if (balance < 2_000_000_000n)
        batch.push(getTransferSolInstruction({
              source: authority,
              destination: payer.address,
              amount: 2_000_000_000n - balance,
            }));
    }
    // All worker addresses, bindings and funding amounts are known now.
    // Four lanes fit in one atomic transaction; settle every group before
    // beginning inference or allowing a paused setup to resume.
    const settled = await Promise.allSettled(setupBatches.filter(batch => batch.length).map(async batch => {
      signal?.throwIfAborted();
      const signed = await this.transport.sign({ payer: authority, instruction: batch[0] }, batch);
      try { await this.transport.submit(signed, true); } catch { /* Resolve uncertain delivery by signature. */ }
      await this.confirmExisting(signed, signal);
    }));
    const failed = settled.find(result => result.status === "rejected");
    if (failed?.status === "rejected") throw failed.reason;
    if (this.wallet.sliceWorkers) await this.setupSlices(laneRent, signal);
    if (this.wallet.blockWorkers) await this.setupBlocks(signal);
    if (this.wallet.positions) {
      await this.setupBound(this.wallet.positions, BATCH_MAX, POS_SIZE, 20, "SEAPOS01", 2, signal);
      await this.setupBound(this.wallet.batchBlocks!, BATCH_BLOCKS, BB_SIZE, 21, "SEABB001", 4, signal);
    }
  }
  /** Creates and binds `count` session accounts of one kind (index in one byte). */
  private async setupBound(keys: KeyPairSigner[], count: number, size: number, op: number, magic: string, perTx: number, signal?: AbortSignal) {
    if (keys.length !== count) throw new Error(`Expected ${count} ${magic} accounts`);
    const authority = this.wallet.authority, programAddress = address(this.deployment.program);
    const rent = await this.transport.rpc.getMinimumBalanceForRentExemption(BigInt(size)).send();
    const existing = (await this.transport.rpc.getMultipleAccounts(keys.map(key => key.address), {
      encoding: "base64", dataSlice: { offset: 0, length: 44 }, commitment: "confirmed", minContextSlot: this.slot,
    }).send()).value;
    const batches: Instruction[][] = [];
    keys.forEach((key, i) => {
      const account = existing[i];
      if (account) {
        const bytes = Uint8Array.from(atob(account.data[0]), c => c.charCodeAt(0));
        if (account.owner !== this.deployment.program || new TextDecoder().decode(bytes.slice(0, 8)) !== magic ||
          getAddressDecoder().decode(bytes.slice(8, 40)) !== this.wallet.state.address || new DataView(bytes.buffer).getUint32(40, true) !== i)
          throw new Error(`${magic} account/session binding mismatch`);
        return;
      }
      if (!batches.length || batches.at(-1)!.length >= perTx * 2) batches.push([]);
      batches.at(-1)!.push(getCreateAccountInstruction({ payer: authority, newAccount: key, lamports: rent, space: BigInt(size), programAddress }), {
        programAddress, data: Uint8Array.of(op, i),
        accounts: [signing(key, true), { address: this.wallet.state.address, role: AccountRole.READONLY }, signing(authority)],
      });
    });
    const results = await Promise.allSettled(batches.map(async batch => {
      signal?.throwIfAborted();
      const signed = await this.transport.sign({ payer: authority, instruction: batch[0] }, batch);
      try { await this.transport.submit(signed, true); } catch { /* Resolve by signature before resuming setup. */ }
      await this.confirmExisting(signed, signal);
    }));
    const failed = results.find(result => result.status === "rejected");
    if (failed?.status === "rejected") throw failed.reason;
  }
  get batching() {
    return !!this.wallet.positions && !!this.wallet.batchBlocks;
  }
  /** Runs `tokens` (positions countBefore..) through every layer as one batch,
   * then the LM head when `emit`. Resumes a batch already in progress. */
  async batch(tokens: number[], emit: boolean, countBefore: number, signal?: AbortSignal, onProgress?: (h: Header) => void): Promise<Header> {
    const n = tokens.length;
    if (!this.batching || n < 1 || n > BATCH_MAX) throw new Error("Batch processing is not available for this turn");
    let h = await this.read();
    if (h.phase !== BATCH_PHASE) {
      if (h.count === countBefore + n) return this.drive(signal, onProgress);
      if (h.count !== countBefore || ![0, 14].includes(h.phase)) throw new Error("On-chain context differs from the saved turn");
      await this.submit({ payer: this.wallet.authority, instruction: batchStart(h, this.session, this.deployment, tokens, emit) }, signal);
      h = await this.read();
    }
    if (h.batchBase !== countBefore || h.batchN !== n) throw new Error("A different batch is running on-chain");
    await this.batchDrive(h, tokens, signal, onProgress);
    return this.drive(signal, onProgress);
  }
  private async batchDrive(h: Header, tokens: number[], signal?: AbortSignal, onProgress?: (h: Header) => void) {
    const keys = { ...this.session, positions: this.wallet.positions!.map(k => k.address), blocks: this.wallet.batchBlocks!.map(k => k.address) };
    const n = h.batchN!, id = h.batchId!, deployment = this.deployment;
    for (;;) {
      signal?.throwIfAborted();
      const started = performance.now();
      const accounts = (await this.transport.rpc.getMultipleAccounts([...keys.positions.slice(0, n), ...keys.blocks].map(key => address(key)), {
        encoding: "base64", dataSlice: { offset: 0, length: 128 }, commitment: this.transport.commitment, minContextSlot: this.slot,
      }).send()).value.map(account => account ? Uint8Array.from(atob(account.data[0]), c => c.charCodeAt(0)) : undefined);
      const tags: (PositionTag | undefined)[] = accounts.slice(0, n).map(data => data && positionTag(data, id));
      const order = (tag?: PositionTag) => (tag ? tag.layer * 8 + tag.step : -1);
      const lowest = Math.min(...tags.map(order));
      const behind = tags.flatMap((tag, j) => (order(tag) === lowest ? [j] : []));
      const layer = lowest < 0 ? 0 : Math.floor(lowest / 8), step = lowest < 0 ? 0 : lowest % 8, all = behind.length === n;
      onProgress?.({ ...h, layer, cursor: step });
      const tiles = (phase: number) => all && !Array.from({ length: blocksFor(phase) }, (_, b) => accounts[n + b])
        .every((data, b) => data && blockComplete(data, id, layer, phase, b)) ? batchTiles(h, keys, deployment, layer, phase, n) : undefined;
      const steps = (target: number, at = layer) => behind.map(j => batchStep(h, keys, deployment, j, target, at, tokens[j]));
      let work: Work[];
      if (step === STEP.FINAL) {
        // Copies every position's KV cache into the state: budget scales with n
        // (the 1.4M default fits 16 positions, not 24).
        await this.submit({ payer: this.wallet.authority, instruction: batchFinish(h, keys, deployment, n),
          computeUnitLimit: 400_000 + n * 250_000 }, signal);
        return;
      } else if (step === 0) work = steps(STEP.NORM, 0);
      else if (step === STEP.NORM) work = tiles(3) ?? steps(STEP.ROPE);
      else if (step === STEP.ROPE)
        work = behind.flatMap(j => headGroups(h.batchBase! + j, tags[j]!.heads).map(heads => batchStep(h, keys, deployment, j, STEP.ATTN, layer, 0, heads)));
      else if (step === STEP.ATTN) work = tiles(6) ?? steps(STEP.FFN);
      else if (step === STEP.FFN) work = tiles(8) ?? steps(STEP.ACT);
      else work = tiles(10) ?? (layer + 1 < 36 ? steps(STEP.NORM, layer + 1) : steps(STEP.FINAL));
      // Feed the leader gradually: a deep queue makes its scheduler rescan
      // everything every pass instead of handing out work.
      const results: PromiseSettledResult<void>[] = [];
      let next = 0;
      await Promise.all(Array.from({ length: Math.min(BATCH_IN_FLIGHT, work.length) }, async () => {
        while (next < work.length) {
          const item = work[next++];
          results.push(await this.submit(item, signal).then(value => ({ status: "fulfilled" as const, value }), reason => ({ status: "rejected" as const, reason })));
        }
      }));
      const failed = results.find(result => result.status === "rejected");
      if (failed?.status === "rejected") throw failed.reason;
      console.log(JSON.stringify({ event: "batch-stage", state: this.session.state, positions: n, layer, step,
        tiles: work[0]?.instruction.data?.[0] === 24, transactions: work.length, milliseconds: Math.round(performance.now() - started) }));
    }
  }
  private async setupBlocks(signal?: AbortSignal) {
    const workers = this.wallet.blockWorkers!, authority = this.wallet.authority;
    if (workers.length !== BLOCKS || this.wallet.slicePayers?.length !== 256) throw new Error("Incomplete block wallet");
    const rent = await this.transport.rpc.getMinimumBalanceForRentExemption(BigInt(BLOCK_SIZE)).send();
    const accounts = [];
    for (let offset = 0; offset < workers.length; offset += 64) {
      signal?.throwIfAborted();
      const result = await this.transport.rpc.getMultipleAccounts(workers.slice(offset, offset + 64).map(key => key.address), {
        encoding: "base64", dataSlice: { offset: 0, length: 44 }, commitment: "confirmed", minContextSlot: this.slot,
      }).send();
      accounts.push(...result.value);
    }
    const batches: Instruction[][] = Array.from({ length: BLOCKS / 4 }, () => []);
    for (let i = 0; i < BLOCKS; i++) {
      const existing = accounts[i];
      if (existing) {
        const bytes = Uint8Array.from(atob(existing.data[0]), c => c.charCodeAt(0));
        if (existing.owner !== this.deployment.program || new TextDecoder().decode(bytes.slice(0, 8)) !== "SEABLCK1" ||
          getAddressDecoder().decode(bytes.slice(8, 40)) !== this.wallet.state.address ||
          new DataView(bytes.buffer).getUint32(40, true) !== i)
          throw new Error("Block/session binding mismatch");
        continue;
      }
      batches[Math.floor(i / 4)].push(getCreateAccountInstruction({ payer: authority, newAccount: workers[i], lamports: rent,
        space: BigInt(BLOCK_SIZE), programAddress: address(this.deployment.program) }), {
        programAddress: address(this.deployment.program),
        accounts: [signing(workers[i], true), { address: this.wallet.state.address, role: AccountRole.READONLY }, signing(authority)],
        data: Uint8Array.of(11, i & 0xff, i >> 8),
      });
    }
    const results = await Promise.allSettled(batches.filter(batch => batch.length).map(async batch => {
      signal?.throwIfAborted();
      const signed = await this.transport.sign({ payer: authority, instruction: batch[0] }, batch);
      try { await this.transport.submit(signed, true); } catch { /* Resolve by signature before resuming setup. */ }
      await this.confirmExisting(signed, signal);
    }));
    const failed = results.find(result => result.status === "rejected");
    if (failed?.status === "rejected") throw failed.reason;
  }
  private async setupSlices(rent: bigint, signal?: AbortSignal) {
    const workers = this.wallet.sliceWorkers!, payers = this.wallet.slicePayers!, authority = this.wallet.authority;
    if (workers.length !== 256 || payers?.length !== 256) throw new Error("Incomplete independent-slice wallet");
    const keys = [...workers, ...payers].map(key => key.address), accounts = [];
    for (let offset = 0; offset < keys.length; offset += 64) {
      signal?.throwIfAborted();
      const result = await this.transport.rpc.getMultipleAccounts(keys.slice(offset, offset + 64), {
        encoding: "base64", dataSlice: { offset: 0, length: 72 }, commitment: "confirmed", minContextSlot: this.slot,
      }).send();
      accounts.push(...result.value);
    }
    const batches: Instruction[][] = Array.from({ length: 64 }, () => []);
    for (let i = 0; i < 256; i++) {
      const existing = accounts[i], batch = batches[Math.floor(i / 4)];
      if (existing) {
        const bytes = Uint8Array.from(atob(existing.data[0]), c => c.charCodeAt(0));
        if (existing.owner !== this.deployment.program || new TextDecoder().decode(bytes.slice(0, 8)) !== "SEASLCE3" ||
          getAddressDecoder().decode(bytes.slice(8, 40)) !== this.wallet.state.address ||
          new DataView(bytes.buffer).getUint32(40, true) !== Math.floor(i / 16) || new DataView(bytes.buffer).getUint32(68, true) !== i % 16)
          throw new Error("Slice/session binding mismatch");
      } else batch.push(getCreateAccountInstruction({ payer: authority, newAccount: workers[i], lamports: rent,
        space: BigInt(LANE_SIZE), programAddress: address(this.deployment.program) }), {
        programAddress: address(this.deployment.program),
        accounts: [signing(workers[i], true), { address: this.wallet.state.address, role: AccountRole.READONLY }, signing(authority)],
        data: Uint8Array.of(7, Math.floor(i / 16), i % 16),
      });
      const balance = accounts[256 + i]?.lamports ?? 0n;
      if (balance < 125_000_000n) batch.push(getTransferSolInstruction({ source: authority, destination: payers[i].address, amount: 125_000_000n - balance }));
    }
    const results = await Promise.allSettled(batches.filter(batch => batch.length).map(async batch => {
      signal?.throwIfAborted();
      const signed = await this.transport.sign({ payer: authority, instruction: batch[0] }, batch);
      try { await this.transport.submit(signed, true); } catch { /* Resolve by signature before resuming setup. */ }
      await this.confirmExisting(signed, signal);
    }));
    const failed = results.find(result => result.status === "rejected");
    if (failed?.status === "rejected") throw failed.reason;
  }
  private async confirmExisting(
    signed: Awaited<ReturnType<Transport["sign"]>>,
    signal?: AbortSignal,
  ) {
    for (let i = 0; i < 100; i++) {
      signal?.throwIfAborted();
      const status = await this.transport.status(signed.signature, false);
      if (status?.err)
        throw new Error(`Setup transaction failed: ${signed.signature}`);
      if (
        status?.confirmationStatus === "confirmed" ||
        status?.confirmationStatus === "finalized"
      ) {
        this.slot = status.slot > this.slot ? status.slot : this.slot;
        this.receipt(signed.signature);
        return;
      }
      if (
        (await this.transport.height()) > signed.lastValidBlockHeight
      )
        throw new Error(
          `Setup transaction expired/unresolved: ${signed.signature}`,
        );
      await new Promise((r) => setTimeout(r, 1000));
    }
    throw new Error(`Setup confirmation timed out: ${signed.signature}`);
  }
  async drive(
    signal?: AbortSignal,
    onProgress?: (h: Header) => void,
  ): Promise<Header> {
    if (this.options.packed) return this.drivePacked(signal, onProgress);
    for (;;) {
      signal?.throwIfAborted();
      const h = await this.read();
      onProgress?.(h);
      if (h.phase === 0 || h.phase === 14) return h;
      const work = workFor(h, this.session, this.deployment, this.transport.expectedGenesis);
      // Each lane progresses independently. Only complete 128-row results
      // cross the session barrier; unfinished/replayed work cannot merge.
      const started = performance.now(), slices = interleaveSlices(work);
      const collectors = collectSlicesFor(h, this.session, this.deployment);
      await executeWave(slices, collectors, item => this.submit(item, signal));
      if (parallel(h.phase))
        await this.submit(mergeFor(h, this.session, this.deployment), signal);
      console.log(JSON.stringify({ event: "inference-wave", state: this.session.state, phase: h.phase,
        layer: h.layer, epoch: h.epoch, cursor: h.cursor, transactions: slices.length + collectors.length + Number(parallel(h.phase)),
        milliseconds: Math.round(performance.now() - started) }));
    }
  }
  // Each lane computes all of its matrix rows in one transaction. Everything
  // from that wave's merge to the next matrix wave is a strict dependency
  // chain, so it runs in order inside one transaction instead of one slot per
  // step. The program's per-instruction epoch checks are unchanged.
  private async drivePacked(signal?: AbortSignal, onProgress?: (h: Header) => void): Promise<Header> {
    const lanes: SessionKeys = { ...this.session, sliceWorkers: undefined, slicePayers: undefined };
    for (;;) {
      signal?.throwIfAborted();
      const h = await this.read();
      onProgress?.(h);
      if (h.phase === 0 || h.phase === 14) return h;
      const started = performance.now();
      let transactions = 0;
      if (matrix(h.phase)) {
        const work = this.blocks(h) ? blockWorkFor(h, this.session, this.deployment)
          : workFor(h, lanes, this.deployment, this.transport.expectedGenesis).map(item => ({
            ...item, batch: item.parts, computeUnitLimit: STEP_UNITS * (item.parts?.length ?? 1),
          }));
        // Settle every lane before failing so no write races a resumed wave.
        const results = await Promise.allSettled(work.map(item => this.submit(item, signal)));
        const failed = results.find(result => result.status === "rejected");
        if (failed?.status === "rejected") throw failed.reason;
        transactions += work.length;
      }
      for (const work of await this.chainTransactions(this.chain(h, lanes))) {
        await this.submit(work, signal);
        transactions++;
      }
      console.log(JSON.stringify({ event: "inference-wave", packed: true, blocks: this.blocks(h), state: this.session.state, phase: h.phase,
        layer: h.layer, epoch: h.epoch, cursor: h.cursor, transactions, milliseconds: Math.round(performance.now() - started) }));
    }
  }
  /** v2 phases (entered under the block-capable program) use block accounts. */
  private blocks(h: Header) {
    return !!this.wallet.blockWorkers && matrix(h.phase) && !!h.phaseEpoch;
  }
  /** Instructions from `h` (after its matrix lanes, if any) to the next matrix wave. */
  private chain(h: Header, lanes: SessionKeys): Step[] {
    const genesis = this.transport.expectedGenesis, steps: Step[] = [], phases: number[] = [];
    const instructions = { push: (...items: Instruction[]) => {
      for (const instruction of items) steps.push({ instruction, units: stepUnits(instruction.data?.[0] ?? -1, phases.at(-1)!) });
    } };
    let next = h;
    phases.push(next.phase);
    if (this.blocks(next)) {
      const rows = blockRows(next.phase);
      while (next.phase === h.phase) {
        const count = Math.min(BLOCKS_PER_MERGE, Math.ceil((total(next) - next.cursor) / rows));
        instructions.push(blockMergeFor(next, this.session, this.deployment, next.cursor / rows, count));
        next = afterBlockMerge(next, count);
      }
      phases.push(next.phase);
    } else if (matrix(next.phase)) {
      instructions.push(mergeFor(next, lanes, this.deployment).instruction);
      next = afterStep(next);
      phases.push(next.phase);
    }
    while (!matrix(next.phase) && next.phase !== 0 && next.phase !== 14) {
      const work = workFor(next, lanes, this.deployment, genesis);
      if (parallel(next.phase)) {
        for (const item of work) instructions.push(...(item.batch ?? item.parts ?? [item.instruction]));
        instructions.push(mergeFor(next, lanes, this.deployment).instruction);
      } else instructions.push(work[0].instruction);
      next = afterStep(next);
      phases.push(next.phase);
    }
    return steps;
  }
  /** Split a dependency chain into in-order transactions that fit a v1
   * packet, its address limit and one slot's worth of compute. */
  private async chainTransactions(steps: Step[]): Promise<Work[]> {
    const result: Work[] = [];
    for (let begin = 0; begin < steps.length;) {
      let end = begin, units = 0;
      while (end < steps.length && (end === begin || units + steps[end].units <= CHAIN_UNITS)) units += steps[end++].units;
      for (;;) {
        const batch = steps.slice(begin, end);
        const work: Work = { payer: this.wallet.authority, instruction: batch[0].instruction, batch: batch.map(step => step.instruction),
          computeUnitLimit: Math.max(STEP_UNITS, Math.ceil(batch.reduce((sum, step) => sum + step.units, 0) * 1.5)) };
        if (end - begin === 1 || await this.fits(work)) { result.push(work); break; }
        end = begin + Math.ceil((end - begin) / 2);
      }
      begin = end;
    }
    return result;
  }
  private async fits(work: Work) {
    const accounts = new Set([work.payer.address, ...(work.batch ?? [work.instruction]).flatMap(instruction =>
      [instruction.programAddress, ...(instruction.accounts ?? []).map(account => account.address)])]);
    if (accounts.size > TRANSACTION_ACCOUNTS) return false;
    try {
      const signed = await this.transport.sign(work, work.batch, work.computeUnitLimit);
      return atob(signed.wire).length <= V1_TRANSACTION_BYTES;
    } catch {
      return false;
    }
  }
  async token(
    token: number,
    emit: boolean,
    signal?: AbortSignal,
    onProgress?: (h: Header) => void,
  ) {
    const h = await this.read();
    if (![0, 14].includes(h.phase))
      throw new Error("Resume the in-flight token before starting another");
    if (
      h.count >= MAX_SEQ ||
      !Number.isInteger(token) ||
      token < 0 ||
      token >= 151936
    )
      throw new Error("Token/context limit reached");
    const data = new Uint8Array(10),
      v = new DataView(data.buffer);
    data[0] = 2;
    v.setUint32(1, token, true);
    data[5] = Number(emit);
    v.setUint32(6, h.epoch, true);
    await this.submit(
      {
        payer: this.wallet.authority,
        instruction: {
          programAddress: address(this.deployment.program),
          accounts: [
            { address: this.wallet.state.address, role: AccountRole.WRITABLE },
            signing(this.wallet.authority),
          ],
          data,
        },
      },
      signal,
    );
    return this.drive(signal, onProgress);
  }
  async close(signal?: AbortSignal, { reclaimPayers = true } = {}) {
    if (this.wallet.blockWorkers) {
      for (let offset = 0; offset < BLOCKS; offset += 48) {
        const keys = this.wallet.blockWorkers.slice(offset, offset + 48);
        const accounts = await this.transport.rpc.getMultipleAccounts(keys.map(key => key.address), {
          encoding: "base64", dataSlice: { offset: 0, length: 40 }, commitment: "confirmed", minContextSlot: this.slot,
        }).send();
        const existing = keys.filter((key, i) => {
          const account = accounts.value[i]; if (!account) return false;
          const bytes = Uint8Array.from(atob(account.data[0]), c => c.charCodeAt(0));
          if (account.owner !== this.deployment.program || new TextDecoder().decode(bytes.slice(0, 8)) !== "SEABLCK1" ||
            getAddressDecoder().decode(bytes.slice(8, 40)) !== this.wallet.state.address) throw new Error("Cannot close a block from another session");
          return true;
        });
        if (existing.length) await this.submit({ payer: this.wallet.authority, instruction: {
          programAddress: address(this.deployment.program), data: Uint8Array.of(14),
          accounts: [{ address: this.wallet.state.address, role: AccountRole.READONLY }, signing(this.wallet.authority, true),
            ...existing.map(key => ({ address: key.address, role: AccountRole.WRITABLE }))],
        } }, signal);
      }
    }
    if (this.wallet.sliceWorkers) {
      for (let offset = 0; offset < this.wallet.sliceWorkers.length; offset += 48) {
        const keys = this.wallet.sliceWorkers.slice(offset, offset + 48);
        const accounts = await this.transport.rpc.getMultipleAccounts(keys.map(key => key.address), {
          encoding: "base64", dataSlice: { offset: 0, length: 40 }, commitment: "confirmed", minContextSlot: this.slot,
        }).send();
        const existing = keys.filter((key, i) => {
          const account = accounts.value[i]; if (!account) return false;
          const bytes = Uint8Array.from(atob(account.data[0]), c => c.charCodeAt(0));
          if (account.owner !== this.deployment.program || new TextDecoder().decode(bytes.slice(0, 8)) !== "SEASLCE3" ||
            getAddressDecoder().decode(bytes.slice(8, 40)) !== this.wallet.state.address) throw new Error("Cannot close a slice from another session");
          return true;
        });
        if (existing.length) await this.submit({ payer: this.wallet.authority, instruction: {
          programAddress: address(this.deployment.program), data: Uint8Array.of(10),
          accounts: [{ address: this.wallet.state.address, role: AccountRole.READONLY }, signing(this.wallet.authority, true),
            ...existing.map(key => ({ address: key.address, role: AccountRole.WRITABLE }))],
        } }, signal);
      }
    }
    const accounts = await this.transport.rpc.getMultipleAccounts(
      this.wallet.workers.map(worker => worker.address),
      { encoding: "base64", commitment: "confirmed", minContextSlot: this.slot,
        dataSlice: { offset: 0, length: 64 } },
    ).send();
    const existingWorkers = this.wallet.workers.filter((worker, index) => {
      const account = accounts.value[index];
      if (!account) return false;
      const bytes = Uint8Array.from(atob(account.data[0]), character => character.charCodeAt(0));
      if (account.owner !== this.deployment.program ||
          new TextDecoder().decode(bytes.slice(0, 8)) !== "SEALANE2" ||
          getAddressDecoder().decode(bytes.slice(8, 40)) !== this.wallet.state.address)
        throw new Error("Cannot close a worker belonging to another session");
      return true;
    });
    await this.submit(
      {
        payer: this.wallet.authority,
        instruction: {
          programAddress: address(this.deployment.program),
          accounts: [
            { address: this.wallet.state.address, role: AccountRole.WRITABLE },
            signing(this.wallet.authority, true),
            ...existingWorkers.map((w) => ({
              address: w.address,
              role: AccountRole.WRITABLE,
            })),
          ],
          data: Uint8Array.of(6),
        },
      },
      signal,
    );
    const payers = reclaimPayers ? [...this.wallet.payers, ...(this.wallet.slicePayers ?? [])] : [];
    for (let offset = 0; offset < payers.length; offset += 64) {
      const group = payers.slice(offset, offset + 64);
      const accounts = await this.transport.rpc.getMultipleAccounts(group.map(key => key.address), {
        encoding: "base64", dataSlice: { offset: 0, length: 0 }, commitment: "confirmed", minContextSlot: this.slot,
      }).send();
      const results = await Promise.allSettled(group.map(async (payer, i) => {
        const balance = accounts.value[i]?.lamports ?? 0n;
        if (balance <= 5000n) return;
        await this.submit(
          {
            payer,
            instruction: getTransferSolInstruction({
              source: payer,
              destination: this.wallet.authority.address,
              amount: balance - 5000n,
            }),
          },
          signal,
        );
      }));
      const failed = results.find(result => result.status === "rejected");
      if (failed?.status === "rejected") throw failed.reason;
    }
  }
}
