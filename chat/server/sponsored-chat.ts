import { createHash, randomBytes, randomUUID, timingSafeEqual } from "node:crypto";
import { readFile, readdir, mkdir } from "node:fs/promises";
import { resolve } from "node:path";
import { Engine, type Wallet } from "../src/chain/engine.ts";
import { LAYERS, MAX_SEQ, type Header } from "../src/chain/layout.ts";
import { Transport, type Deployment } from "../src/chain/transport.ts";
import { writeUploadStatus } from "../scripts/upload-status.ts";
import { readSigner, savedSigner } from "./keys.ts";
import { batchLayers, recordPace, recordReply, runProgress, type Pace } from "./run-progress.ts";

type Message = { id: string; role: "you" | "model"; text: string; createdAt: string };
/** `batch` is the number of positions when the token starts a batch. */
type PendingToken = { countBefore: number; token: number; emit: boolean; batch?: number };
type Job = { input: number[]; processed: number; generated: number[]; maximum: number;
  nextToken?: number; pending?: PendingToken; startedAt?: string; outputId: string;
  baseCount?: number; pace?: Pace; measuredAt?: string; finishedAt?: string;
  batch?: { startedAt: string; positions: number; startLayer?: number; secondsPerLayer?: number }; replySeconds?: number; retries?: number };
export type ChatState = {
  id: string; accessHash: string; createdAt: string; updatedAt: string;
  stage: "idle" | "queued" | "setup" | "running" | "paused" | "done" | "error" | "closed";
  stateAddress?: string; messages: Message[]; job?: Job; header?: Header; confirmed: number;
  receipts: { signature: string; lane?: number; at: string }[]; error?: string;
  independentSlices?: boolean;
  /** A fork starts from another finished chat's exact on-chain context. */
  forkOf?: string; history?: number[];
};
type Config = {
  directory: string; sponsorPath: string; transport: Transport;
  deployment: () => Promise<Deployment | undefined>;
  tokenize: (text: string, continuation: boolean) => Promise<number[]>;
  decode: (tokens: number[]) => Promise<string>;
  independentSlices?: boolean;
  /** See EngineOptions.packed; only for chains without the 1.4M CU cap. */
  packed?: boolean;
  /** Use v2 block accounts (inference/program/src/blocks.rs) with `packed`. */
  blocks?: boolean;
  /** Process prompts in batches (inference/program/src/batch.rs); needs `blocks`. */
  batch?: boolean;
  /** Chats that may wait for a free slot before new ones are refused. */
  maxQueue?: number;
  /** Base backoff before an automatic retry (multiplied by the attempt). */
  retryDelayMs?: number;
  /** Chats that run at the same time, each in its own on-chain session. */
  maxActive?: number;
  engineFactory?: (state: ChatState, receipt: (signature: string, lane?: number) => void) => Promise<Engine>;
};
export class ChatError extends Error {
  constructor(message: string, readonly status = 400) { super(message); }
}
const now = () => new Date().toISOString();
const digest = (value: string) => createHash("sha256").update(value).digest("hex");

/** The browser holds only an access token. The sponsor and session signing keys
 * stay on this server; requests can select text, never arbitrary transactions. */
export class SponsoredChat {
  private states = new Map<string, ChatState>();
  private queue: string[] = [];
  private active = new Map<string, { abort: AbortController; task: Promise<void> }>();
  private ready?: Promise<void>;
  private wallets = new Map<string, Promise<Wallet>>();
  private sponsor?: ReturnType<typeof readSigner>;
  private shuttingDown = false;
  private lastSaved = new Map<string, number>();
  private mutations = new Map<string, Promise<unknown>>();
  private listeners = new Map<string, Set<(state: ReturnType<SponsoredChat["publicState"]>) => void>>();
  constructor(private readonly config: Config) {}
  start() { return this.init(); }
  serialize<T>(id: string, operation: () => Promise<T>): Promise<T> {
    const result = (this.mutations.get(id) ?? Promise.resolve()).catch(() => {}).then(operation);
    this.mutations.set(id, result);
    void result.finally(() => { if (this.mutations.get(id) === result) this.mutations.delete(id); }).catch(() => {});
    return result;
  }
  private path(id: string) { return resolve(this.config.directory, id, "session.json"); }
  private save(state: ChatState, force = true) {
    if (!force && Date.now() - (this.lastSaved.get(state.id) ?? 0) < 2000) return;
    state.updatedAt = now(); this.lastSaved.set(state.id, Date.now());
    writeUploadStatus(this.path(state.id), state);
    for (const listener of this.listeners.get(state.id) ?? []) listener(this.publicState(state));
  }
  private init() {
    return this.ready ??= (async () => {
      await mkdir(this.config.directory, { recursive: true, mode: 0o700 });
      for (const id of await readdir(this.config.directory)) {
        if (!/^[a-f0-9-]{36}$/.test(id)) continue;
        let state: ChatState;
        try { state = JSON.parse(await readFile(this.path(id), "utf8")); }
        catch (error) { if ((error as NodeJS.ErrnoException).code === "ENOENT") continue; throw error; }
        if (state.id !== id) throw new Error("Saved chat identity mismatch");
        this.states.set(id, state);
        // Chats that stopped on a transient delivery error (often a restart of
        // the validator) resume on their own; mismatched turns stay stopped.
        const transient = state.stage === "error" && !!state.job && !!state.error &&
          /expired|unresolved|timed? ?out|fetch failed|ECONN|-32016/i.test(state.error);
        if ((["running", "setup", "queued"].includes(state.stage) || transient) && state.job) {
          if (transient) { state.error = undefined; state.job.retries = 0; }
          state.stage = "queued"; this.queue.push(id); this.save(state);
        }
      }
      // Oldest turn first, so a restart never sends a long-running chat to the back.
      const started = (id: string) => Date.parse(this.states.get(id)?.job?.startedAt ?? this.states.get(id)?.createdAt ?? "") || Infinity;
      this.queue.sort((a, b) => started(a) - started(b));
      queueMicrotask(() => this.pump());
    })();
  }
  async sponsorship() {
    const signer = await (this.sponsor ??= readSigner(this.config.sponsorPath).catch(error => { this.sponsor = undefined; throw error; }));
    return { enabled: true, address: signer.address, queued: this.queue.length, active: this.active.size > 0,
      running: this.active.size, capacity: this.config.maxActive ?? 1 };
  }
  async create(forkOf?: string) {
    await this.init(); await this.sponsorship();
    let messages: Message[] = [], history: number[] | undefined;
    if (forkOf !== undefined) {
      const source = typeof forkOf === "string" ? this.states.get(forkOf) : undefined;
      if (!source || source.stage !== "done" || !source.stateAddress || !source.header?.count)
        throw new ChatError("Only a finished chat can be forked.", 409);
      history = await this.context(source);
      messages = source.messages.filter(message => message.text).map(message => ({ ...message }));
    }
    if ([...this.states.values()].filter(s => s.stage !== "closed").length >= 512)
      throw new ChatError("All sponsored chat slots are occupied. Please try again shortly.", 429);
    const id = randomUUID(), accessToken = randomBytes(32).toString("hex");
    await mkdir(resolve(this.config.directory, id), { recursive: true, mode: 0o700 });
    const state: ChatState = { id, accessHash: digest(accessToken), createdAt: now(), updatedAt: now(),
      stage: "idle", messages, confirmed: 0, receipts: [], independentSlices: this.config.independentSlices || undefined, forkOf, history };
    this.states.set(id, state); this.save(state);
    return { accessToken, session: this.publicState(state) };
  }
  /** The tokens a finished chat's model has seen, read from its session account,
   * plus a final reply token still waiting to be fed back (see send()). */
  private async context(source: ChatState) {
    const count = source.header!.count;
    const account = (await this.config.transport.rpc.getAccountInfo(source.stateAddress! as never, {
      encoding: "base64", dataSlice: { offset: 256, length: count * 4 }, commitment: "confirmed" }).send()).value;
    if (!account) throw new ChatError("The source chat's on-chain session is gone.", 409);
    const bytes = Buffer.from(account.data[0], "base64");
    const tokens = Array.from({ length: count }, (_, i) => bytes.readUInt32LE(i * 4));
    if (source.job?.pending) tokens.push(source.job.pending.token);
    return tokens;
  }
  private async authorized(id: string, token: string) {
    await this.init();
    const state = this.states.get(id), given = Buffer.from(digest(token), "hex");
    if (!state || !token || !timingSafeEqual(Buffer.from(state.accessHash, "hex"), given))
      throw new ChatError("This chat could not be found. Start a new chat.", 404);
    return state;
  }
  private publicState(state: ChatState) {
    return { id: state.id, createdAt: state.createdAt, updatedAt: state.updatedAt, stage: state.stage,
      stateAddress: state.stateAddress, messages: state.messages, header: state.header, forkOf: state.forkOf,
      confirmed: state.confirmed, receipts: state.receipts, error: state.error,
      queuePosition: this.queue.indexOf(state.id) + 1, sponsored: true,
      run: state.job ? { promptTokens: state.job.input.length, processedPromptTokens: state.job.processed,
        generatedTokens: state.job.generated.length, maximumOutputTokens: state.job.maximum,
        startedAt: state.job.startedAt,
        progress: runProgress(state.job, state.header, state.stage, state.independentSlices) } : undefined };
  }
  async get(id: string, token: string) { return this.publicState(await this.authorized(id, token)); }
  /** Every chat is public: newest first, with each turn's timing and links. */
  async generations(explorerRpc?: string) {
    await this.init();
    const explorer = (address: string) => `https://explorer.solana.com/address/${address}?cluster=custom` +
      (explorerRpc ? `&customUrl=${encodeURIComponent(explorerRpc)}` : "");
    return [...this.states.values()].filter(state => state.messages.length)
      .sort((a, b) => b.createdAt.localeCompare(a.createdAt)).slice(0, 100).map(state => {
        const job = state.job, reply = [...state.messages].reverse().find(message => message.role === "model");
        const finished = job?.finishedAt ?? (state.stage === "done" ? state.updatedAt : undefined);
        const seconds = job?.startedAt && finished ? (Date.parse(finished) - Date.parse(job.startedAt)) / 1000 : undefined;
        const tokens = job ? job.input.length + job.generated.length : undefined;
        return { id: state.id, chat: `/chat/${state.id}`, forkOf: state.forkOf, stage: state.stage, createdAt: state.createdAt,
          prompt: [...state.messages].reverse().find(message => message.role === "you")?.text, reply: reply?.text,
          turns: state.messages.filter(message => message.role === "you").length,
          promptTokens: job?.input.length, generatedTokens: job?.generated.length, startedAt: job?.startedAt, finishedAt: finished,
          seconds, secondsPerToken: seconds && tokens ? seconds / tokens : undefined,
          contextTokens: state.header?.count, confirmedTransactions: state.confirmed, queuePosition: this.queue.indexOf(state.id) + 1,
          state: state.stateAddress, explorer: state.stateAddress ? explorer(state.stateAddress) : undefined,
          progress: job && state.stage !== "done" ? runProgress(job, state.header, state.stage, state.independentSlices) : undefined };
      });
  }
  async shared(id: string) {
    await this.init(); const state = this.states.get(id);
    if (!state) throw new ChatError("This chat could not be found.", 404);
    return this.publicState(state);
  }
  async subscribeShared(id: string, listener: (state: ReturnType<SponsoredChat["publicState"]>) => void) {
    await this.shared(id);
    return this.watch(this.states.get(id)!, listener);
  }
  async subscribe(id: string, token: string, listener: (state: ReturnType<SponsoredChat["publicState"]>) => void) {
    const state = await this.authorized(id, token);
    return this.watch(state, listener);
  }
  private watch(state: ChatState, listener: (state: ReturnType<SponsoredChat["publicState"]>) => void) {
    const id = state.id, listeners = this.listeners.get(id) ?? new Set();
    listeners.add(listener); this.listeners.set(id, listeners);
    listener(this.publicState(state));
    return () => { listeners.delete(listener); if (!listeners.size) this.listeners.delete(id); };
  }
  async send(id: string, token: string, text: string, maximum = 8) {
    const state = await this.authorized(id, token);
    if (typeof text !== "string" || !text.trim() || text.length > 2000 || !Number.isInteger(maximum) || maximum < 1 || maximum > 8)
      throw new ChatError("Enter a message and choose between one and eight response tokens.");
    if (!["idle", "done"].includes(state.stage)) throw new ChatError("Finish or resume the current turn first.", 409);
    if (this.queue.length >= (this.config.maxQueue ?? 4)) throw new ChatError("The sponsored queue is full. Try again shortly.", 429);
    if (!state.stateAddress && [...this.states.values()].filter(s => s.stage !== "closed" && !!s.job).length >= 12)
      throw new ChatError("All sponsored chat slots are occupied. Please try again shortly.", 429);
    // A turn's final reply token is fed back at the start of the next turn,
    // where it joins that turn's prompt batch instead of costing its own pass.
    const leftover = state.stage === "done" && state.job?.pending ? [state.job.pending.token] : [];
    const forked = !state.header?.count && state.history?.length ? state.history : [];
    const input = [...forked, ...leftover, ...await this.config.tokenize(text.trim(), (state.header?.count ?? 0) > 0 || forked.length > 0)];
    if (this.queue.length >= (this.config.maxQueue ?? 4)) throw new ChatError("The sponsored queue is full. Try again shortly.", 429);
    if (!state.stateAddress && [...this.states.values()].filter(s => s.stage !== "closed" && !!s.job).length >= 12)
      throw new ChatError("All sponsored chat slots are occupied. Please try again shortly.", 429);
    if ((state.header?.count ?? 0) + input.length + maximum > MAX_SEQ)
      throw new ChatError("This chat has reached its context limit. Start a new chat to continue.");
    const outputId = randomUUID();
    state.messages.push({ id: randomUUID(), role: "you", text: text.trim(), createdAt: now() },
      { id: outputId, role: "model", text: "", createdAt: now() });
    state.job = { input, processed: 0, generated: [], maximum, outputId, baseCount: state.header?.count ?? 0 };
    state.error = undefined; state.stage = "queued"; this.queue.push(id); this.save(state); this.pump();
    return this.publicState(state);
  }
  async resume(id: string, token: string) {
    const state = await this.authorized(id, token);
    if (!["paused", "error"].includes(state.stage) || !state.job) throw new ChatError("There is no paused turn to resume.", 409);
    state.job.retries = 0;
    if (this.queue.length >= (this.config.maxQueue ?? 4)) throw new ChatError("The sponsored queue is full. Try again shortly.", 429);
    state.error = undefined; state.stage = "queued"; this.queue.push(id); this.save(state); this.pump();
    return this.publicState(state);
  }
  async pause(id: string, token: string) {
    const state = await this.authorized(id, token);
    this.queue = this.queue.filter(key => key !== id);
    const run = this.active.get(id);
    if (run) {
      run.abort.abort(new Error("Chat paused")); await run.task;
    } else if (["queued", "running", "setup"].includes(state.stage)) {
      state.stage = "paused"; this.save(state);
    }
    return this.publicState(state);
  }
  private wallet(state: ChatState) {
    let wallet = this.wallets.get(state.id);
    if (!wallet) {
      wallet = (async () => {
        const authority = await (this.sponsor ??= readSigner(this.config.sponsorPath));
        const directory = resolve(this.config.directory, state.id);
        const key = (name: string) => savedSigner(resolve(directory, `${name}-keypair.json`));
        const result: Wallet = { authority, state: await key("state"),
          workers: await Promise.all(Array.from({ length: 16 }, (_, i) => key(`worker-${i}`))),
          payers: await Promise.all(Array.from({ length: 16 }, (_, i) => savedSigner(resolve(this.config.directory, `fee-payer-${i}-keypair.json`)))) };
        if (state.independentSlices) {
          result.sliceWorkers = await Promise.all(Array.from({ length: 256 }, (_, i) => key(`slice-${i}`)));
          result.slicePayers = await Promise.all(Array.from({ length: 256 }, (_, i) => savedSigner(resolve(this.config.directory, `slice-fee-payer-${i}-keypair.json`))));
          // v2 block accounts need the v2 program; their fee payers are the slice payers.
          if (this.config.packed && this.config.blocks)
            result.blockWorkers = await Promise.all(Array.from({ length: 512 }, (_, i) => key(`block-${i}`)));
          if (this.config.packed && this.config.blocks && this.config.batch) {
            result.positions = await Promise.all(Array.from({ length: 32 }, (_, i) => key(`position-${i}`)));
            result.batchBlocks = await Promise.all(Array.from({ length: 48 }, (_, i) => key(`batch-block-${i}`)));
          }
        }
        // Fee payers are shared by every session. Start each session at a
        // different offset so concurrent chats rarely lock the same payer.
        const offset = parseInt(state.id.slice(0, 8), 16);
        const rotate = <T,>(list: T[]) => [...list.slice(offset % list.length), ...list.slice(0, offset % list.length)];
        result.payers = rotate(result.payers);
        if (result.slicePayers) result.slicePayers = rotate(result.slicePayers);
        state.stateAddress = result.state.address; this.save(state); return result;
      })();
      this.wallets.set(state.id, wallet);
    }
    return wallet;
  }
  private async engine(state: ChatState) {
    const receipt = (signature: string, lane?: number) => {
      state.confirmed++; state.receipts.unshift({ signature, lane, at: now() });
      state.receipts.length = Math.min(state.receipts.length, 24); this.save(state, false);
    };
    if (this.config.engineFactory) return this.config.engineFactory(state, receipt);
    const deployment = await this.config.deployment();
    if (!deployment) throw new Error("Model deployment is not ready");
    return new Engine(this.config.transport, deployment, await this.wallet(state), receipt, { packed: this.config.packed });
  }
  private pump() {
    while (!this.shuttingDown && this.active.size < (this.config.maxActive ?? 1)) {
      const id = this.queue.shift(); if (!id) return;
      const state = this.states.get(id)!, abort = new AbortController();
      const task = this.run(state, abort.signal).finally(() => { this.active.delete(id); this.pump(); });
      this.active.set(id, { abort, task });
    }
  }
  private async run(state: ChatState, signal: AbortSignal) {
    try {
      const engine = await this.engine(state), job = state.job!;
      state.stage = "setup"; job.startedAt ??= now(); this.save(state);
      await engine.setup(signal); state.stage = "running"; this.save(state);
      let previous: { header: Header; at: number } | undefined;
      const progress = (header: Header) => {
        job.retries = 0; // Confirmed progress: retries count only consecutive failures.
        // The batch clock starts at the first reported layer: the raw state
        // header does not track batch layers, so a resumed batch is only known here.
        if (job.batch && job.batch.startLayer === undefined && header.phase === 30) {
          job.batch.startLayer = batchLayers(header); job.batch.startedAt = now();
        }
        const at = performance.now();
        if (previous && header.count === previous.header.count && header.epoch > previous.header.epoch)
          recordPace(job, previous.header.phase, at - previous.at);
        previous = { header: { ...header }, at };
        state.header = header; this.save(state, false);
      };
      const runToken = async (token: number, emit: boolean) => {
        signal.throwIfAborted(); let header = await engine.read();
        job.pending ??= { countBefore: header.count, token, emit };
        if (job.pending.token !== token || job.pending.emit !== emit) throw new Error("Saved token does not match the current turn");
        this.save(state);
        if (header.count === job.pending.countBefore) header = await engine.token(token, emit, signal, progress);
        else if (header.count === job.pending.countBefore + 1) header = await engine.drive(signal, progress);
        else throw new Error("On-chain context differs from the saved turn");
        state.header = header; return header;
      };
      const runBatch = async (tokens: number[], emit: boolean) => {
        signal.throwIfAborted();
        const header = await engine.read();
        job.pending ??= { countBefore: header.count, token: tokens[0], emit, batch: tokens.length };
        if (job.pending.token !== tokens[0] || job.pending.emit !== emit || (job.pending.batch ?? 1) !== tokens.length)
          throw new Error("Saved token does not match the current turn");
        // startLayer is set by the first progress report (see progress()); a
        // resumed batch has already finished layers that this clock did not see.
        const fresh = header.count === job.pending.countBefore;
        job.batch = { startedAt: now(), positions: tokens.length, startLayer: fresh ? 0 : undefined, secondsPerLayer: job.batch?.secondsPerLayer };
        this.save(state);
        const result = await engine.batch(tokens, emit, job.pending.countBefore, signal, progress);
        if (tokens.length === 1 && fresh) {
          const seconds = (Date.now() - Date.parse(job.batch.startedAt)) / 1000;
          job.replySeconds = job.replySeconds ? job.replySeconds * 0.5 + seconds * 0.5 : seconds;
          recordReply(job.replySeconds);
        }
        job.batch = undefined;
        state.header = result; return result;
      };
      while (job.processed < job.input.length) {
        if (engine.batching) {
          const n = Math.min(32, job.input.length - job.processed);
          const result = await runBatch(job.input.slice(job.processed, job.processed + n), job.processed + n === job.input.length);
          job.processed += n; job.nextToken = result.token; job.pending = undefined; this.save(state);
          continue;
        }
        const result = await runToken(job.input[job.processed], job.processed === job.input.length - 1);
        job.processed++; job.nextToken = result.token; job.pending = undefined; this.save(state);
      }
      for (;;) {
        signal.throwIfAborted();
        // A pending token has already been displayed. Consume it exactly once
        // before predicting the following token, including across restarts.
        if (job.pending) {
          // The last reply token waits for the next turn (see send()).
          if (engine.batching && job.generated.length >= job.maximum) break;
          const result = engine.batching ? await runBatch([job.pending.token], true) : await runToken(job.pending.token, true);
          job.nextToken = result.token; job.pending = undefined; this.save(state);
          continue;
        }
        if (job.generated.length >= job.maximum || [151643, 151645].includes(job.nextToken!)) break;
        const prediction = job.nextToken!;
        const header = await engine.read();
        const generated = [...job.generated, prediction], text = await this.config.decode(generated);
        job.generated = generated; job.pending = { countBefore: header.count, token: prediction, emit: true };
        state.messages.find(message => message.id === job.outputId)!.text = text;
        this.save(state);
      }
      job.finishedAt = now();
      state.stage = "done"; state.error = undefined; this.save(state);
    } catch (error) {
      const message = String(error instanceof Error ? error.message : error), job = state.job;
      // Expired or dropped transactions, RPC hiccups and timeouts are worth
      // another attempt from the on-chain checkpoint; a mismatched turn is not.
      const permanent = /does not match|context differs|not ready|insufficient|no longer/i.test(message);
      if (!signal.aborted && job && !permanent && (job.retries ?? 0) < 6) {
        job.retries = (job.retries ?? 0) + 1;
        state.stage = "queued"; state.error = undefined; this.save(state);
        console.error(JSON.stringify({ chatRetry: state.id, attempt: job.retries, error: message }));
        setTimeout(() => {
          if (state.stage !== "queued" || this.queue.includes(state.id)) return;
          this.queue.unshift(state.id); this.pump();
        }, (this.config.retryDelayMs ?? 3000) * job.retries).unref();
        return;
      }
      state.stage = signal.aborted ? "paused" : "error";
      state.error = signal.aborted ? undefined : message;
      this.save(state);
      if (!signal.aborted) console.error(JSON.stringify({ chatError: state.id, error: state.error }));
    }
  }
  async close(id: string, token: string) {
    const state = await this.authorized(id, token); await this.pause(id, token);
    if (state.stateAddress) {
      const engine = await this.engine(state);
      const account = (await this.config.transport.rpc.getAccountInfo(engine.wallet.state.address,
        { encoding: "base64", dataSlice: { offset: 0, length: 0 } }).send()).value;
      if (account) await engine.close(undefined, { reclaimPayers: false });
    }
    state.stage = "closed"; state.job = undefined; state.error = undefined; this.save(state);
    return this.publicState(state);
  }
  async shutdown() {
    this.shuttingDown = true;
    await Promise.all([...this.active].map(async ([id, { abort, task }]) => {
      abort.abort(new Error("Service restarting")); await task;
      const state = this.states.get(id)!;
      if (state.stage === "paused") { state.stage = "queued"; this.save(state); }
    }));
  }
}
