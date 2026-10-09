#!/usr/bin/env node
// Raydium CLMM/CPMM on crekk: admin setup signed on this Mac (never on the
// server). Idempotent: existing accounts are reported and skipped.
//   node chat/scripts/raydium-crekk.mjs configs
//   node chat/scripts/raydium-crekk.mjs fee-receiver
// Keys: ~/raydium-crekk-keys (program ids, CPMM pool-fee receiver), treasury
// ~/stacc-mint/agent-sol.json (admin + fee owner, as patched into the programs).
import { createHash } from "node:crypto";
import { readFileSync } from "node:fs";
import { homedir } from "node:os";
import { join } from "node:path";
import {
  Connection, Keypair, PublicKey, SystemProgram, Transaction, TransactionInstruction, sendAndConfirmTransaction,
} from "@solana/web3.js";

const RPC = process.env.RPC ?? "https://rpc-model.staccpad.fun";
const CREKK_GENESIS = "3E5sqjXQ2FKbGGEqmwbrhYwynrjUGwhNJUvQcU5t5q6P";
const keys = join(homedir(), "raydium-crekk-keys");
const load = path => Keypair.fromSecretKey(Uint8Array.from(JSON.parse(readFileSync(path, "utf8"))));
const pubkeyOf = name => load(join(keys, `${name}.json`)).publicKey;
const CLMM = pubkeyOf("raydium-clmm-program"), CPMM = pubkeyOf("raydium-cpmm-program");
const treasury = load(join(homedir(), "stacc-mint/agent-sol.json"));
const connection = new Connection(RPC, "confirmed");

const discriminator = name => createHash("sha256").update(`global:${name}`).digest().subarray(0, 8);
const u16 = v => { const b = Buffer.alloc(2); b.writeUInt16LE(v); return b; };
const u32 = v => { const b = Buffer.alloc(4); b.writeUInt32LE(v); return b; };
const u64 = v => { const b = Buffer.alloc(8); b.writeBigUInt64LE(BigInt(v)); return b; };
const configPda = (program, index) => {
  const seed = Buffer.alloc(2); seed.writeUInt16BE(index);
  return PublicKey.findProgramAddressSync([Buffer.from("amm_config"), seed], program)[0];
};

// Mirrors mainnet tiers (docs/RAYDIUM-ON-CREKK.md §7 phase 5); fee denominator 1,000,000.
const CLMM_TIERS = [
  { index: 4, tickSpacing: 1, trade: 100 }, { index: 5, tickSpacing: 1, trade: 500 },
  { index: 1, tickSpacing: 60, trade: 2500 }, { index: 3, tickSpacing: 120, trade: 10000 },
];
const CPMM_TIERS = [{ index: 0, trade: 2500, createPoolFee: 0, creator: 0 }];
const PROTOCOL = 120000, FUND = 40000;

async function send(label, instruction, signers = [treasury]) {
  const signature = await sendAndConfirmTransaction(connection, new Transaction().add(instruction), signers, { commitment: "confirmed" });
  console.log(JSON.stringify({ created: label, signature }));
}

async function configs() {
  for (const program of [CLMM, CPMM]) {
    const info = await connection.getAccountInfo(program);
    if (!info?.executable) throw new Error(`${program.toBase58()} is not a deployed program on crekk yet`);
  }
  for (const tier of CLMM_TIERS) {
    const pda = configPda(CLMM, tier.index);
    if (await connection.getAccountInfo(pda)) { console.log(JSON.stringify({ exists: `clmm config ${tier.index}`, pda: pda.toBase58() })); continue; }
    await send(`clmm config ${tier.index} (${tier.trade / 1e4}%, spacing ${tier.tickSpacing}) ${pda.toBase58()}`, new TransactionInstruction({
      programId: CLMM,
      keys: [{ pubkey: treasury.publicKey, isSigner: true, isWritable: true }, { pubkey: pda, isSigner: false, isWritable: true },
        { pubkey: SystemProgram.programId, isSigner: false, isWritable: false }],
      data: Buffer.concat([discriminator("create_amm_config"), u16(tier.index), u16(tier.tickSpacing), u32(tier.trade), u32(PROTOCOL), u32(FUND)]),
    }));
  }
  for (const tier of CPMM_TIERS) {
    const pda = configPda(CPMM, tier.index);
    if (await connection.getAccountInfo(pda)) { console.log(JSON.stringify({ exists: `cpmm config ${tier.index}`, pda: pda.toBase58() })); continue; }
    await send(`cpmm config ${tier.index} (${tier.trade / 1e4}%) ${pda.toBase58()}`, new TransactionInstruction({
      programId: CPMM,
      keys: [{ pubkey: treasury.publicKey, isSigner: true, isWritable: true }, { pubkey: pda, isSigner: false, isWritable: true },
        { pubkey: SystemProgram.programId, isSigner: false, isWritable: false }],
      data: Buffer.concat([discriminator("create_amm_config"), u16(tier.index), u64(tier.trade), u64(PROTOCOL), u64(FUND),
        u64(tier.createPoolFee), u64(tier.creator)]),
    }));
  }
}

/** CPMM's patched create_pool_fee_reveiver must be a token account; with
 * create_pool_fee = 0 it is only deserialized. Native-mint account owned by the treasury. */
async function feeReceiver() {
  const receiver = load(join(keys, "cpmm-pool-fee-receiver.json"));
  if (await connection.getAccountInfo(receiver.publicKey)) { console.log(JSON.stringify({ exists: "cpmm pool-fee receiver", address: receiver.publicKey.toBase58() })); return; }
  const TOKEN = new PublicKey("TokenkegQfeZyiNwAJbNbGKPFXCWuBvf9Ss623VQ5DA"), NATIVE = new PublicKey("So11111111111111111111111111111111111111112");
  if (!(await connection.getAccountInfo(NATIVE))) throw new Error("The SPL Token native mint does not exist on crekk yet");
  const lamports = await connection.getMinimumBalanceForRentExemption(165);
  const tx = new Transaction().add(
    SystemProgram.createAccount({ fromPubkey: treasury.publicKey, newAccountPubkey: receiver.publicKey, lamports, space: 165, programId: TOKEN }),
    // InitializeAccount3 (18): account, mint; owner in data.
    new TransactionInstruction({ programId: TOKEN, keys: [{ pubkey: receiver.publicKey, isSigner: false, isWritable: true },
      { pubkey: NATIVE, isSigner: false, isWritable: false }], data: Buffer.concat([Buffer.from([18]), treasury.publicKey.toBuffer()]) }),
  );
  const signature = await sendAndConfirmTransaction(connection, tx, [treasury, receiver], { commitment: "confirmed" });
  console.log(JSON.stringify({ created: "cpmm pool-fee receiver", address: receiver.publicKey.toBase58(), signature }));
}

if (await connection.getGenesisHash() !== CREKK_GENESIS) throw new Error(`${RPC} is not crekk`);
const command = process.argv[2];
if (command === "configs") await configs();
else if (command === "fee-receiver") await feeReceiver();
else throw new Error("usage: raydium-crekk.mjs configs | fee-receiver");
