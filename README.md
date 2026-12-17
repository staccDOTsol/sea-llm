<a href="https://fullstacc.fun"><img src="https://fullstacc.fun/hero.svg" alt="FullStacc Radio — Night Shift 24/7. Listen live." width="100%"></a>

▶ **[Listen live — FullStacc Radio 24/7](https://fullstacc.fun)** · [Embed the player](https://fullstacc.fun/embed) · [Stream URL](https://fullstacc.fun/stream)

---

# Break Solana: Edition 3 — Qwen3-8B on crekk

**A social experiment, on crekk.** Qwen3-8B (all 36 layers, 4-bit) runs fully
on-chain on **crekk**, a single-validator fork of Solana's Agave 4.3 validator.
Every matmul, norm, RoPE and attention step of a reply is a Solana
transaction. Live: <https://chat.staccpad.fun> · receipts:
`https://chat.staccpad.fun/tx/<signature>` · bridge: <https://crekklane.xyz>

Edition 2 (GPT-Neo 125M on Solana) is in this repo's history at `dd7f13d`.

## What is on-chain

- **Weights:** Qwen/Qwen3-8B (`b968826d`), quantized to 4-bit groups of 128:
  4.22 GB in 569 accounts (~7.4 MB each). Addresses and hashes:
  `inference/deployments/3E5s…/public.json`; layout: `inference/artifacts/qwen3-8b-q4g128/manifest.json`.
- **Program** (`inference/program`, SBF v3): rmsnorm, q/k/v projections, RoPE,
  attention over a KV cache that lives in the chat's state account, SwiGLU FFN,
  the 151,936-row vocabulary projection and the argmax. Integer matmuls with
  8-bit activations; a native replay of an on-chain batch matches the KV cache
  and activations bit for bit (`inference/program/examples/batch_replay.rs`).
- **Off-chain:** only tokenizing text to ids and back, and a driver that submits
  transactions (STACC sponsors every fee; users need no wallet).

Program `BkWuzU3fn4NS7LXdBxH1j4gRyRw3ma35aNGytbANzUvB`, registry
`EZpV9751ZqMwwzZUhUvLkzn9GMhRX5T5UTjoKgNwvks8`, crekk genesis
`3E5sqjXQ2FKbGGEqmwbrhYwynrjUGwhNJUvQcU5t5q6P`, RPC `https://rpc-model.staccpad.fun`.

## How a reply is computed

1. **Prompt batch** (ops 20–26): every prompt token (up to 32) goes through each
   layer together; each weight row is read once and applied to all positions.
2. **Blocks** (ops 11–14): each matrix is cut into blocks of a few hundred
   rows; each block is its own transaction, hundreds land in parallel, then merge.
3. Tiles are sized to ~12M compute units (~12.7 CU per 4-bit multiply-add,
   measured) so each fits one ~151 ms slot.
4. The reply decodes token by token; each token feeds back as the next input.

Speed (one box, AMD EPYC 7402P, 24 cores): ~1.5 min per reply token on an idle
chain; a short chat takes ~20–30 min; several chats share the validator.

## The chain: crekk (`crekk/agave-patches`)

An Agave 4.3.0 fork (branch `crekk` of github.com/staccDOTsol/agave) with:

- per-transaction compute cap raised to `u32::MAX`, block limit to 2^52,
  256 MiB of loaded account data per transaction, larger shard reads;
- greedy scheduler: `target_scheduled_cus = 32 * 24M`, read locks skipped in
  scheduling (the bank still enforces real locks), 32 block-production workers;
- feature gate `crekk_create_native_mint` (`2UmfsY2D…`) that creates the SPL
  Token native mint (genesis lacked it);
- fix: program-account scans no longer read a disabled secondary index
  (`getProgramAccounts`/`getTokenAccountsByOwner` returned `[]` before).

Patches `0001–0004` are commits on top of `d8d06e8`; `0005` is the live
working-tree diff. Build **on the validator box** with
`cargo build --release --bin agave-validator`; programs with
`cargo build-sbf --arch v3` (SBF v0–v2 deploys are disabled on crekk).

## Repository

```
inference/program/   on-chain inference program (Rust, SBF v3) + tests + batch replay
inference/*.py       export/quantize Qwen3-8B, validate, audit uploads
inference/reference-math, bench, tpu-relay   reference math, CU bench, TPU relay
inference/reports/   deployment, smoke and upload audits (public signatures)
chat/                chat.staccpad.fun: site (Vite), sponsored driver (server.ts),
                     chain engine (src/chain), progress estimates, OG/token image,
                     receipt viewer (/tx/<sig>), mainnet CHAT market panel
crekk/agave-patches/ validator fork patches
docs/                deployment receipt, site cutover, Raydium on crekk plan + keys
```

Run the site against the live API: `cd chat && npm i && SEA_DEV_API=https://chat.staccpad.fun npx vite`.
Driver next to a validator: `chat/scripts/validator-driver.sh packed` (see the script for env).

## Also on crekk

- **Raydium CLMM + CPMM** (upstream source, our keys): `docs/RAYDIUM-CREKK-KEYS.md`.
- **crekklane.xyz** bridges tokens between Solana mainnet and crekk (one relayer,
  custodial for now). The RPC has a `requestAirdrop` faucet for gas.
- **$CHAT** on Solana mainnet: `DxNXApfiPXYcobrM3NsePAXMDYyaPgB8jfK4yc9ichat`. Its
  image is a live screenshot of the model's latest finished chat. A memecoin:
  no revenue share, no promises.

## Honest status

n = 1: one validator on one rented server, so there is still a kill switch.
Receipts expire after ~22 hours (blockstore limit). Replies are capped at 8
tokens. Solana's validator set is permissionless by design and every replica
re-executes every matmul; run a second crekk validator and the switch becomes a
headcount. Fork it.
