# Raydium on crekk: deployed addresses

Public keys only. Keypairs live on the Mac in `~/raydium-crekk-keys` (program
and fee-receiver keys) and `~/stacc-mint/agent-sol.json` (treasury). Nothing
secret was copied to the server. Plan and rationale: `RAYDIUM-ON-CREKK.md`.

## Programs (deployed 2026-10-09, SBPF v3, built on the crekk box)

| Program | Address | Source | Upgrade authority |
|---|---|---|---|
| CLMM | `FSygm7NXe8y5AVzwvk3HCyn7z1a1BbqoF7FoLrQ4Z8rq` | raydium-io/raydium-clmm `ed1eb41`, keys patched | treasury `D88qwUFs75jLzVD9noGp8nyPEw4yqqvco3oMrRote2wa` |
| CPMM (cp-swap) | `6QXHYttECNmVwT3LiouYvSmJFuZYs4JarESVqSnsf8Pu` | raydium-io/raydium-cp-swap `b3187ae`, keys patched | treasury |

Build: `/root/raydium-build.sh` on 188.214.129.187 (clone at the pinned commit,
`sed` the mainnet constants, `cargo-build-sbf --arch v3`). SHA-256:

- `raydium_clmm.so` `8f7bc1d82da22c20b70b3fca7fc293f0660db14cc7fb277062e695c3ee801fc5` (1,302,856 B, `--max-len` 2,605,712)
- `raydium_cp_swap.so` `b6164091d9e9a9cdda26f607c1a9611281994f706fdb2fa5112bea2f482ded74` (612,104 B, `--max-len` 1,224,208)

Every patched authority (admin, limit-order admin, collect-lamports, fund and
protocol fee owners, permission and support-mint owners, creator-fee-share
owner) is the treasury. The CPMM `create_pool_fee_reveiver` is
`9FHJ9jeAEoVGbiMdEkNDZzSCNZKUYnuc3UCszr4uKeZ6`, a native-mint token account
owned by the treasury (configs use `create_pool_fee = 0`).

## Fee configs (`chat/scripts/raydium-crekk.mjs configs`)

| Program | Index | Trade fee | Tick spacing | Protocol / fund | Address |
|---|---|---|---|---|---|
| CLMM | 4 | 0.01% | 1 | 12% / 4% | `EuAk4oz62TKfQEzXwpFBmuA75zWPHYJN6gcHQA7v9MEp` |
| CLMM | 5 | 0.05% | 1 | 12% / 4% | `9FZj5t6NTDa7ZE3d9tfkdgiSNJd2M7hWahwgBBNv9GMo` |
| CLMM | 1 | 0.25% | 60 | 12% / 4% | `2c6kQKdkhwysveBFyfcnyP3KBAMUpNByb8AXE5A6P5S1` |
| CLMM | 3 | 1% | 120 | 12% / 4% | `7dcAQM1e9njjzNbyReiNM69RBJUH9wRYdQWNdMMpypcH` |
| CPMM | 0 | 0.25% | n/a | 12% / 4%, pool fee 0, creator 0 | `FmboRuGe6vsDL6LFTLufjK6Myw5VaeoTkAQv6pNENY8G` |

## Native SOL

The SPL Token native mint `So11111111111111111111111111111111111111112` was
created by the crekk feature gate `crekk_create_native_mint`
(`2UmfsY2DQQqwVkk7iuNSAKmHgcrgKuDra3LBh5oSypjK`), requested 2026-10-09 06:11
UTC and active from epoch 295.

## Verification (test tokens, `~/raydium-crekk-ops/verify.mjs`)

Test wallet `DYpZRJYDFANY7oCj7NjMKw9NQeekeVjBa36N9Knyv3FP`; TESTA
`EwTcH9W6UM6oR2SrPQWyPdszcR6s8iaxikMkyMxYLyip`, TESTB
`FJSqBGJpZ3MfKHjWSXpNcDJDRZ2gsa5bwnriigHLo9Yn` (6 decimals, test only).
CLMM TESTA/TESTB pool (0.25%): `6C6xhT1obEcmj3cmQrTcmWmyo6HuJr8o4UtadJ1N29JQ`.
CPMM native-SOL/TESTA pool (0.25%): `3jWawUxieoLHU41aEM4yqgSM8TKaMhNibvShyKVHtKJy`.
Receipts: `~/raydium-crekk-ops/receipt.json`. Results on 2026-10-09:

- CLMM: Token-2022 position NFT `e4AWgXi3EWJUQzLVTBRk6bt6wrvSRiNxLQ6Ld72EqVZ` (ticks -2280..2280, 10,000 TESTA);
  swaps 100 TESTA→TESTB and back delivered exactly the SDK quote (99.642916 / 99.857083).
- CPMM: pool created with 10 SOL (native, auto-wrapped) + 10,000 TESTA; 0.1 SOL→TESTA delivered
  98.764820 TESTA (constant product after 0.25% fee), 100 TESTA→SOL delivered ~0.0987 SOL.

A crekk-side RPC bug made `getProgramAccounts`/`getTokenAccountsByOwner` return `[]`
until the validator fix on 2026-10-09 06:24 UTC; the SDK depends on both.
