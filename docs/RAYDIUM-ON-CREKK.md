# Raydium CLMM + CPMM on crekk: deployment plan

Status: **research only (2026-10-09)**. Nothing was built, deployed, signed or
sent, and the validator was not touched. On-chain facts come from read-only
JSON-RPC calls to `https://rpc-model.staccpad.fun` and read-only SSH
inspection of `188.214.129.187`.

Labels used below:

- **[verified]**: checked during this research, with the evidence named.
- **[unverified]**: an expectation that has not been tested yet. Each one
  has a check in the plan.

Pinned upstream sources (shallow clones read on 2026-10-09):

| Repo | Commit | Date | License |
|---|---|---|---|
| [raydium-io/raydium-clmm](https://github.com/raydium-io/raydium-clmm) | `ed1eb41519d5355755f7df52b43fa9610938b60b` | 2026-09-29 | Apache-2.0 |
| [raydium-io/raydium-cp-swap](https://github.com/raydium-io/raydium-cp-swap) | `b3187ae53a1b95a201f855a59024a12ca8f5b51a` | 2026-10-03 | Apache-2.0 |
| [raydium-io/raydium-sdk-V2](https://github.com/raydium-io/raydium-sdk-V2) (npm `0.2.74-alpha`, `latest` tag) | `e2e8bcd865189c994682a9477ec8eaf1e2da8aaf` | 2026-10-08 | GPL-3.0 |
| [raydium-io/raydium-sdk-V2-demo](https://github.com/raydium-io/raydium-sdk-V2-demo) | `003d9045830033e5ef4178d6db129d83f93e1c7f` | 2026-09-15 | n/a |
| [raydium-io/raydium-ui-v3-public](https://github.com/raydium-io/raydium-ui-v3-public) | `045a2a942711440b85e091ac313378a1e534f102` | 2025-06-11 | Apache-2.0 |
| [raydium-io/raydium-idl](https://github.com/raydium-io/raydium-idl) | `e7e0c96fe77bcf6a020b84a44c47a722aac8e359` | 2026-05-18 | n/a |

Short references in this doc use the form `clmm:path:line`, `cpswap:path:line`,
`sdk:path:line`, `ui:path:line`. They resolve against the commits above.

---

## 1. Blockers and decisions (read first)

### B1. crekk has no SPL Token native mint, so WSOL and SOL pairs cannot work (decision needed)

- **[verified]** `getAccountInfo So11111111111111111111111111111111111111112`
  returns `null` on crekk. The Token-2022 native mint
  `9pan9bMn5HatX4EJdBwg9VgCa7Uz5HL8N1m5D3NdXejP` also returns `null`.
- **[verified]** In the crekk Agave tree (`/root/agave-crekk`, HEAD `4aab0dc4`),
  only the test helper `runtime/src/genesis_utils.rs:502-512` injects the native
  mint. The `solana-genesis` CLI that produced crekk does not.
- No private key exists for `So111…112`, and it is not a PDA, so no
  transaction can create it. Creating it would require a ledger or genesis
  change, which is a validator modification and outside this task.
- What breaks:
  1. The SDK and UI treat SOL as WSOL `So111…112` (`sdk:src/common/pubKey.ts:81`
     `WSOLMint`, the `useSOLBalance` paths in `sdk:src/raydium/cpmm/cpmm.ts:361-362,519-520,764-765`,
     and the UI `solToWSol` in `ui:src/features/Swap/useSwap.ts`). Every SOL-pair
     create, add, remove or swap flow fails.
  2. When `AmmConfig.create_pool_fee != 0`, cp-swap `initialize` sends lamports
     to the pool-fee account and CPIs SPL Token `SyncNative`
     (`cpswap:programs/cp-swap/src/instructions/initialize.rs:318-342`). That
     account would have to be a WSOL account, so **cp-swap configs on crekk must
     use `create_pool_fee = 0`**.
- Options (none chosen; this needs your decision):
  - (a) Add the native mint to the ledger. This changes the validator or
    genesis and needs your explicit approval.
  - (b) Use the Token-2022 native mint `9pan9…`. Token-2022 has a
    permissionless `CreateNativeMint` instruction. The crekk Token-2022
    binary identifies as `token-2022-v7.0.0` and contains the `native-mint`
    seed string **[verified by binary strings]**. Both AMMs accept a mint with
    no extensions. However, neither the SDK nor the UI treats `9pan9…` as SOL,
    so wrap and unwrap would need SDK/UI code changes **[unverified on crekk]**.
  - (c) Run token/token pools only, such as two test SPL mints or the model
    mint. Every step in §7 works under (c).

### B2. Metaplex Token Metadata is missing, so CLMM `open_position` and `open_position_v2` always fail

- **[verified]** `metaqbxxUerdq28cj1RbAWkYQm3ybzjb6a8bt518x1s` returns `null` on crekk.
- Both instructions declare `metadata_program: Program<'info, Metadata>`
  (`clmm:programs/amm/src/instructions/open_position.rs:138-140`,
  `clmm:programs/amm/src/instructions/open_position_v2.rs:123-125`). Anchor
  1.0.2's `Program::try_from` rejects an account whose key is not the expected
  ID or that is not executable (`anchor@v1.0.2:lang/src/accounts/program.rs:152-158`).
  The failure therefore happens even with `with_metadata = false`.
- A workaround inside Raydium's own code: use `open_position_with_token22_nft`.
  It mints the position NFT with Token-2022 and the metadata-pointer and
  token-metadata extensions, with no Metaplex
  (`clmm:programs/amm/src/instructions/open_position_with_token22_nft.rs:98-122`).
  - In the SDK this is `nft2022: true` (`sdk:src/raydium/clmm/instrument.ts:1166-1201`).
  - The SDK default is `openPositionV2` with `METADATA_PROGRAM_ID`
    (`sdk:src/raydium/clmm/instrument.ts:434`).
  - The UI already passes `nft2022: true` (`ui:src/store/useClmmStore.ts:316`).
- Deploying Metaplex on crekk would need an SBPF v3 rebuild of
  mpl-token-metadata. That was not investigated.
- Side note: the position NFT metadata URI is hardcoded to
  `https://dynamic-ipfs.raydium.io/clmm/position?id=…`
  (`clmm:programs/amm/src/instructions/open_position.rs:799-808`). Options are
  to keep it, patch it, or open positions with `with_metadata = false` (decision).

### B3. The open-source UI depends on Raydium's hosted backends, which are not open source (decision needed)

- `raydium-io/raydium-ui-v3` no longer resolves on GitHub. The current public
  UI is `raydium-io/raydium-ui-v3-public`, last pushed 2025-06-11.
- The UI gets its RPC list, token list, pool lists, pool keys, CLMM/CPMM
  configs, prices, chain time, priority fee and version from
  `https://api-v3.raydium.io` (details in §6.3).
- The **Swap page** sends quoting and transaction building to
  `https://transaction-v1.raydium.io` (`ui:src/features/Swap/useSwap.ts:48-56`,
  `ui:src/features/Swap/useSwapStore.ts:121`).
- None of these backends is among the 30 public repositories in the
  `raydium-io` GitHub org (listed 2026-10-09).
- Without them the UI cannot even choose an RPC: `fetchRpcsAct` reads
  `/main/rpcs` (`ui:src/store/useAppStore.ts:302-339`).
- Running the UI against crekk therefore needs one of these (both are new
  software beyond "deploy the open-source UI", so you need to decide):
  - (a) Write a crekk API shim that serves the endpoints in §6.3 from
    on-chain data, including a quote and transaction-building service for
    Swap.
  - (b) Patch the UI to use the SDK's RPC-only paths (client-side swap,
    hardcoded RPC and config lists).

### B4. Program IDs and admin keys are compile-time constants, so a source patch is required

The `devnet` feature switches to Raydium's devnet keys and program IDs. The
`localnet` feature only swaps `admin::ID`, read from an env var at build time,
and leaves `declare_id!` at the mainnet ID (`clmm:programs/amm/src/lib.rs:24-42`,
`cpswap:programs/cp-swap/src/lib.rs:22-40`). Redeploying under our own IDs and
keys requires editing the constants listed in §3.2 and §4.2: a small
crekk-specific fork commit per repo.

### B5. An SBPF v3 build of these Anchor 1.0.2 programs is not yet proven on crekk

Evidence that it should work **[verified]**:

- crekk runs `BkWuzU3fn4NS7LXdBxH1j4gRyRw3ma35aNGytbANzUvB`. Its programdata
  ELF has `e_flags = 3`, its last deployment slot is `2310835`, and its upgrade
  authority is the treasury. So the upgradeable loader accepts v3 deploys.
- The platform-tools v1.57 target `sbpfv3-solana-solana` sets
  `target_feature="static-syscalls"` and `target_os="solana"`.
- `solana-define-syscall` (2.3.0, 4.0.1, 5.2.0 on the server) gates static
  syscalls on that target feature.

Risks **[unverified]**:

- (i) Raydium pins Solana 3.1.10 and Anchor 1.0.2 (`clmm:Anchor.toml:1-3`,
  `cpswap:Anchor.toml:1-3`), and cp-swap's README uses rustc 1.91. crekk builds
  with platform-tools v1.57 (rustc 1.95.0), so compile errors or new deny
  lints are possible.
- (ii) Both programs embed `solana_security_txt::security_txt!`
  (`clmm:programs/amm/src/lib.rs:13-22`, `cpswap:programs/cp-swap/src/lib.rs:11-20`).
  It uses a custom link section. The v3 strict ELF parser accepts only an
  R (rodata) and an X (bytecode) `PT_LOAD` at fixed addresses (server crate
  `solana-sbpf-0.23.0/src/elf.rs` around lines 527-563). If the section lands
  in an extra segment, deployment will fail. The fallback is to delete the
  macro block.
- (iii) crekk has *enable account data direct mapping* active (feature
  `CR3dVN2Yoo95Y96kLSTaziWDAQT2MNEpiWh5cqVq2pNE`). End-to-end tests (§7
  phases 6-8) are the check.

### B6. Tooling gaps on the server

**[verified]** The server has `rustc 1.97.1`, `cargo-build-sbf 4.3.0` and
platform-tools v1.57, but no `solana` CLI, no `anchor`/`avm` and no `node`.

- Programs can be built with `cargo-build-sbf` alone; Anchor CLI is not needed.
- Deploys and admin transactions must be signed on the Mac, where the treasury
  key lives. The receipt notes that signer files were never copied to the
  server.
- An IDL for the exact commits would need Anchor CLI `anchor idl build`. The
  published IDLs in `raydium-idl` predate these commits. They lack, for
  example, CLMM `create_permissioned_pool` and cp-swap
  `create_creator_fee_share`. Their `create_amm_config` arguments do match
  the source **[verified]**.

### B7. CORS

Per `docs/CREKK-DEPLOYMENT-RECEIPT.md`, Caddy answers CORS only for listed
origins. Any UI origin must be added to the Caddy config on the server. That
is a server configuration change and needs your approval.

### B8. Wallets on a custom cluster [unverified]

- Browser wallets such as Phantom simulate against their own network, so
  previews and warnings may be wrong or signing may be refused.
- The UI sends through its own `Connection` after `signAllTransactions`, so
  a wallet that signs without simulating should work.
- Backpack and Solflare custom-RPC support should be tested before choosing a
  wallet set.

### B9. UI SDK version drift [unverified]

- The UI pins `@raydium-io/raydium-sdk-v2@0.1.139-alpha`; the current release
  is `0.2.74-alpha`.
- The 2026 CLMM adds limit orders and dynamic fees. It carves them out of the
  former padding (`PoolState::LEN` is still 1544 and `TickArrayState` still
  10240 bytes), so old decoders probably still parse pools.
- Quotes from the old SDK will ignore limit-order liquidity, though. Either
  upgrade the UI's SDK or keep limit orders and dynamic fees unused.

### Decisions needed before execution

1. SOL strategy: B1 (a), (b) or (c).
2. Admin key: the treasury `D88qwUFs75jLzVD9noGp8nyPEw4yqqvco3oMrRote2wa` or
   a dedicated admin keypair. This plan writes the treasury as a placeholder.
3. Fee owners: protocol, fund and creator-fee wallets, plus the other
   secondary authorities in §3.2 and §4.2.
4. Program addresses: random or vanity (`solana-keygen grind`).
5. Fee tiers to create (proposal in §7 phase 5).
6. Position NFT metadata URI (B2 side note).
7. UI approach (B3), where the UI is built and hosted, and its origin (B7).
   Node is not installed on the server, and "programs are built on the server"
   does not say where JS builds run.
8. Whether `npm install` plus running TypeScript scripts on the Mac is
   acceptable under the "no local builds" rule. These scripts compile no
   programs.

---

## 2. crekk facts used by this plan (verified 2026-10-09, read-only)

`getGenesisHash` = `3E5sqjXQ2FKbGGEqmwbrhYwynrjUGwhNJUvQcU5t5q6P`;
`getVersion` = `solana-core 4.3.0`, feature-set `3383571666`; slot ≈ 2.31M.

Program presence (`getAccountInfo`, programdata decoded for loader-v3 programs):

| Program | Address | Present | Owner / loader | ELF SBPF version | Notes |
|---|---|---|---|---|---|
| SPL Token | `TokenkegQfeZyiNwAJbNbGKPFXCWuBvf9Ss623VQ5DA` | yes, executable | BPFLoaderUpgradeable, programdata `3gvYRK…`, authority none | v0 (`e_flags=0`) | ELF bytes identical to current mainnet programdata (p-token/pinocchio build) |
| Token-2022 | `TokenzQdBNbLqP5VEhdkAS6EPFLC1PHnBqCXEpPxuEb` | yes, executable | BPFLoaderUpgradeable, programdata `DoU57A…`, authority none | v0 | binary string `token-2022-v7.0.0`; 506,941 B (mainnet is 1,382,061 B, a different build) |
| Associated Token Account | `ATokenGPvbdGVxr1b2hvZbsiqW5xWH25efTNsLJA8knL` | yes, executable | BPFLoader2 | v0 | supports Token-2022 (error strings present) |
| Memo v2 | `MemoSq4gqABAXKb96qnH8TysNcWxMyWCqXgDLGmfcHr` | yes, executable | BPFLoader2 | v0 | used by CLMM `swap_v2`/`decrease_liquidity_v2`, cp-swap `withdraw` |
| Memo v1 | `Memo1UhkJRfHyvLMcVucJwxXeuD728EqVDDwQDxFMNo` | yes, executable | BPFLoader1 (deprecated loader; "disable the deprecated BPF loader" feature active) | v0 | not needed |
| Metaplex Token Metadata | `metaqbxxUerdq28cj1RbAWkYQm3ybzjb6a8bt518x1s` | **no** | n/a | n/a | see B2 |
| Address Lookup Table | `AddressLookupTab1e1111111111111111111111111` | yes | BPFLoaderUpgradeable (core BPF) | v0 | |
| Loader v4 | `LoaderV411111111111111111111111111111111111` | **no account** (feature `LoaderV4WasAbandoned…` shows active) | n/a | n/a | use BPFLoaderUpgradeable |
| SPL native mint | `So11111111111111111111111111111111111111112` | **no** | n/a | n/a | see B1 |
| Token-2022 native mint | `9pan9bMn5HatX4EJdBwg9VgCa7Uz5HL8N1m5D3NdXejP` | **no** | n/a | n/a | creatable via `CreateNativeMint` (B1 b) |
| Raydium mainnet IDs (`CAMM…`, `CPMM…`) | n/a | no | n/a | n/a | expected; we deploy under new IDs |
| Model mint | `DxNXApfiPXYcobrM3NsePAXMDYyaPgB8jfK4yc9ichat` | yes | Token-2022, 6 decimals, supply 0, mint authority treasury, no freeze authority | n/a | extensions `metadataPointer` and `tokenMetadata` are both on the AMMs' allow-lists, so no support-mint account is needed |

Runtime gating **[verified]**:

- Features `5cC3foj7…` (SBPF v3 deploy and execute) and `B8JJXCy5…`
  (SIMD-0500: disable v0/v1/v2 deployment) are active.
- `TestFeature1…` (disable v0 execution) and `TestFeature2…` (re-enable v0
  execution) are both active, so v0 programs such as SPL Token still execute.
  Code: `/root/agave-crekk/syscalls/src/lib.rs:334-340` (execution range) and
  `program-runtime/src/deploy.rs:24-31` (deploy range narrowed to V3).
- Also active: SIMD-0268 (CPI nesting 8), SIMD-0339 (CPI account infos),
  SIMD-0160 (static instruction limit), SIMD-0385 (transaction v1) and
  direct mapping.

Economics **[verified]**:

- Rent is 6,960 lamports/byte with the standard 128-byte overhead
  (`getMinimumBalanceForRentExemption(0)` = 890,880).
- A sampled treasury loader transaction at slot 2,317,750 paid a 5,000-lamport
  fee for one signature.
- `getBlockTime` tracks wall clock, which matters because CLMM `create_pool`
  requires `block_timestamp > open_time`.
- Coordination note: the treasury was signing BPFLoaderUpgradeable
  transactions while this research ran (slot 2,317,750). Coordinate with any
  other deploy in progress.

Server toolchain **[verified]**: `rustc 1.97.1`, `cargo 1.97.1`,
`cargo-build-sbf 4.3.0` (platform-tools v1.57, rustc 1.95.0, default
`--arch v0`, so `--arch v3` must be passed). It also has `llvm-readelf` and
`llvm-objdump` under `~/.cache/solana/v1.57/platform-tools/llvm/bin/`. The
machine has 48 cores and 62 GB RAM, and `/` has 65 GB free (71% used).

Reference v3 ELF on the server: `/root/sea_chat_inference.so` has
`Flags: 0x3`, an R `LOAD` at vaddr `0x0` and an E `LOAD` at `0x100000000`.

---

## 3. raydium-clmm (commit `ed1eb41`)

### 3.1 Version and build

- Anchor `1.0.2` and Solana `3.1.10` per `clmm:Anchor.toml:1-3`, and the
  `solanafoundation/anchor:v1.0.2` image in `clmm:docker-compose.yml`. The
  README is stale: it says rustc 1.86 and Anchor 0.32.1 (`clmm:README.md:5-29`).
- Crate `raydium-clmm` at `programs/amm`, `crate-type = ["cdylib","lib"]`. It
  depends on `anchor-lang =1.0.2` (`init-if-needed`) and `anchor-spl =1.0.2`
  (`metadata`, `memo`). It also has a git dependency on
  `uint` from `raydium-io/parity-common`, so the server needs GitHub access.
- The lockfile has `solana-program 3.0.0`, `spl-token-2022 11.0.0` and
  `mpl-token-metadata 5.1.2-alpha.2`.
- Features (`clmm:programs/amm/Cargo.toml`):
  - `devnet`: Raydium devnet IDs.
  - `localnet`: admin from env `CLMM_LOCALNET_ADMIN`.
  - `paramset`: reward periods of 1-2 h instead of 7-90 d
    (`clmm:programs/amm/src/states/pool.rs:25-36`).
  - Also `enable-log`, `client`, `no-entrypoint`, `cpi`, `no-log-ix-name` and
    `idl-build`.
- Upstream build: `anchor build`. crekk build: `cargo-build-sbf --arch v3`
  (§7 phase 2).
- Mainnet programdata is 1,700,205 bytes (`CAMM…`, SBPF v0) **[verified]**.
  The v3 size is unknown.

### 3.2 Hardcoded keys (all must be reviewed; mainnet branch shown)

| Constant | File:line | Mainnet value | Role | crekk value |
|---|---|---|---|---|
| `declare_id!` | `programs/amm/src/lib.rs:24-27` | `CAMMCzo5YL8w4VFF8KVHrK22GGUsp5VTaW7grrKgrWqK` | program ID; Anchor rejects any other program_id | new program keypair pubkey |
| `admin::ID` | `lib.rs:29-42` | `GThUX1Atko4tqhN2NaiTazWSeFWMuiUvfFnyJyUghFMJ` | signer for `create_amm_config`, `update_amm_config`, `create/update_dynamic_fee_config`, `update_pool_status`, `create/update_operation_account`, `transfer_reward_owner`, `close_protocol_position`; alternate signer for fee collection, reward funder checks, support-mint and permission PDAs | treasury (placeholder, decision 2) |
| `limit_order_admin::ID` | `lib.rs:44-50` | `Ray8HHtixhL9zvnokMyELCVGp622PDPJj96zcVC9RWp` | may settle or close any limit order | our ops key |
| `collect_lamports::ID` | `lib.rs:52-58` | `Ray9LdYRLXsHzL8pr3Ceahfiz8MsS2pZagzHo1ckdfJ` | `collect_excess_lamports` wallet | our ops key |
| `fund_fee_owner::ID` | `lib.rs:60-66` | `FundHfY8oo8J9KYGyfXFFuQCHe7Z1VBNmsj84eMcdYs4` | written into each new AmmConfig `fund_owner` (`instructions/admin/create_amm_config.rs:55`) | our fee wallet |
| `protocol_fee_owner::ID` | `lib.rs:68-74` | `projjosVCPQH49d5em7VYS7fJZzaqKixqKtus7yk416` | written into AmmConfig `owner` (`create_amm_config.rs:47`) | our fee wallet |
| `permission_pda_admin::ID` | `instructions/admin/create_permission_pda.rs:6-12` | `RayzVBPm6p6xtG7fU3KX4k44UexK4NjewDk2QCwoLqa` | create or close permission PDAs for permissioned pools | our ops key |
| `create_support_mint_associated_owner::ID` | `instructions/admin/create_support_mint_associated.rs:7-13` | `RayVyjyJQz9vAi126A4sGexKnSU1XeZaHTRcM1mZMPY` | allow-lists Token-2022 mints with otherwise unsupported extensions | our ops key |
| `frozen_position_nft_authorities::IDS` | `util/token.rs:26-34` | `[2Yq4T3mPNfjtEyTxSbRjRKqLf1pwbTasuCQrWe6QpM7x]` | position NFTs are frozen if a pool mint's freeze authority is listed | harmless to keep; replace if desired |

Also patch, outside the constants: the security.txt block (`lib.rs:13-22`) if
B5(ii) bites, and the position NFT URI (`instructions/open_position.rs:799-808`)
if wanted.

### 3.3 Accounts and configuration that must exist

PDA seeds are in `clmm:programs/amm/src/states/*.rs`. Sizes come from the
`LEN` constants, and rent from crekk `getMinimumBalanceForRentExemption`.

| Account | Created by | Seeds | Size (B) | Rent (SOL) |
|---|---|---|---|---|
| AmmConfig (one per fee tier) | `create_amm_config(index, tick_spacing, trade_fee_rate, protocol_fee_rate, fund_fee_rate)`, admin only | `["amm_config", index.to_be_bytes()]` | 117 | 0.0017052 |
| PoolState | `create_pool(sqrt_price_x64, open_time)` | `["pool", amm_config, mint0, mint1]` (mint0 < mint1) | 1,544 | 0.01163712 |
| Token vaults (×2) | `create_pool` | `["pool_vault", pool, mint]` | 165 (SPL) / ≥170 (T22) | 0.00203928 / 0.00207408 |
| ObservationState (oracle) | `create_pool` | `["observation", pool]` | 4,483 | 0.03209256 |
| TickArrayBitmapExtension | `create_pool` | `["pool_tick_array_bitmap_extension", pool]` | 1,832 | 0.0136416 |
| TickArrayState (per 60-tick window used) | `open_position*` / `increase_liquidity*` | `["tick_array", pool, start_index.to_be_bytes()]` | 10,240 | 0.07216128 |
| PersonalPositionState | `open_position*` | `["position", nft_mint]` | 281 | 0.00284664 |
| Position NFT mint and ATA (Token-2022 path) | `open_position_with_token22_nft` | keypair / ATA | ≈441 (est.) / 170 | ≈0.00396 (est.) / 0.00207408 |
| OperationState (reward whitelist), optional | `create_operation_account`, admin | `["operation"]` | 3,529 | 0.02545272 |
| SupportMintAssociated, optional | `create_support_mint_associated` | `["support_mint", mint]` | 105 | 0.00162168 |
| DynamicFeeConfig, optional | `create_dynamic_fee_config`, admin | `["dynamic_fee_config", …]` | 88 | 0.00150336 |
| Permission PDA (permissioned pools), optional | `create_permission_pda` | `["permission", …]` | 280 | 0.00283968 |

- Validation in `create_amm_config`: `trade_fee_rate < 1_000_000`,
  `protocol + fund ≤ 1_000_000`, `tick_spacing ≤ 1000`
  (`instructions/admin/create_amm_config.rs:40-45`, `states/config.rs:6-8`).
- Mint support (`util/token.rs:436-461`): any SPL Token mint is accepted.
  Token-2022 mints are accepted only with extensions from TransferFeeConfig,
  MetadataPointer, TokenMetadata, InterestBearingConfig and ScaledUiAmount,
  unless a SupportMintAssociated account exists.

### 3.4 Dependencies on other programs

| Program | Needed by | crekk |
|---|---|---|
| SPL Token, Token-2022 | all token ops (`Program<Token>`, `Program<Token2022>`, `Interface<TokenInterface>`) | present |
| Associated Token Account | position NFT ATA | present |
| Memo v2 | `swap_v2` (`instructions/swap_v2.rs:61`), `decrease_liquidity_v2` (`instructions/decrease_liquidity_v2.rs:74`) | present |
| Metaplex Token Metadata | `open_position`, `open_position_v2` (hard requirement, B2) | **absent** |
| System, Rent sysvar | init | present |

### 3.5 Exact changes to redeploy under our IDs

1. Generate the program keypair on the Mac and put its pubkey in `declare_id!`
   in the non-`devnet` branch (`lib.rs:27`).
2. Replace every constant in §3.2 in the non-`devnet` branch.
3. Build without `devnet` or `localnet`.
4. Optionally strip `security_txt!` (B5) and patch the NFT URI.
5. In the SDK and UI, pass the new program ID explicitly (§5, §6).

---

## 4. raydium-cp-swap (commit `b3187ae`)

### 4.1 Version and build

- Anchor `1.0.2` and Solana `3.1.10` (`cpswap:Anchor.toml:1-3`). The README
  uses rustc 1.91.0, Solana 3.1.10 and Anchor 1.0.2 (`cpswap:README.md:14-39`).
- Crate `raydium-cp-swap` `0.2.0` at `programs/cp-swap`. It depends on
  `anchor-lang =1.0.2` (`init-if-needed`, `event-cpi`) and `anchor-spl =1.0.2`
  (`memo`, `metadata`).
- No cp-swap instruction takes a Metaplex account. **[verified]** by grep: no
  `Metadata` in `instructions/`.
- Features: `devnet`, `localnet` (`CPSWAP_LOCALNET_ADMIN`), `enable-log`,
  `client`, `no-entrypoint`, `cpi`, `no-log-ix-name`, `idl-build`.
- Mainnet programdata is 793,869 bytes (`CPMM…`, SBPF v0) **[verified]**.

### 4.2 Hardcoded keys

| Constant | File:line | Mainnet value | Role | crekk value |
|---|---|---|---|---|
| `declare_id!` | `programs/cp-swap/src/lib.rs:22-25` | `CPMMoo8L3F4NbTegBCKVNunggL7H1ZpdTHKxQB5qKP1C` | program ID | new program keypair pubkey |
| `admin::ID` | `lib.rs:27-40` | `GThUX1Atko4tqhN2NaiTazWSeFWMuiUvfFnyJyUghFMJ` | `create_amm_config`, `update_amm_config`, `update_pool_status`; alternate for fee collection, permission, creator-fee-share, support-mint | treasury (placeholder) |
| `create_pool_fee_reveiver::ID` (sic) | `lib.rs:42-48` | `DNXgeM9EiiaAbaWvwjHj9fQQLAX5ZsfHyvmYUNRAdNC8` | **address of a token account**, enforced by `address =` on `initialize` and `initialize_with_permission` (`instructions/initialize.rs:130-135`) | a token account we create (any mint) at a keypair we generate; with `create_pool_fee = 0` it is only deserialized (B1) |
| `collect_lamports::ID` | `lib.rs:50-56` | `RayGkhY93thaTgCv98sx1pNLgBHhJDxWUeZXp4bjmnp` | `collect_excess_lamports` | ops key |
| `fund_fee_owner::ID` | `lib.rs:58-64` | `FUNDduJTA7XcckKHKfAoEnnhuSud2JUCUZv6opWEjrBU` | AmmConfig `fund_owner` (`instructions/admin/create_config.rs:50`) | fee wallet |
| `protocol_fee_owner::ID` | `lib.rs:66-72` | `ProCXqRcXJjoUd1RNoo28bSizAA6EEqt9wURZYPDc5u` | AmmConfig `protocol_owner` (`create_config.rs:42`) | fee wallet |
| `shared_creator_fee_owner::ID` | `lib.rs:74-80` | `RayRrPVNAg3hTPa1yfZiR49FqCpkmiLaP4yWsVBnoBZ` | declared; no other reference under `programs/` (grep) | replace for hygiene |
| `create_creator_fee_share_owner::ID` | `instructions/admin/create_creator_fee_share.rs:7-13` | `RayFfEhJHWToYRsr8sjVZZkdddBeYxyJazDitpdE7zJ` | create or close CreatorFeeShare | ops key |
| `create_permission_pda_owner::ID` | `instructions/admin/create_permission_pda.rs:6-12` | `RayqjDRsNEFuPcDE4JpEScwJvwusmHYuNZ3MgET4D7U` | permissioned pool creation PDAs | ops key |
| `create_support_mint_associated_owner::ID` | `instructions/admin/create_support_mint_associated.rs:7-13` | `Rayv2LG4tFSMizZhMP8aSUYxDPjV8qJtx2NQY9RKYZy` | Token-2022 mint allow-list | ops key |

### 4.3 Accounts and configuration

| Account | Created by | Seeds | Size (B) | Rent (SOL) |
|---|---|---|---|---|
| AmmConfig | `create_amm_config(index, trade_fee_rate, protocol_fee_rate, fund_fee_rate, create_pool_fee, creator_fee_rate)`, admin only | `["amm_config", index.to_be_bytes()]` | 236 | 0.00253344 |
| Pool authority (no data) | n/a | `["vault_and_lp_mint_auth_seed"]` (`lib.rs:82`) | n/a | n/a |
| PoolState | `initialize(init_amount_0, init_amount_1, open_time)` | `["pool", amm_config, token0, token1]` or a signer keypair | 637 | 0.0053244 |
| LP mint (SPL Token, 9 decimals) | `initialize` | `["pool_lp_mint", pool]` | 82 | 0.0014616 |
| Vaults (×2) | `initialize` | `["pool_vault", pool, mint]` | 165 / ≥170 | 0.00203928 / 0.00207408 |
| ObservationState | `initialize` | `["observation", pool]` | 4,075 | 0.02925288 |
| Creator LP ATA | `initialize` | ATA | 165 | 0.00203928 |
| Pool-fee receiver token account | us, before first pool | keypair (patched into `create_pool_fee_reveiver`) | 165 | 0.00203928 |

- `create_amm_config` asserts `trade + creator < 1_000_000`,
  `protocol ≤ 1_000_000`, `fund ≤ 1_000_000` and `fund + protocol ≤ 1_000_000`
  (`lib.rs:106-109`; denominator in `curve/fees.rs:3`).
- `initialize` permanently locks 100 LP (`instructions/initialize.rs:299`).
- Mint support uses the same allow-list as CLMM (`utils/token.rs:335-360`).

### 4.4 Exact changes

1. Generate the program keypair and the pool-fee-receiver keypair on the Mac.
2. Patch all §4.2 constants in the non-`devnet` branch.
3. Build without features.
4. Create configs with `create_pool_fee = 0`.
5. Before the first pool, create the fee-receiver token account at the
   patched address.

---

## 5. SDK v2 (`@raydium-io/raydium-sdk-v2`, commit `e2e8bcd`, npm `0.2.74-alpha`)

### 5.1 Pointing at custom program IDs and cluster

- There is no global program-ID switch. The constants in
  `sdk:src/common/programId.ts:20,29-31,47-83` (mainnet) and `:87-122`
  (`DEVNET_PROGRAM_ID`) are defaults used by the demos. The core builders take
  the ID per call:
  - `cpmm.createPool({ programId, poolFeeAccount, feeConfig, … })`
    (`sdk:src/raydium/cpmm/type.ts:11-34`)
  - `clmm.createPool({ programId, ammConfig, … })`
    (`sdk:src/raydium/clmm/type.ts:288-302`, `ClmmConfigInfo` at `:33-42`)
- Pools read from RPC carry `programId` = the account owner
  (`sdk:src/raydium/cpmm/cpmm.ts:100-112`). Swap, deposit and position
  builders then use `poolInfo.programId`.
- PDA helpers take the program ID: `getCpmmPdaAmmConfigId(programId, index)`,
  `getPdaPoolAuthority(programId)` (`sdk:src/raydium/cpmm/pda.ts:14-21`) and
  `getPdaAmmConfigId(programId, index)` (`sdk:src/raydium/clmm/libraries/pda.ts:21`).
- `cluster` is only `'mainnet' | 'devnet'` (`sdk:src/raydium/raydium.ts:28,119`). It
  selects the API host (`sdk:src/api/api.ts:71`) and the lookup-table cache
  (`sdk:src/common/txTool/txTool.ts:524-528`). On crekk use the default
  `'mainnet'` and override `urlConfigs`.
- Lookup tables: if Raydium's mainnet LUT `AcL1Vo8o…` is missing, V0 building
  falls back to an empty cache (`sdk:src/common/txTool/lookupTable.ts:52-65`),
  so V0 and LEGACY both work without LUTs. Our own LUT can be passed via
  `lookupTableCache`/`lookupTableAddress` **[unverified on crekk]**.

### 5.2 Hosted API dependency and how to work without it

API defaults are `API_URLS.BASE_HOST = https://api-v3.raydium.io` and
`SWAP_HOST = https://transaction-v1.raydium.io` (`sdk:src/api/url.ts:1-81`).

| SDK call | Uses API? | crekk-safe alternative |
|---|---|---|
| `Raydium.load` | `fetchAvailabilityStatus` is skipped by default (`disableFeatureCheck ?? true`); `token.load()` hits `/mint/list` and the Jupiter list unless `disableLoadToken: true` (`sdk:src/raydium/raydium.ts:158-184`) | `disableLoadToken: true, disableFeatureCheck: true` |
| chain time | `/main/chain-time`; on failure falls back to `Date.now()` (`raydium.ts:225-238, 289-300`) | point `urlConfigs.BASE_HOST` at a stub or fail-fast host, short `apiRequestTimeout` |
| `api.getClmmConfigs` / `getCpmmConfigs` | yes (`sdk:src/api/api.ts:135-148`) | build `ClmmConfigInfo` / `ApiCpmmConfigInfo` by hand from on-chain values |
| `cpmm.getPoolInfoFromRpc`, `clmm.getPoolInfoFromRpc` | no, RPC only (`cpmm.ts:217`, `clmm.ts:3232`) | use these |
| `cpmm.getCpmmPoolKeys`, `clmm.getClmmPoolKeys`, `api.fetchPoolById` | yes (`cpmm.ts:82-84`, `clmm.ts:101-103`) | avoid; use `getPoolInfoFromRpc` |
| `token.getTokenInfo(mint)` | API `/mint/ids` first, then RPC (`sdk:src/raydium/token/token.ts:111-146`) | pass `{address, decimals, programId}` objects directly, as the demo comment suggests |
| limit-order close/settle helpers | `api.fetchPoolById` (`clmm.ts:2180, 2253, 2349, 2445`) | avoid, or patch |
| `clmm.getWhiteListMint` | RPC; returns `[]` if no operation account (`clmm.ts:3053-3058`) | fine |

### 5.3 Recommended SDK settings for crekk (sketch, [unverified])

```ts
const connection = new Connection('https://rpc-model.staccpad.fun', {
  wsEndpoint: 'wss://rpc-model.staccpad.fun', commitment: 'confirmed' })
const raydium = await Raydium.load({
  connection, owner /* test wallet Keypair loaded from a JSON file, not inline */,
  cluster: 'mainnet', disableLoadToken: true, disableFeatureCheck: true,
  blockhashCommitment: 'confirmed', apiRequestTimeout: 2_000,
  urlConfigs: { BASE_HOST: '<crekk API shim or fail-fast host>' },
})
const txVersion = TxVersion.LEGACY // or V0; both accepted by crekk
```

Flows to use (all RPC-only):

- CPMM: `raydium.cpmm.createPool`, then `raydium.cpmm.getPoolInfoFromRpc`,
  then `CurveCalculator.swapBaseInput` plus `raydium.cpmm.swap`. The pattern
  is in the RPC branch of `raydium-sdk-V2-demo/src/cpmm/swap.ts:31-60`.
- CLMM: `raydium.clmm.createPool`, then `raydium.clmm.openPositionFromBase({ …, nft2022: true })`
  (B2), then `raydium.clmm.getPoolInfoFromRpc` plus `PoolUtils.computeAmountOutFormat`
  and `raydium.clmm.swap`. Patterns are in demo `src/clmm/createPosition.ts`
  (RPC branch, `nft2022: true` at line 109) and `src/clmm/swap.ts`.
- Do not use SOL or WSOL paths (`useSOLBalance: false`), per B1.

---

## 6. UI (`raydium-io/raydium-ui-v3-public`, commit `045a2a9`)

### 6.1 Which repository

The `raydium-ui-v3` name returns "Could not resolve to a Repository". The
open-source UI is `raydium-ui-v3-public`: Next.js `13.3.1`, static
`next build && next export`, Chakra, zustand, Sentry. It is built against
SDK `0.1.139-alpha`.

### 6.2 Configuration points

| Setting | Where | crekk change |
|---|---|---|
| Program IDs | `ui:src/store/useAppStore.ts:143` `programIdConfig: ALL_PROGRAM_ID`; runtime override `setProgramIdConfigAct` (`:300`) | override `CLMM_PROGRAM_ID`, `CREATE_CPMM_POOL_PROGRAM`, `CREATE_CPMM_POOL_AUTH` (PDA `["vault_and_lp_mint_auth_seed"]` under the new ID), `CREATE_CPMM_POOL_FEE_ACC` (used at `ui:src/store/useLiquidityStore.ts:368`) |
| API hosts | `useAppStore.ts:142` `urlConfigs: API_URLS`; override `setUrlConfigAct` (`:297`) | point at the crekk shim (B3 a), or remove the calls (B3 b) |
| RPC | `fetchRpcsAct` loads `/main/rpcs` (`useAppStore.ts:302-339`, triggered from `ui:src/hooks/app/useInitConnection.ts:123-128`) | shim returns `[{name, url:'https://rpc-model.staccpad.fun', ws:'wss://rpc-model.staccpad.fun', …}]`, or hardcode |
| SDK init / cluster | `Raydium.load({… cluster: rpcEndpoint === clusterApiUrl('devnet') ? 'devnet' : 'mainnet', disableFeatureCheck: true …})` (`useAppStore.ts:185-199`); token list is loaded (no `disableLoadToken`) | crekk is treated as `'mainnet'`; the token list needs the shim or `disableLoadToken` |
| Tx version | `txVersion: TxVersion.V0` (`useAppStore.ts:156`) | fine |
| CLMM position NFT | `openPositionFromBase({… nft2022: true })` (`ui:src/store/useClmmStore.ts:302-316`) | fine (avoids Metaplex) |
| Pool creation configs | `raydium.api.getClmmConfigs()` (`useClmmStore.ts:933`), `raydium.api.getCpmmConfigs()` (`useLiquidityStore.ts:651`) | shim `/main/clmm-config`, `/main/cpmm-config` with crekk PDAs |

### 6.3 Hosted endpoints the UI calls

From `ui:src/hooks/**`, `ui:src/store/**` and `ui:src/api/**`:

- **api-v3**:
  - Core: `/main/rpcs`, `/main/version`, `/main/chain-time`, `/main/auto-fee`,
    `/main/info`, `/main/clmm-config`, `/main/cpmm-config`,
    `/main/migrate-lp`, `/main/stake-pools`.
  - Tokens: `/mint/list`, `/mint/ids`, `/mint/price`.
  - Pools: `/pools/info/list-v2`, `/pools/info/ids`, `/pools/info/lps`,
    `/pools/key/ids`, `/pools/line/liquidity`, `/pools/line/position`.
  - Farms: `/farms/info/ids`, `/farms/info/lp`.
- **owner-v1**: farm, lock and IDO positions.
- **transaction-v1**: `/compute/swap-base-in|out` and
  `/transaction/swap-base-in|out` (the whole Swap page).
- **service-v1**: `/send-tx`, `/check-tx`, `/ins-extend`
  (`ui:src/hooks/toast/retryTx.ts:24`, `ui:src/api/txService.ts:17,48`).
- **monitor**: `/event` (`ui:src/api/event.ts:20,43`).
- **Other third parties**: `birdeye-proxy.raydium.io` (charts),
  `dynamic-ipfs.raydium.io` (CPMM lock), Jupiter token list, Sentry, Torque,
  MoonPay, Cloudflare Turnstile and WalletConnect.

The farm, launchpad, AMM v4 and lock features target programs not deployed
on crekk (`FARM_*`, `LAUNCHPAD_*`, `AMM_V4`, `LOCK_*`, `Router`) and should
be hidden.

### 6.4 What hosting needs (after B3 is decided)

1. Patch defaults in `useAppStore.ts` (program IDs, `urlConfigs`, RPC).
2. Implement the chosen B3 option.
3. `yarn build` (static export). The build host is open: Node is absent on
   the server.
4. Serve the static files.
5. Add the UI origin to Caddy CORS (B7).
6. Point explorer links at `https://explorer.solana.com/?cluster=custom&customUrl=…`
   (already CORS-allowed).

---

## 7. Step-by-step plan (to run only after the decisions in §1)

Conventions: `RPC=https://rpc-model.staccpad.fun`. `$TREASURY` is the treasury
keypair path on the Mac. Program sources live on the server under
`/root/raydium-crekk`. Signing happens only on the Mac.

**Phase 0: preflight (read-only).**

1. Re-run the §2 presence checks.
2. Confirm the B1 and B3 decisions.
3. Record the chosen pubkeys in a manifest such as `docs/RAYDIUM-CREKK-KEYS.md`
   (pubkeys only).

**Phase 1: keys (Mac).**

1. Create keypairs with `solana-keygen new -o …` (or `grind`):
   - `raydium-clmm-program.json`
   - `raydium-cpmm-program.json`
   - `cpmm-pool-fee-receiver.json`
   - an ops key, if the secondary authorities are not the treasury
   - a test-trader wallet
2. Only the pubkeys go to the server.
3. Note: `cargo-build-sbf` writes a random `target/deploy/*-keypair.json` on
   the server. Ignore it and never deploy with it.

**Phase 2: source and build (server; programs are built only here).**

```bash
ssh root@188.214.129.187
export PATH=$HOME/.cargo/bin:$PATH
mkdir -p /root/raydium-crekk && cd /root/raydium-crekk
git clone https://github.com/raydium-io/raydium-clmm && git -C raydium-clmm checkout ed1eb41519d5355755f7df52b43fa9610938b60b
git clone https://github.com/raydium-io/raydium-cp-swap && git -C raydium-cp-swap checkout b3187ae53a1b95a201f855a59024a12ca8f5b51a
# apply the constant patches from §3.2 / §4.2 (commit them on a `crekk` branch, ideally pushed to a fork)
cargo-build-sbf --manifest-path raydium-clmm/programs/amm/Cargo.toml --arch v3
cargo-build-sbf --manifest-path raydium-cp-swap/programs/cp-swap/Cargo.toml --arch v3
# outputs: raydium-clmm/target/deploy/raydium_clmm.so, raydium-cp-swap/target/deploy/raydium_cp_swap.so
```

Checks before leaving the server:

1. Run `~/.cache/solana/v1.57/platform-tools/llvm/bin/llvm-readelf -h -l <so>`.
   It must show `Flags: 0x3`, an R `LOAD` at `0x0` and an E `LOAD` at
   `0x100000000`, matching `/root/sea_chat_inference.so`. Anything else
   means B5(ii) applies: strip `security_txt!` and rebuild.
2. Grep `llvm-objdump -s` output for each new program ID to confirm
   `declare_id` was patched.
3. Run `sha256sum`.

If compilation fails on rustc 1.95 (B5 i), stop and report; do not change
toolchains without approval. Passing `-- --locked` to keep `Cargo.lock` is
recommended **[unverified flag pass-through]**.

**Phase 3: transfer (Mac).** `scp` both `.so` files to the Mac and compare
`shasum -a 256` with the server values.

**Phase 4: deploy (Mac, treasury as payer and upgrade authority).**

```bash
solana program deploy raydium_clmm.so --url $RPC --keypair $TREASURY --fee-payer $TREASURY \
  --program-id raydium-clmm-program.json --upgrade-authority $TREASURY \
  --max-len <bytes, e.g. 2x the .so size> --output json
solana program deploy raydium_cp_swap.so --url $RPC --keypair $TREASURY --fee-payer $TREASURY \
  --program-id raydium-cpmm-program.json --upgrade-authority $TREASURY \
  --max-len <bytes> --output json
solana program show <CLMM_ID> --url $RPC   # expect Authority = treasury, ProgramData present
```

- The local CLI is `solana-cli 4.3.0-rc.1`. It verifies the ELF against the
  cluster feature set unless `--skip-feature-verify` is given, so a v3 problem
  should be caught before any write.
- Write transactions go to the TPU by default (QUIC TPU is advertised);
  `--use-rpc` is the fallback.

**Phase 5: configs (Mac, admin signer).**

Instruction encoding (Anchor; both programs use discriminator
`[137,52,237,212,215,117,108,104]` for `create_amm_config`). Arguments are
borsh little-endian, while the PDA seed uses `index.to_be_bytes()`. Accounts
are `owner` (admin, signer, writable), `amm_config` (PDA, writable) and
`system_program`.

- CLMM args: `u16 index, u16 tick_spacing, u32 trade_fee_rate, u32 protocol_fee_rate, u32 fund_fee_rate`.
- CPMM args: `u16 index, u64 trade_fee_rate, u64 protocol_fee_rate, u64 fund_fee_rate, u64 create_pool_fee (=0), u64 creator_fee_rate`.
- Tooling: either `@anchor-lang/core` with the `raydium-idl` JSON (its
  `address` replaced by the crekk ID), or a 30-line `@solana/web3.js` script
  using the encoding above.

Proposed tiers, mirroring mainnet values read from `api-v3.raydium.io/main/clmm-config`
and `/main/cpmm-config` on 2026-10-09 (denominator 1,000,000):

| Program | index | trade fee | tick spacing | protocol | fund | create_pool_fee | creator fee |
|---|---|---|---|---|---|---|---|
| CLMM | 4 | 100 (0.01%) | 1 | 120000 | 40000 | n/a | n/a |
| CLMM | 5 | 500 (0.05%) | 1 | 120000 | 40000 | n/a | n/a |
| CLMM | 1 | 2500 (0.25%) | 60 | 120000 | 40000 | n/a | n/a |
| CLMM | 3 | 10000 (1%) | 120 | 120000 | 40000 | n/a | n/a |
| CPMM | 0 | 2500 (0.25%) | n/a | 120000 | 40000 | **0** (mainnet 150000000) | 0 or 500 (mainnet 500) |

Verify each config by decoding the account.

**Phase 6: test tokens and fee receiver (Mac).**

1. Fund the test wallet from the treasury, or with `requestAirdrop` at 1 SOL
   per request and 2 SOL/hour.
2. Create two SPL mints: `spl-token create-token --decimals 6 --url $RPC`.
   `spl-token-cli 5.6.1` is installed on the Mac.
3. Create ATAs and mint test supply.
4. Create the CPMM pool-fee-receiver token account at the patched address:
   `spl-token create-account <MINT> cpmm-pool-fee-receiver.json --owner <fee wallet> --url $RPC`.
5. Using the model mint `DxNX…ichat` instead of a test mint would require
   minting it (the treasury is the authority). That is a separate product
   decision.

**Phase 7: pools (Mac, SDK script, §5.3).**

- CPMM: `raydium.cpmm.createPool({ programId: CPMM_ID, poolFeeAccount: FEE_RECEIVER, mintA, mintB, mintAAmount, mintBAmount, startTime: new BN(0), feeConfig: { id: getCpmmPdaAmmConfigId(CPMM_ID, 0).publicKey.toBase58(), index: 0, tradeFeeRate: 2500, protocolFeeRate: 120000, fundFeeRate: 40000, createPoolFee: '0', creatorFeeRate: … }, associatedOnly: false, ownerInfo: { useSOLBalance: false }, txVersion })`.
- CLMM: `raydium.clmm.createPool({ programId: CLMM_ID, mint1, mint2, ammConfig: { id: getPdaAmmConfigId(CLMM_ID, 1).publicKey, index: 1, tradeFeeRate: 2500, protocolFeeRate: 120000, fundFeeRate: 40000, tickSpacing: 60, fundOwner: '', description: '' }, initialPrice: new Decimal(1), txVersion })`,
  then `openPositionFromBase({ …, nft2022: true })`.
- Record every created address and signature.

**Phase 8: swap verification (Mac).**

1. For each pool, get a quote from `getPoolInfoFromRpc` plus the off-chain
   math and execute `cpmm.swap` / `clmm.swap` in both directions.
2. Check:
   - `getTransaction` has `err: null`, with logs showing the crekk program ID
     and the Memo/Token CPIs.
   - Token balance deltas match the quote within slippage.
   - Pool vault balances and observation state advanced.
   - CU usage is noted.
3. Then exercise CPMM deposit and withdraw, and CLMM increase, decrease and
   close position.
4. Write a receipt such as `docs/RAYDIUM-CREKK-RECEIPT.md` in the style of
   `CREKK-DEPLOYMENT-RECEIPT.md`.

**Phase 9: UI (only after B3 and B7 are decided).** Follow §6.4, then do a
browser test with a wallet confirmed under B8: create pool, add liquidity,
swap and remove.

**Phase 10: hardening.** Keep the treasury as upgrade authority (as
specified). Store the admin and ops keys off-server. Document how to upgrade:
`solana program deploy --program-id <ID> --upgrade-authority $TREASURY`, or
use a buffer and `solana program upgrade`.

---

## 8. Cost estimates (crekk rent, 6,960 lamports/byte + 128 B overhead)

| Item | Basis | SOL |
|---|---|---|
| CLMM programdata at the mainnet size (1,700,205 B incl. 45-B header) | rent-exempt minimum | 11.8343 |
| CLMM programdata with 2× headroom (3,400,365 B) | `--max-len` 2× | 23.6674 |
| CPMM programdata at the mainnet size (793,869 B) | rent-exempt minimum | 5.5262 |
| CPMM programdata with 2× headroom (1,587,693 B) | `--max-len` 2× | 11.0512 |
| Program accounts (2 × 36 B) | rent | 0.0023 |
| Deploy write fees | ≈2,500 write txs × 5,000 lamports (≈1 KB/tx, estimate) | ≈0.0125 |
| Deploy buffers | each temporarily holds about its program's exact-size rent; the loader returns it when the buffer is consumed **[unverified mechanics]** | ≈11.8 (CLMM) / ≈5.5 (CPMM); ≈17 if both run at once |
| CLMM AmmConfig ×4 | 117 B each | 0.0068 |
| CPMM AmmConfig ×1 | 236 B | 0.0025 |
| CPMM pool-fee-receiver token account | 165 B | 0.0020 |
| One CLMM pool (pool + observation + bitmap + 2 SPL vaults) | §3.3 | ≈0.0614 |
| One CLMM position (2 tick arrays worst case + position + NFT mint est. + NFT ATA) | §3.3 | ≈0.153 |
| One CPMM pool (pool + observation + LP mint + 2 vaults + creator LP ATA) | §4.3 | ≈0.0422 |
| Two test mints + one holder's ATAs | 82 B / 165 B | ≈0.007 |

The v3 `.so` sizes are unknown until built; mainnet v0 sizes are the proxy.
The total with 2× headroom is about **35 SOL**, plus about 17 SOL of buffer
rent during deploys (returned). This is negligible against the ~2B-SOL
treasury. Everything except fees is rent and recoverable if accounts are
closed.

---

## 9. Open questions and unverified items

1. Decisions §1 (1-8).
2. B5: Does the Anchor 1.0.2 crate graph compile on platform-tools v1.57
   (rustc 1.95.0) with `--arch v3`? Does `.security.txt` keep the ELF within
   the v3 two-segment rule? How large are the v3 binaries? (First server
   build.)
3. Does `cargo-build-sbf 4.3.0` forward `-- --locked` to cargo?
4. Behavior under crekk's direct mapping and raised compute caps, for
   swap-heavy CLMM paths that cross many tick arrays. (Phase 8.)
5. Token-2022 v7 on crekk for CLMM position NFTs (metadata pointer and
   metadata init) and for `CreateNativeMint` (if B1 b). Simulate first.
6. UI with SDK `0.1.139-alpha` against the 2026-09 program, versus upgrading
   the UI to `0.2.74-alpha`. API differences between the two SDK lines were
   not reviewed.
7. Which wallets sign crekk transactions cleanly (B8).
8. Whether the `raydium-idl` JSONs (2026-05-18) are acceptable for admin
   scripts, or whether Anchor CLI 1.0.2 should be installed on the server to
   generate IDLs from the exact commits. Installing it is a server change.
9. Default-feature behavior: `paramset` (short reward periods) is useful for
   testing farms and rewards but changes production constants. Off unless
   requested.
10. The CLMM position NFT metadata URI (Raydium host) and the
    `frozen_position_nft_authorities` list: keep or patch.
11. Not covered: Raydium AMM v4 (OpenBook-based), farms, launchpad, lock
    programs and the `Router` program. The UI references them; they are not
    part of this deployment.

---

## 10. Sources

- CLMM:
  - <https://github.com/raydium-io/raydium-clmm/blob/ed1eb41519d5355755f7df52b43fa9610938b60b/programs/amm/src/lib.rs#L13-L74>
  - `…/programs/amm/src/instructions/admin/create_amm_config.rs#L6-L68`
  - `…/instructions/open_position.rs#L138-L140,L799-L808`
  - `…/instructions/open_position_v2.rs#L123-L125`
  - `…/instructions/open_position_with_token22_nft.rs#L12-L122`
  - `…/instructions/create_pool.rs#L123-L138`
  - `…/util/token.rs#L26-L34,L436-L461`
  - `…/states/{config.rs#L4-L35,pool.rs#L18-L36,L145-L170,oracle.rs#L8-L63,tick_array.rs#L12-L41,tickarray_bitmap_extension.rs#L14-L39,personal_position.rs#L50-L51}`
  - `Anchor.toml#L1-L3`, `README.md#L5-L29`, `package.json`
- cp-swap:
  - <https://github.com/raydium-io/raydium-cp-swap/blob/b3187ae53a1b95a201f855a59024a12ca8f5b51a/programs/cp-swap/src/lib.rs#L11-L117>
  - `…/instructions/initialize.rs#L20-L161,L299,L318-L342`
  - `…/instructions/admin/create_config.rs#L6-L53`
  - `…/instructions/admin/{create_creator_fee_share.rs,create_permission_pda.rs,create_support_mint_associated.rs}#L6-L13`
  - `…/utils/token.rs#L335-L360`, `…/curve/fees.rs#L3`
  - `…/states/{config.rs#L38,pool.rs#L7-L9,L133,oracle.rs#L8-L61}`
  - `Anchor.toml#L1-L3`, `README.md#L14-L39`
- Anchor: <https://github.com/solana-foundation/anchor/blob/v1.0.2/lang/src/accounts/program.rs#L151-L158>
- SDK:
  - <https://github.com/raydium-io/raydium-sdk-V2/blob/e2e8bcd865189c994682a9477ec8eaf1e2da8aaf/src/common/programId.ts#L1-L122>
  - `src/raydium/raydium.ts#L23-L330`
  - `src/api/url.ts#L1-L97`, `src/api/api.ts#L65-L360`
  - `src/raydium/cpmm/{cpmm.ts,type.ts,pda.ts}`
  - `src/raydium/clmm/{clmm.ts,type.ts,instrument.ts,libraries/pda.ts}`
  - `src/raydium/token/token.ts#L111-L146`
  - `src/common/txTool/{lookupTable.ts#L40-L80,txTool.ts#L515-L540}`
  - `src/common/pubKey.ts#L66,L81`
- SDK demo: <https://github.com/raydium-io/raydium-sdk-V2-demo/blob/003d9045830033e5ef4178d6db129d83f93e1c7f/src/config.ts.template#L13-L36>,
  `src/cpmm/{createCpmmPool.ts,swap.ts}`,
  `src/clmm/{createPool.ts,createPosition.ts,swap.ts}`
- UI:
  - <https://github.com/raydium-io/raydium-ui-v3-public/blob/045a2a942711440b85e091ac313378a1e534f102/src/store/useAppStore.ts#L20-L412>
  - `src/hooks/app/useInitConnection.ts#L123-L128`
  - `src/features/Swap/{useSwap.ts#L40-L75,useSwapStore.ts#L121}`
  - `src/store/{useClmmStore.ts#L302-L316,L859-L933,useLiquidityStore.ts#L366-L368,L651}`
  - `package.json`, `next.config.js`
- IDLs: <https://github.com/raydium-io/raydium-idl/tree/e7e0c96fe77bcf6a020b84a44c47a722aac8e359>
- crekk:
  - `docs/CREKK-DEPLOYMENT-RECEIPT.md`
  - server `/root/agave-crekk` (`syscalls/src/lib.rs:334-340`,
    `program-runtime/src/deploy.rs:24-31`, `runtime/src/genesis_utils.rs:502-512`)
  - server crate `solana-sbpf-0.23.0/src/elf.rs`
  - read-only RPC calls: `getAccountInfo`, `getMinimumBalanceForRentExemption`,
    `getVersion`, `getGenesisHash`, `getEpochSchedule`, `getBlockTime`,
    `getSignaturesForAddress`/`getTransaction`, `solana feature status`
- Mainnet reference (read-only): `api.mainnet-beta.solana.com` programdata
  sizes for `CAMM…`, `CPMM…`, Token-2022 and SPL Token; fee tiers from
  `api-v3.raydium.io/main/{clmm,cpmm}-config`.
