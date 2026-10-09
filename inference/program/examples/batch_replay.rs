//! Replays a session's tokens through the batch path (ops 20-25), then the
//! single-position LM head (phases 12 and 13 with v2 blocks), executing the
//! production handlers on the CPU. Compares the K/V cache, activations and the
//! predicted token with a session that the single-position path finished
//! on-chain. Inputs come from dump_accounts.py.
//!
//! cargo run --release --features no-entrypoint --example batch_replay -- \
//!   <dump dir> <program> <registry> <state> <token,token,...>
use sea_chat_inference::{layout::*, process_instruction};
use solana_program::{account_info::AccountInfo, pubkey::Pubkey};
use std::str::FromStr;

fn info(key: Pubkey, signer: bool, data: Vec<u8>, owner: &'static Pubkey) -> AccountInfo<'static> {
    AccountInfo::new(
        Box::leak(Box::new(key)),
        signer,
        true,
        Box::leak(Box::new(1_000_000_000_000)),
        Box::leak(data.into_boxed_slice()),
        owner,
        false,
        0,
    )
}
fn bound(magic: &[u8; 8], size: usize, session: &Pubkey, index: usize, pid: &'static Pubkey) -> AccountInfo<'static> {
    let mut d = vec![0u8; size];
    d[..8].copy_from_slice(magic);
    d[8..40].copy_from_slice(session.as_ref());
    set_u32(&mut d, 40, index as u32);
    info(Pubkey::new_unique(), false, d, pid)
}

struct Model {
    registry: AccountInfo<'static>,
    shards: Vec<AccountInfo<'static>>,
    /// (tensor, first row, rows) per descriptor.
    index: Vec<(usize, usize, usize)>,
}
impl Model {
    fn find(&self, tensor: usize, row: usize) -> usize {
        self.index.iter().position(|&(t, f, n)| t == tensor && f <= row && row < f + n).expect("shard")
    }
}
/// Phase row -> (tensor kind offset, row within tensor, end of that tensor in phase rows).
fn rows(p: u32, row: usize) -> (usize, usize, usize) {
    match p {
        3 if row < DIM => (1, row, DIM),
        3 if row < DIM + KV_DIM => (2, row - DIM, DIM + KV_DIM),
        3 => (3, row - DIM - KV_DIM, DIM + 2 * KV_DIM),
        6 => (4, row, DIM),
        8 if row < FFN => (5, row, FFN),
        8 => (6, row - FFN, 2 * FFN),
        _ => (7, row, DIM),
    }
}
fn phase_rows(p: u32) -> usize {
    match p {
        3 => DIM + 2 * KV_DIM,
        8 => 2 * FFN,
        _ => DIM,
    }
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let dir = std::path::PathBuf::from(&args[1]);
    let pid: &'static Pubkey = Box::leak(Box::new(Pubkey::from_str(&args[2]).unwrap()));
    let registry_key = Pubkey::from_str(&args[3]).unwrap();
    let state_key = Pubkey::from_str(&args[4]).unwrap();
    let tokens: Vec<u32> = args[5].split(',').map(|t| t.parse().unwrap()).collect();
    let read = |key: &Pubkey| std::fs::read(dir.join(key.to_string())).unwrap();

    let reg = read(&registry_key);
    let count = u32_at(&reg, 48) as usize;
    let mut index = vec![];
    let mut shards = vec![];
    for i in 0..count {
        let d = &reg[BLOB_HEADER + i * DESCRIPTOR..BLOB_HEADER + (i + 1) * DESCRIPTOR];
        let key = Pubkey::new_from_array(d[..32].try_into().unwrap());
        index.push((u32_at(d, 32) as usize, u32_at(d, 36) as usize, u32_at(d, 40) as usize));
        shards.push(info(key, false, read(&key), pid));
    }
    let m = Model { registry: info(registry_key, false, reg, pid), shards, index };
    let chain = read(&state_key);
    let authority_key = Pubkey::new_from_array(chain[8..40].try_into().unwrap());
    let authority = info(authority_key, true, vec![], Box::leak(Box::new(Pubkey::default())));

    let mut sd = vec![0u8; STATE_SIZE];
    sd[..8].copy_from_slice(b"SEACHAT2");
    sd[8..40].copy_from_slice(authority_key.as_ref());
    sd[40..72].copy_from_slice(registry_key.as_ref());
    set_u32(&mut sd, 120, 1);
    let state = info(state_key, false, sd, pid);

    let n = tokens.len();
    let positions: Vec<_> = (0..n).map(|j| bound(b"SEAPOS01", POS_SIZE, &state_key, j, pid)).collect();
    let bbs: Vec<_> = (0..BATCH_BLOCKS).map(|b| bound(b"SEABB001", BB_SIZE, &state_key, b, pid)).collect();
    let blocks: Vec<_> = (0..BLOCKS).map(|b| bound(b"SEABLCK1", BLOCK_SIZE, &state_key, b, pid)).collect();

    let run = |accounts: Vec<AccountInfo<'static>>, data: Vec<u8>| {
        if let Err(e) = process_instruction(pid, &accounts, &data) {
            panic!("op {} failed: {e:?}", data[0]);
        }
    };
    let head = |o: usize| u32_at(&state.try_borrow_data().unwrap(), o);
    let base = |extra: Vec<AccountInfo<'static>>| {
        let mut v = vec![state.clone(), authority.clone(), m.registry.clone()];
        v.extend(extra);
        v
    };
    let step = |target: u8, j: usize, h1: u8, a: u16, b: u16, extra: Vec<AccountInfo<'static>>, id: u32| {
        let mut data = vec![23];
        data.extend(id.to_le_bytes());
        data.extend([target, j as u8, 0, h1]);
        data.extend(a.to_le_bytes());
        data.extend(b.to_le_bytes());
        let mut accounts = base(vec![positions[j].clone()]);
        accounts.extend(extra);
        run(accounts, data);
    };
    let started = std::time::Instant::now();

    let mut data = vec![22];
    data.extend(head(120).to_le_bytes());
    data.extend([1, n as u8]);
    for t in &tokens {
        data.extend(t.to_le_bytes());
    }
    run(vec![state.clone(), authority.clone()], data);
    let id = head(BATCH_ID);

    for (j, &token) in tokens.iter().enumerate() {
        let (e, nm) = (m.find(0, token as usize), m.find(3, 0));
        step(1, j, 0, e as u16, nm as u16, vec![m.shards[e].clone(), m.shards[nm].clone()], id);
    }
    let tiles = |layer: usize, p: u32| {
        let r = batch_block_rows(p);
        for block in 0..phase_rows(p).div_ceil(r) {
            let end = (block * r + r).min(phase_rows(p));
            let mut row = block * r;
            while row < end {
                let (kind, local, limit) = rows(p, row);
                let d = m.find(3 + layer * 8 + kind, local);
                let (_, first, len) = m.index[d];
                let stop = end.min(limit).min(row + first + len - local);
                let mut data = vec![24];
                data.extend(id.to_le_bytes());
                data.extend([layer as u8, p as u8]);
                for v in [d, block, row - block * r, stop - block * r] {
                    data.extend((v as u16).to_le_bytes());
                }
                let mut accounts = base(vec![bbs[block].clone(), m.shards[d].clone()]);
                accounts.extend(positions.iter().cloned());
                run(accounts, data);
                row = stop;
            }
        }
    };
    let bb = |p: u32| bbs[..phase_rows(p).div_ceil(batch_block_rows(p))].to_vec();
    for layer in 0..LAYERS {
        let nm = m.find(3 + layer * 8, 0);
        tiles(layer, 3);
        for j in 0..n {
            let mut extra = vec![m.shards[nm].clone()];
            extra.extend(bb(3));
            step(2, j, 0, nm as u16, 0, extra, id);
        }
        for j in 0..n {
            step(3, j, HEADS as u8, 0, 0, positions[..j].to_vec(), id);
        }
        tiles(layer, 6);
        for j in 0..n {
            let mut extra = vec![m.shards[nm].clone()];
            extra.extend(bb(6));
            step(4, j, 0, nm as u16, 0, extra, id);
        }
        tiles(layer, 8);
        for j in 0..n {
            step(5, j, 0, 0, 0, bb(8), id);
        }
        tiles(layer, 10);
        for j in 0..n {
            if layer + 1 < LAYERS {
                let next = m.find(3 + (layer + 1) * 8, 0);
                let mut extra = vec![m.shards[next].clone()];
                extra.extend(bb(10));
                step(1, j, 0, next as u16, 0, extra, id);
            } else {
                step(6, j, 0, 0, 0, bb(10), id);
            }
        }
        eprintln!("layer {layer} done after {:.1}s", started.elapsed().as_secs_f32());
    }
    let mut data = vec![25];
    data.extend(id.to_le_bytes());
    let mut accounts = base(vec![]);
    accounts.extend(positions.iter().cloned());
    run(accounts, data);
    assert_eq!(head(104), 12, "an emitting batch continues at the final norm");

    // Phase 12: final norm in five advance steps, as the driver sends them.
    let final_norm = m.find(1, 0);
    for _ in 0..5 {
        let mut data = vec![3];
        data.extend(head(120).to_le_bytes());
        data.extend((final_norm as u16).to_le_bytes());
        run(base(vec![m.shards[final_norm].clone()]), data);
    }
    // Phase 13: vocabulary with v2 blocks, merged 60 at a time.
    assert_eq!(head(104), 13);
    let vocab = VOCAB.div_ceil(VOCAB_BLOCK_ROWS);
    for (b, block) in blocks.iter().enumerate().take(vocab) {
        let d = m.find(2, b * VOCAB_BLOCK_ROWS);
        let mut data = vec![12];
        data.extend(head(PHASE_EPOCH).to_le_bytes());
        data.extend((d as u16).to_le_bytes());
        data.extend((b as u16).to_le_bytes());
        run(vec![state.clone(), block.clone(), authority.clone(), m.registry.clone(), m.shards[d].clone()], data);
    }
    for group in blocks[..vocab].chunks(60) {
        let mut data = vec![13];
        data.extend(head(120).to_le_bytes());
        run(base(group.to_vec()), data);
    }
    assert_eq!(head(104), 14);

    let ours = state.try_borrow_data().unwrap();
    let mut kv_differ = 0;
    for layer in 0..LAYERS {
        for pos in 0..n {
            for kv in 0..KV_HEADS {
                for value in [false, true] {
                    let o = cache(layer, pos, kv, value);
                    if ours[o..o + CACHE_HEAD] != chain[o..o + CACHE_HEAD] {
                        kv_differ += 1;
                    }
                }
            }
        }
    }
    let activations_differ = (FLOATS..KV).filter(|&i| ours[i] != chain[i]).count();
    println!(
        "{{\"positions\":{n},\"seconds\":{:.1},\"token\":{},\"chainToken\":{},\"bestLogitMatches\":{},\"kvEntriesCompared\":{},\"kvEntriesDiffer\":{kv_differ},\"activationBytesDiffer\":{activations_differ},\"countMatches\":{}}}",
        started.elapsed().as_secs_f32(),
        u32_at(&ours, 128),
        u32_at(&chain, 128),
        f32_at(&ours, 140).to_bits() == f32_at(&chain, 140).to_bits(),
        LAYERS * n * KV_HEADS * 2,
        u32_at(&ours, 136) == u32_at(&chain, 136),
    );
}
