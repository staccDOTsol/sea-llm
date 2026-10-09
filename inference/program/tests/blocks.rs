//! Block lanes must reproduce the lane path byte for byte. Runs the production
//! handlers natively on synthetic weights: `cargo test --release --test blocks`.
use sea_chat_inference::{layout::*, process_instruction};
use solana_program::{account_info::AccountInfo, entrypoint::ProgramResult, pubkey::Pubkey};
use std::cell::RefCell;

struct Acct {
    key: Pubkey,
    lamports: u64,
    data: Vec<u8>,
    owner: Pubkey,
}
type Cell = RefCell<Acct>;
fn acct(key: Pubkey, data: Vec<u8>, owner: Pubkey) -> Cell {
    RefCell::new(Acct { key, lamports: 1_000_000_000, data, owner })
}
/// Runs one instruction. `signers` lists positions that sign.
fn run(pid: &Pubkey, accounts: &[&Cell], signers: &[usize], data: &[u8]) -> ProgramResult {
    let mut guards: Vec<_> = accounts.iter().map(|a| a.borrow_mut()).collect();
    let infos: Vec<AccountInfo> = guards
        .iter_mut()
        .enumerate()
        .map(|(i, g)| {
            let Acct { key, lamports, data, owner } = &mut **g;
            AccountInfo::new(key, signers.contains(&i), true, lamports, data, owner, false, 0)
        })
        .collect();
    process_instruction(pid, &infos, data)
}

struct Rng(u64);
impl Rng {
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        self.0 >> 33
    }
}

struct Model {
    pid: Pubkey,
    registry: Cell,
    shards: Vec<Cell>,
    /// (tensor, first row, rows) per registry descriptor.
    index: Vec<(usize, usize, usize)>,
}
impl Model {
    fn descriptor(&self, tensor: usize, row: usize) -> u16 {
        self.index.iter().position(|&(t, f, n)| t == tensor && f <= row && row < f + n).unwrap() as u16
    }
}
/// Quantized weights split into shards like the real export. Two vocabulary
/// rows get identical all-positive weights and a large scale: with the
/// non-negative activations from `session`, they tie for the maximum logit.
fn model(pid: Pubkey, tie: (usize, usize)) -> Model {
    let layout: [(usize, usize, &[usize]); 8] = [
        (2, DIM, &[4864; 31]),
        (4, DIM, &[4096]),
        (5, DIM, &[1024]),
        (6, DIM, &[1024]),
        (7, DIM, &[4096]),
        (8, DIM, &[4864, 4864, 2560]),
        (9, DIM, &[4864, 4864, 2560]),
        (10, FFN, &[1536, 1536, 1024]),
    ];
    let mut rng = Rng(7);
    let (mut shards, mut index, mut descriptors) = (vec![], vec![], vec![]);
    for (tensor, cols, sizes) in layout {
        let mut sizes = sizes.to_vec();
        if tensor == 2 {
            sizes.push(VOCAB - 31 * 4864);
        }
        let stride = row_bytes(cols);
        let mut first = 0;
        for rows in sizes {
            let key = Pubkey::new_unique();
            let mut d = vec![0u8; BLOB_HEADER + rows * stride];
            d[..8].copy_from_slice(b"SEABLOB2");
            d[8] = 1;
            for (j, v) in [tensor, first, rows, cols, 1].iter().enumerate() {
                set_u32(&mut d, 48 + j * 4, *v as u32);
            }
            for row in 0..rows {
                let r = &mut d[BLOB_HEADER + row * stride..BLOB_HEADER + (row + 1) * stride];
                for g in r.chunks_mut(66) {
                    // Finite half scale in roughly [2^-6, 2^-5), random sign.
                    let half = 0x2400 | (rng.next() as u16 & 0x03ff) | ((rng.next() as u16 & 1) << 15);
                    g[..2].copy_from_slice(&half.to_le_bytes());
                    for b in &mut g[2..] {
                        *b = rng.next() as u8;
                    }
                }
            }
            let mut desc = [0u8; DESCRIPTOR];
            desc[..32].copy_from_slice(key.as_ref());
            desc[32..52].copy_from_slice(&d[48..68]);
            descriptors.push(desc);
            index.push((tensor, first, rows));
            shards.push(acct(key, d, pid));
            first += rows;
        }
    }
    let mut weights = vec![0x77u8; row_bytes(DIM)];
    for g in weights.chunks_mut(66) {
        g[..2].copy_from_slice(&0x5800u16.to_le_bytes());
    }
    for r in [tie.0, tie.1] {
        let i = index.iter().position(|&(t, f, n)| t == 2 && f <= r && r < f + n).unwrap();
        let o = BLOB_HEADER + (r - index[i].1) * row_bytes(DIM);
        shards[i].borrow_mut().data[o..o + row_bytes(DIM)].copy_from_slice(&weights);
    }
    let mut r = vec![0u8; BLOB_HEADER + descriptors.len() * DESCRIPTOR];
    r[..8].copy_from_slice(b"SEABLOB2");
    r[8] = 1;
    r[9] = 1;
    set_u32(&mut r, 48, descriptors.len() as u32);
    for (i, d) in descriptors.iter().enumerate() {
        r[BLOB_HEADER + i * DESCRIPTOR..BLOB_HEADER + (i + 1) * DESCRIPTOR].copy_from_slice(d);
    }
    Model { pid, registry: acct(Pubkey::new_unique(), r, pid), shards, index }
}

const EPOCH: u32 = 40;
/// A session that has just entered `phase` (as `phase()` leaves it).
fn session(m: &Model, authority: &Pubkey, phase: u32, seed: u64) -> Cell {
    let mut d = vec![0u8; STATE_SIZE];
    d[..8].copy_from_slice(b"SEACHAT2");
    d[8..40].copy_from_slice(authority.as_ref());
    d[40..72].copy_from_slice(m.registry.borrow().key.as_ref());
    set_u32(&mut d, 104, phase);
    set_u32(&mut d, 112, 5);
    set_u32(&mut d, 120, EPOCH);
    set_u32(&mut d, PHASE_EPOCH, EPOCH);
    set_f32(&mut d, 140, f32::NEG_INFINITY);
    let mut rng = Rng(seed);
    for b in &mut d[QUANT..QUANT + FFN] {
        *b = (rng.next() % 100) as u8;
    }
    for g in 0..FFN / GROUP {
        set_f32(&mut d, SCALES + g * 4, 0.0005 + (rng.next() % 1000) as f32 * 1e-6);
    }
    acct(Pubkey::new_unique(), d, m.pid)
}
fn tensor(phase: u32, row: usize) -> usize {
    match phase {
        3 if row < DIM => 4,
        3 if row < DIM + KV_DIM => 5,
        3 => 6,
        6 => 7,
        8 if row < FFN => 8,
        8 => 9,
        10 => 10,
        _ => 2,
    }
}
fn local(phase: u32, row: usize) -> usize {
    match phase {
        3 if row < DIM => row,
        3 if row < DIM + KV_DIM => row - DIM,
        3 => row - DIM - KV_DIM,
        8 if row >= FFN => row - FFN,
        _ => row,
    }
}
fn total(phase: u32) -> usize {
    match phase {
        3 => DIM + 2 * KV_DIM,
        6 | 10 => DIM,
        8 => 2 * FFN,
        _ => VOCAB,
    }
}
fn shard<'m>(m: &'m Model, phase: u32, row: usize) -> (&'m Cell, u16) {
    let d = m.descriptor(tensor(phase, row), local(phase, row));
    (&m.shards[d as usize], d)
}
fn header(sd: &Cell) -> (u32, u32, u32) {
    let d = &sd.borrow().data;
    (u32_at(d, 104), u32_at(d, 116), u32_at(d, 120))
}

/// The existing path: 16 lanes, 128-row strides, one merge per wave.
fn lanes(m: &Model, auth: &Cell, sd: &Cell, phase: u32) {
    let pid = &m.pid;
    let lanes: Vec<Cell> = (0..LANES)
        .map(|i| {
            let mut d = vec![0u8; LANE_SIZE];
            d[..8].copy_from_slice(b"SEALANE2");
            d[8..40].copy_from_slice(sd.borrow().key.as_ref());
            set_u32(&mut d, 40, i as u32);
            set_u32(&mut d, 44, u32::MAX);
            acct(Pubkey::new_unique(), d, *pid)
        })
        .collect();
    let chunk = if phase == 10 { 8 } else { 24 };
    while header(sd).0 == phase {
        let (_, cursor, epoch) = header(sd);
        let count = LANES.min((total(phase) - cursor as usize).div_ceil(128));
        for (lane, l) in lanes.iter().enumerate().take(count) {
            let start = cursor as usize + lane * 128;
            let n = 128.min(total(phase) - start);
            let (s, d) = shard(m, phase, start);
            for part in (0..n).step_by(chunk) {
                let mut data = vec![4];
                data.extend(epoch.to_le_bytes());
                data.extend(d.to_le_bytes());
                data.extend((part as u16).to_le_bytes());
                run(pid, &[sd, l, auth, &m.registry, s], &[2], &data).unwrap();
            }
        }
        let mut accounts = vec![sd, auth, &m.registry];
        accounts.extend(lanes.iter().take(count));
        let mut data = vec![5];
        data.extend(epoch.to_le_bytes());
        run(pid, &accounts, &[1], &data).unwrap();
    }
}

fn blocks(m: &Model, sd: &Cell) -> Vec<Cell> {
    (0..BLOCKS)
        .map(|i| {
            let mut d = vec![0u8; BLOCK_SIZE];
            d[..8].copy_from_slice(b"SEABLCK1");
            d[8..40].copy_from_slice(sd.borrow().key.as_ref());
            set_u32(&mut d, 40, i as u32);
            acct(Pubkey::new_unique(), d, m.pid)
        })
        .collect()
}
fn block_tile(m: &Model, auth: &Cell, sd: &Cell, b: &Cell, phase: u32, block: usize, phase_epoch: u32) -> ProgramResult {
    // Past-the-end blocks still need some descriptor; the program must refuse them first.
    let (s, d) = shard(m, phase, (block * block_rows(phase)).min(total(phase) - 1));
    let mut data = vec![12];
    data.extend(phase_epoch.to_le_bytes());
    data.extend(d.to_le_bytes());
    data.extend((block as u16).to_le_bytes());
    run(&m.pid, &[sd, b, auth, &m.registry, s], &[2], &data)
}
fn block_merge(m: &Model, auth: &Cell, sd: &Cell, group: &[&Cell]) -> ProgramResult {
    let mut accounts = vec![sd, auth, &m.registry];
    accounts.extend_from_slice(group);
    let mut data = vec![13];
    data.extend(header(sd).2.to_le_bytes());
    run(&m.pid, &accounts, &[1], &data)
}
/// The v2 path: every block computed first (here, in reverse order to show
/// independence), then merged in row order, `per_merge` blocks per instruction.
fn block_path(m: &Model, auth: &Cell, sd: &Cell, phase: u32, per_merge: usize) {
    let all = blocks(m, sd);
    let n = total(phase).div_ceil(block_rows(phase));
    for b in (0..n).rev() {
        block_tile(m, auth, sd, &all[b], phase, b, EPOCH).unwrap();
    }
    let refs: Vec<&Cell> = all.iter().take(n).collect();
    for group in refs.chunks(per_merge) {
        block_merge(m, auth, sd, group).unwrap();
    }
    assert_eq!(header(sd).0, phase + 1);
}

#[test]
fn block_lanes_match_lane_path_byte_for_byte() {
    let pid = Pubkey::new_unique();
    let m = model(pid, (700, 5000));
    let auth = acct(Pubkey::new_unique(), vec![], Pubkey::default());
    let authority = auth.borrow().key;
    for (phase, per_merge) in [(3, 24), (6, 5), (8, 60), (10, 64), (13, 60)] {
        let (a, b) = (session(&m, &authority, phase, phase as u64), session(&m, &authority, phase, phase as u64));
        b.borrow_mut().key = a.borrow().key;
        lanes(&m, &auth, &a, phase);
        block_path(&m, &auth, &b, phase, per_merge);
        let (a, b) = (a.borrow(), b.borrow());
        let (a, b) = (&a.data, &b.data);
        assert_eq!(u32_at(a, 104), u32_at(b, 104));
        let differing: Vec<usize> = (0..STATE_SIZE)
            .filter(|&i| a[i] != b[i] && !(PHASE_EPOCH..PHASE_EPOCH + 4).contains(&i) && !(120..124).contains(&i))
            .collect();
        assert!(differing.is_empty(), "phase {phase}: {} bytes differ, first at {}", differing.len(), differing[0]);
        if phase == 13 {
            assert_eq!(u32_at(b, 128), 700, "the first of two equal maxima must win");
        }
    }
}

#[test]
fn stale_foreign_and_out_of_order_blocks_are_rejected() {
    let pid = Pubkey::new_unique();
    let m = model(pid, (1, 2));
    let auth = acct(Pubkey::new_unique(), vec![], Pubkey::default());
    let authority = auth.borrow().key;
    let sd = session(&m, &authority, 6, 1);
    let all = blocks(&m, &sd);
    assert!(block_tile(&m, &auth, &sd, &all[0], 6, 0, EPOCH - 1).is_err(), "wrong phase epoch");
    assert!(block_tile(&m, &auth, &sd, &all[1], 6, 0, EPOCH).is_err(), "block index mismatch");
    assert!(block_tile(&m, &auth, &sd, &all[16], 6, 16, EPOCH).is_err(), "block past the phase");
    assert_eq!(block_rows(10) * (DIM / block_rows(10)), DIM, "down-projection blocks tile the phase");
    for b in 0..16 {
        block_tile(&m, &auth, &sd, &all[b], 6, b, EPOCH).unwrap();
    }
    assert!(block_merge(&m, &auth, &sd, &[&all[1], &all[0]]).is_err(), "out of row order");
    block_merge(&m, &auth, &sd, &[&all[0], &all[1]]).unwrap();
    assert!(block_merge(&m, &auth, &sd, &[&all[1]]).is_err(), "block already consumed");
    // A session from before v2 has no phase epoch and cannot use blocks.
    let legacy = session(&m, &authority, 6, 1);
    set_u32(&mut legacy.borrow_mut().data, PHASE_EPOCH, 0);
    let l0 = blocks(&m, &legacy).swap_remove(0);
    assert!(block_tile(&m, &auth, &legacy, &l0, 6, 0, 0).is_err());
    // Results written for one phase entry cannot be merged into the next.
    let other = session(&m, &authority, 6, 2);
    other.borrow_mut().key = sd.borrow().key;
    set_u32(&mut other.borrow_mut().data, PHASE_EPOCH, EPOCH + 7);
    set_u32(&mut other.borrow_mut().data, 120, EPOCH + 7);
    assert!(block_merge(&m, &auth, &other, &[&all[0]]).is_err());
}

#[test]
fn batched_rows_match_single_rows_bit_for_bit() {
    use sea_chat_inference::math::{matrow, matrows};
    let mut rng = Rng(11);
    for cols in [DIM, FFN] {
        let weights: Vec<u8> = (0..row_bytes(cols)).map(|i| if i % 66 < 2 { [0x00, 0x2c][i % 66] } else { rng.next() as u8 }).collect();
        let xs: Vec<Vec<u8>> = (0..5).map(|k| {
            let mut x = vec![0u8; STATE_SIZE];
            for b in &mut x[QUANT..QUANT + FFN] { *b = rng.next() as u8; }
            for g in 0..FFN / GROUP { set_f32(&mut x, SCALES + g * 4, 0.001 * (k + 1) as f32 + g as f32 * 1e-5); }
            x
        }).collect();
        let views: Vec<&[u8]> = xs.iter().map(|x| &x[..]).collect();
        let mut out = vec![0f32; xs.len()];
        matrows(&weights, &views, cols, &mut out);
        for (x, value) in xs.iter().zip(&out) {
            assert_eq!(value.to_bits(), matrow(&weights, x, cols).to_bits());
        }
    }
}
