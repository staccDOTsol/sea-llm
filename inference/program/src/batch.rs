use super::*;
use std::cell::Ref;

// Batched prompt processing. `start` claims up to BATCH_MAX consecutive
// positions; each then advances through the layers in its own position
// account, calling the same math as the single-position phases in the same
// order. Matrix phases write batch blocks; the next per-position step reads
// every block of that phase directly, so no merge transaction is needed.
// `finish` copies each position's K/V into the session cache and the last
// position's activations into the session, then the single-position LM head
// path (phases 12 and 13) continues unchanged.
//
// Position account header: magic[8], session[32], index@40, batch@44,
// layer@48, step@52, attention_heads_done@56, position@60. Batch block
// header: magic[8], session[32], index@40, batch@44, layer@48, phase@52,
// row bitmap@64..128; values at 128 + (position * rows + row) * 4.
const NORM: u32 = 1;
const ROPE: u32 = 2;
const ATTN_DONE: u32 = 3;
const FFN_NORM: u32 = 4;
const ACT_DONE: u32 = 5;
const FINAL: u32 = 6;
const ALL_HEADS: u32 = u32::MAX;

fn u16_at(d: &[u8], o: usize) -> usize {
    u16::from_le_bytes([d[o], d[o + 1]]) as usize
}
fn phase_rows(p: u32) -> usize {
    match p {
        3 => DIM + 2 * KV_DIM,
        8 => 2 * FFN,
        _ => DIM,
    }
}
fn init(pid: &Pubkey, a: &[AccountInfo], data: &[u8], size: usize, magic: &[u8; 8], limit: usize) -> ProgramResult {
    check(a.len() == 3 && data.len() == 1 && (data[0] as usize) < limit)?;
    owned(pid, &a[0], size)?;
    signed(&a[0])?;
    state(pid, &a[1], &a[2])?;
    let mut d = a[0].try_borrow_mut_data()?;
    check(d[..8] == [0; 8])?;
    d[..8].copy_from_slice(magic);
    d[8..40].copy_from_slice(a[1].key.as_ref());
    set_u32(&mut d, 40, data[0] as u32);
    Ok(())
}
pub(super) fn init_position(pid: &Pubkey, a: &[AccountInfo], data: &[u8]) -> ProgramResult {
    init(pid, a, data, POS_SIZE, b"SEAPOS01", BATCH_MAX)
}
pub(super) fn init_block(pid: &Pubkey, a: &[AccountInfo], data: &[u8]) -> ProgramResult {
    init(pid, a, data, BB_SIZE, b"SEABB001", BATCH_BLOCKS)
}

pub(super) fn start(pid: &Pubkey, a: &[AccountInfo], data: &[u8]) -> ProgramResult {
    check(a.len() == 2 && data.len() >= 10)?;
    state(pid, &a[0], &a[1])?;
    let mut sd = a[0].try_borrow_mut_data()?;
    let (emit, n) = (data[4], data[5] as usize);
    check(u32_at(data, 0) == u32_at(&sd, 120) && emit <= 1 && (1..=BATCH_MAX).contains(&n) && data.len() == 6 + n * 4)?;
    let p = u32_at(&sd, 104);
    let count = u32_at(&sd, 136) as usize;
    check((p == 0 || p == 14) && count + n <= MAX_SEQ)?;
    for i in 0..n {
        let token = u32_at(data, 6 + i * 4);
        check(token < VOCAB as u32)?;
        set_u32(&mut sd, TOKENS + (count + i) * 4, token);
    }
    set_u32(&mut sd, 112, count as u32);
    set_u32(&mut sd, 136, (count + n) as u32);
    set_u32(&mut sd, 132, emit as u32);
    set_u32(&mut sd, 108, 0);
    set_u32(&mut sd, 128, u32_at(data, 6 + (n - 1) * 4));
    set_f32(&mut sd, 140, f32::NEG_INFINITY);
    set_u32(&mut sd, BATCH_N, n as u32);
    set_u32(&mut sd, BATCH_BASE, count as u32);
    phase(&mut sd, BATCH_PHASE);
    let id = u32_at(&sd, 120);
    set_u32(&mut sd, BATCH_ID, id);
    Ok(())
}

/// Checks the session is running batch `id`; returns (positions, base).
fn batch(pid: &Pubkey, st: &AccountInfo, auth: &AccountInfo, reg: &AccountInfo, id: u32) -> Result<(usize, usize), E> {
    state(pid, st, auth)?;
    let sd = st.try_borrow_data()?;
    model(pid, reg, &sd)?;
    check(u32_at(&sd, 104) == BATCH_PHASE && u32_at(&sd, BATCH_ID) == id)?;
    Ok((u32_at(&sd, BATCH_N) as usize, u32_at(&sd, BATCH_BASE) as usize))
}
fn position(pid: &Pubkey, x: &AccountInfo, session: &Pubkey, j: usize) -> ProgramResult {
    owned(pid, x, POS_SIZE)?;
    let d = x.try_borrow_data()?;
    check(&d[..8] == b"SEAPOS01" && &d[8..40] == session.as_ref() && u32_at(&d, 40) as usize == j)
}
/// (layer, step) reached by a position in batch `id`; None before it starts.
fn tag(d: &[u8], id: u32) -> Option<(u32, u32)> {
    (u32_at(d, 44) == id).then(|| (u32_at(d, 48), u32_at(d, 52)))
}
fn set_tag(d: &mut [u8], id: u32, layer: u32, step: u32) {
    set_u32(d, 44, id);
    set_u32(d, 48, layer);
    set_u32(d, 52, step);
}
/// Copies position `j`'s outputs of a completed matrix phase into float `dest`.
#[allow(clippy::too_many_arguments)]
fn gather(pid: &Pubkey, blocks: &[AccountInfo], session: &Pubkey, id: u32, layer: u32, p: u32, j: usize, x: &mut [u8], dest: usize) -> ProgramResult {
    let rows = batch_block_rows(p);
    let total = phase_rows(p);
    check(blocks.len() == total.div_ceil(rows))?;
    for (b, account) in blocks.iter().enumerate() {
        owned(pid, account, BB_SIZE)?;
        let d = account.try_borrow_data()?;
        let start = b * rows;
        let len = rows.min(total - start);
        check(&d[..8] == b"SEABB001" && &d[8..40] == session.as_ref() && u32_at(&d, 40) as usize == b
            && u32_at(&d, 44) == id && u32_at(&d, 48) == layer && u32_at(&d, 52) == p
            && (0..len).all(|r| d[64 + r / 8] & (1 << (r % 8)) != 0))?;
        for r in 0..len {
            put(x, dest + start + r, f32_at(&d, 128 + (j * rows + r) * 4));
        }
    }
    Ok(())
}
/// Checks `a` is layer `layer`'s norm blob (both RMS norms and q/k norms).
fn norm_weights(pid: &Pubkey, a: &AccountInfo, reg: &AccountInfo, desc: usize, layer: usize) -> ProgramResult {
    blob(pid, a, reg, desc, 3 + layer * 8, 0, DIM * 2 + HEAD_DIM * 2, 1, 0).map(|_| ())
}
/// RMS norm into QUANT, as phase 2 (offset 0) and phase 7 (offset DIM * 4) do.
fn norm(x: &mut [u8], weights: &[u8], offset: usize) {
    math::norm_prepare(x);
    for stage in 0..DIM / 1024 {
        math::norm_part(x, weights, BLOB_HEADER + offset, stage * 1024);
    }
}
fn residual(x: &mut [u8]) {
    for i in 0..DIM {
        let value = f(x, H + i) + f(x, OUT + i);
        put(x, H + i, value);
    }
}
fn entry<'a>(sd: &'a [u8], own: &'a [u8], others: &'a [Ref<&mut [u8]>], base: usize, j: usize, layer: usize, p: usize, head: usize, value: bool) -> &'a [u8] {
    if p < base {
        let o = cache(layer, p, head, value);
        return &sd[o..o + CACHE_HEAD];
    }
    let o = staged(layer, head, value);
    if p - base == j {
        &own[o..o + CACHE_HEAD]
    } else {
        &others[p - base][o..o + CACHE_HEAD]
    }
}

pub(super) fn step(pid: &Pubkey, a: &[AccountInfo], data: &[u8]) -> ProgramResult {
    check(a.len() >= 4 && data.len() == 12)?;
    let id = u32_at(data, 0);
    let (target, j, h0, h1) = (data[4] as u32, data[5] as usize, data[6] as usize, data[7] as usize);
    let (desc_a, desc_b) = (u16_at(data, 8), u16_at(data, 10));
    let (n, base) = batch(pid, &a[0], &a[1], &a[2], id)?;
    check(j < n)?;
    let session = *a[0].key;
    position(pid, &a[3], &session, j)?;
    let pos = base + j;
    let current = tag(&a[3].try_borrow_data()?, id);
    match (target, current) {
        // Embed and the first attention norm (phases 1 and 2 of layer 0).
        (NORM, None) => {
            check(a.len() == 6)?;
            let token = u32_at(&a[0].try_borrow_data()?, TOKENS + pos * 4) as usize;
            let first = blob(pid, &a[4], &a[2], desc_a, 0, token, token + 1, DIM, 1)?;
            norm_weights(pid, &a[5], &a[2], desc_b, 0)?;
            let weights = a[5].try_borrow_data()?;
            let sh = a[4].try_borrow_data()?;
            let mut x = a[3].try_borrow_mut_data()?;
            let row = BLOB_HEADER + (token - first) * row_bytes(DIM);
            math::embed(&mut x, &sh[row..row + row_bytes(DIM)]);
            norm(&mut x, &weights, 0);
            set_tag(&mut x, id, 0, NORM);
            set_u32(&mut x, 56, 0);
            set_u32(&mut x, 60, pos as u32);
        }
        // Down projection, residual (phase 11), then the next layer's
        // attention norm (phase 2), or the final residual of the last layer.
        (NORM | FINAL, Some((layer, ACT_DONE))) => {
            let last = layer as usize + 1 == LAYERS;
            check((target == FINAL) == last)?;
            let blocks = if last { &a[4..] } else { &a[5..] };
            let mut x = a[3].try_borrow_mut_data()?;
            gather(pid, blocks, &session, id, layer, 10, j, &mut x, OUT)?;
            residual(&mut x);
            if last {
                set_tag(&mut x, id, layer, FINAL);
            } else {
                norm_weights(pid, &a[4], &a[2], desc_a, layer as usize + 1)?;
                norm(&mut x, &a[4].try_borrow_data()?, 0);
                set_tag(&mut x, id, layer + 1, NORM);
            }
        }
        // QKV outputs, then phase 4: q/k norm, RoPE, int8 Q and staged K/V.
        (ROPE, Some((layer, NORM))) => {
            norm_weights(pid, &a[4], &a[2], desc_a, layer as usize)?;
            let weights = a[4].try_borrow_data()?;
            let mut x = a[3].try_borrow_mut_data()?;
            gather(pid, &a[5..], &session, id, layer, 3, j, &mut x, Q)?;
            math::rope_prepare(&mut x, pos);
            for start in (0..HEADS + 2 * KV_HEADS).step_by(8) {
                math::rope_part_with(&mut x, &weights, start, |head, value| staged(layer as usize, head, value));
            }
            for i in 0..DIM {
                put(&mut x, ATTN + i, 0.0);
            }
            for head in 0..HEADS {
                put(&mut x, ATTN_META + 2 * head, f32::NEG_INFINITY);
                put(&mut x, ATTN_META + 2 * head + 1, 0.0);
            }
            set_tag(&mut x, id, layer, ROPE);
            set_u32(&mut x, 56, 0);
        }
        // Phase 5 for heads h0..h1 over every earlier position, then phase 15.
        (ATTN_DONE, Some((layer, ROPE))) => {
            check(a.len() == 4 + j && h0 < h1 && h1 <= HEADS)?;
            let layer_index = layer as usize;
            let chunks = (pos + 1).div_ceil(ATTN_CHUNK);
            let bits = ((h0..h1).fold(0u64, |m, h| m | 1 << h)) as u32;
            let mut partials = Vec::with_capacity((h1 - h0) * chunks);
            {
                let sd = a[0].try_borrow_data()?;
                let own = a[3].try_borrow_data()?;
                check(u32_at(&own, 56) & bits == 0)?;
                let mut others = Vec::with_capacity(j);
                for (i, account) in a[4..].iter().enumerate() {
                    position(pid, account, &session, i)?;
                    let d = account.try_borrow_data()?;
                    check(matches!(tag(&d, id), Some((l, s)) if l > layer || (l == layer && s >= ROPE)))?;
                    others.push(d);
                }
                let (sd, own_data): (&[u8], &[u8]) = (&sd, &own);
                for head in h0..h1 {
                    for chunk in 0..chunks {
                        let mut ld = [0u8; LANE_SIZE];
                        math::attention_with(own_data, &mut ld, head * chunks + chunk, pos, |p, h, v| {
                            entry(sd, own_data, &others, base, j, layer_index, p, h, v)
                        });
                        partials.push(ld);
                    }
                }
            }
            let mut x = a[3].try_borrow_mut_data()?;
            for (k, ld) in partials.iter().enumerate() {
                math::attention_combine(&mut x, ld, h0 * chunks + k, pos);
            }
            let done = u32_at(&x, 56) | bits;
            set_u32(&mut x, 56, done);
            if done == ALL_HEADS {
                math::quantize(&mut x, ATTN, 0, DIM);
                set_tag(&mut x, id, layer, ATTN_DONE);
            }
        }
        // O projection, residual and the feed-forward norm (phase 7).
        (FFN_NORM, Some((layer, ATTN_DONE))) => {
            norm_weights(pid, &a[4], &a[2], desc_a, layer as usize)?;
            let weights = a[4].try_borrow_data()?;
            let mut x = a[3].try_borrow_mut_data()?;
            gather(pid, &a[5..], &session, id, layer, 6, j, &mut x, OUT)?;
            residual(&mut x);
            norm(&mut x, &weights, DIM * 4);
            set_tag(&mut x, id, layer, FFN_NORM);
        }
        // Gate/up outputs, SiLU (phase 9) and int8 activations (phase 16).
        (ACT_DONE, Some((layer, FFN_NORM))) => {
            let mut x = a[3].try_borrow_mut_data()?;
            gather(pid, &a[4..], &session, id, layer, 8, j, &mut x, GATE)?;
            for row in 0..FFN {
                let gate = f(&x, GATE + row);
                let value = gate / (1.0 + libm::expf(-gate)) * f(&x, UP + row);
                put(&mut x, ACT + row, value);
            }
            math::quantize(&mut x, ACT, 0, FFN);
            set_tag(&mut x, id, layer, ACT_DONE);
        }
        _ => return Err(E::InvalidInstructionData),
    }
    Ok(())
}

/// Matrix rows r0..r1 of one batch block, for every position of the batch.
pub(super) fn tile(pid: &Pubkey, a: &[AccountInfo], data: &[u8]) -> ProgramResult {
    check(a.len() >= 6 && data.len() == 14)?;
    let id = u32_at(data, 0);
    let (layer, p) = (data[4] as usize, data[5] as u32);
    let (desc, block, r0, r1) = (u16_at(data, 6), u16_at(data, 8), u16_at(data, 10), u16_at(data, 12));
    let (n, _) = batch(pid, &a[0], &a[1], &a[2], id)?;
    check(a.len() == 5 + n && matches!(p, 3 | 6 | 8 | 10) && layer < LAYERS)?;
    let session = *a[0].key;
    let before = match p {
        3 => NORM,
        6 => ATTN_DONE,
        8 => FFN_NORM,
        _ => ACT_DONE,
    };
    let mut xs = Vec::with_capacity(n);
    for (j, account) in a[5..].iter().enumerate() {
        position(pid, account, &session, j)?;
        let d = account.try_borrow_data()?;
        check(tag(&d, id) == Some((layer as u32, before)))?;
        xs.push(d);
    }
    let rows = batch_block_rows(p);
    let start = block * rows;
    check(start < phase_rows(p) && r0 < r1 && r1 <= rows.min(phase_rows(p) - start))?;
    let (kind, local, limit) = matrix_rows(p, start + r0)?;
    check(start + r1 <= limit)?;
    let cols = if p == 10 { FFN } else { DIM };
    let first = blob(pid, &a[4], &a[2], desc, 3 + layer * 8 + kind, local, local + r1 - r0, cols, 1)?;
    let sh = a[4].try_borrow_data()?;
    owned(pid, &a[3], BB_SIZE)?;
    let mut bd = a[3].try_borrow_mut_data()?;
    check(&bd[..8] == b"SEABB001" && &bd[8..40] == session.as_ref() && u32_at(&bd, 40) as usize == block)?;
    if !(u32_at(&bd, 44) == id && u32_at(&bd, 48) == layer as u32 && u32_at(&bd, 52) == p) {
        set_u32(&mut bd, 44, id);
        set_u32(&mut bd, 48, layer as u32);
        set_u32(&mut bd, 52, p);
        bd[64..128].fill(0);
    }
    // matrow per position: math::matrows is bit-identical but costs more
    // compute units per multiply-add in SBF, so tiles use the unrolled kernel.
    let row_size = row_bytes(cols);
    for r in r0..r1 {
        let offset = BLOB_HEADER + (local + r - r0 - first) * row_size;
        let weights = &sh[offset..offset + row_size];
        for (j, x) in xs.iter().enumerate() {
            set_f32(&mut bd, 128 + (j * rows + r) * 4, math::matrow(weights, x, cols));
        }
        bd[64 + r / 8] |= 1 << (r % 8);
    }
    Ok(())
}

pub(super) fn finish(pid: &Pubkey, a: &[AccountInfo], data: &[u8]) -> ProgramResult {
    check(a.len() >= 4 && data.len() == 4)?;
    let id = u32_at(data, 0);
    let (n, base) = batch(pid, &a[0], &a[1], &a[2], id)?;
    check(a.len() == 3 + n)?;
    let session = *a[0].key;
    let mut sd = a[0].try_borrow_mut_data()?;
    for (j, account) in a[3..].iter().enumerate() {
        position(pid, account, &session, j)?;
        let x = account.try_borrow_data()?;
        check(tag(&x, id) == Some((LAYERS as u32 - 1, FINAL)))?;
        for layer in 0..LAYERS {
            for head in 0..KV_HEADS {
                for value in [false, true] {
                    let (from, to) = (staged(layer, head, value), cache(layer, base + j, head, value));
                    sd[to..to + CACHE_HEAD].copy_from_slice(&x[from..from + CACHE_HEAD]);
                }
            }
        }
        if j + 1 == n {
            sd[FLOATS..KV].copy_from_slice(&x[FLOATS..KV]);
        }
    }
    set_u32(&mut sd, 108, LAYERS as u32 - 1);
    set_u32(&mut sd, 112, (base + n - 1) as u32);
    set_u32(&mut sd, BATCH_N, 0);
    let emit = u32_at(&sd, 132);
    phase(&mut sd, if emit == 1 { 12 } else { 0 });
    Ok(())
}

pub(super) fn close(pid: &Pubkey, a: &[AccountInfo]) -> ProgramResult {
    check(a.len() >= 3)?;
    state(pid, &a[0], &a[1])?;
    for account in &a[2..] {
        let d = account.try_borrow_data()?;
        let size = d.len();
        check(account.owner == pid && d.len() >= 40 && &d[8..40] == a[0].key.as_ref()
            && (size == POS_SIZE && &d[..8] == b"SEAPOS01" || size == BB_SIZE && &d[..8] == b"SEABB001"))?;
    }
    for account in &a[2..] {
        let balance = a[1].lamports().checked_add(account.lamports()).ok_or(E::ArithmeticOverflow)?;
        **account.try_borrow_mut_lamports()? = 0;
        **a[1].try_borrow_mut_lamports()? = balance;
        account.try_borrow_mut_data()?.fill(0);
    }
    Ok(())
}
