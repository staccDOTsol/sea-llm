use super::*;

// A block account holds one fixed row block of a matrix phase. Blocks bind to
// the epoch at which the phase was entered, not the merge epoch, so all blocks
// of a phase can run in parallel. Merges consume them in row order and write
// exactly what the lane path writes. Header: magic[8], session[32], index@40,
// phase_epoch@44, phase@48, start@52, rows@56. Values start at 128; the
// vocabulary phase stores only (best_logit@128, best_row@132).
pub(super) fn init(pid: &Pubkey, a: &[AccountInfo], data: &[u8]) -> ProgramResult {
    check(a.len() == 3 && data.len() == 2)?;
    let index = u16::from_le_bytes([data[0], data[1]]) as usize;
    check(index < BLOCKS)?;
    owned(pid, &a[0], BLOCK_SIZE)?;
    signed(&a[0])?;
    state(pid, &a[1], &a[2])?;
    let mut d = a[0].try_borrow_mut_data()?;
    check(d[..8] == [0; 8])?;
    d[..8].copy_from_slice(b"SEABLCK1");
    d[8..40].copy_from_slice(a[1].key.as_ref());
    set_u32(&mut d, 40, index as u32);
    set_u32(&mut d, 44, 0);
    Ok(())
}

pub(super) fn tile(pid: &Pubkey, a: &[AccountInfo], data: &[u8]) -> ProgramResult {
    check(a.len() == 5 && data.len() == 8)?;
    state(pid, &a[0], &a[2])?;
    owned(pid, &a[1], BLOCK_SIZE)?;
    let sd = a[0].try_borrow_data()?;
    model(pid, &a[3], &sd)?;
    let p = u32_at(&sd, 104);
    let phase_epoch = u32_at(&sd, PHASE_EPOCH);
    check(matches!(p, 3 | 6 | 8 | 10 | 13) && phase_epoch != 0 && u32_at(data, 0) == phase_epoch)?;
    let block = u16::from_le_bytes([data[6], data[7]]) as usize;
    let mut bd = a[1].try_borrow_mut_data()?;
    check(&bd[..8] == b"SEABLCK1" && &bd[8..40] == a[0].key.as_ref() && u32_at(&bd, 40) as usize == block)?;
    let rows = block_rows(p);
    let start = block * rows;
    check(start < total(&sd))?;
    let end = (start + rows).min(total(&sd));
    let (kind, local, limit) = matrix_rows(p, start)?;
    check(end <= limit)?;
    let cols = if p == 10 { FFN } else { DIM };
    let tensor = if p == 13 { 2 } else { 3 + u32_at(&sd, 108) as usize * 8 + kind };
    let first = blob(pid, &a[4], &a[3], descriptor(data), tensor, local, local + end - start, cols, 1)?;
    let sh = a[4].try_borrow_data()?;
    let row_size = row_bytes(cols);
    let value = |row: usize| {
        let offset = BLOB_HEADER + (local + row - start - first) * row_size;
        math::matrow(&sh[offset..offset + row_size], &sd, cols)
    };
    if p == 13 {
        // First maximum in row order, as the lane merge computes it.
        let (mut best, mut best_row) = (f32::NEG_INFINITY, u32::MAX);
        for row in start..end {
            let v = value(row);
            if v > best {
                best = v;
                best_row = row as u32;
            }
        }
        set_f32(&mut bd, 128, best);
        set_u32(&mut bd, 132, best_row);
    } else {
        for row in start..end {
            set_f32(&mut bd, 128 + (row - start) * 4, value(row));
        }
    }
    set_u32(&mut bd, 44, phase_epoch);
    set_u32(&mut bd, 48, p);
    set_u32(&mut bd, 52, start as u32);
    set_u32(&mut bd, 56, (end - start) as u32);
    Ok(())
}

pub(super) fn merge(pid: &Pubkey, a: &[AccountInfo], data: &[u8]) -> ProgramResult {
    check(a.len() >= 4 && data.len() == 4)?;
    state(pid, &a[0], &a[1])?;
    let mut sd = a[0].try_borrow_mut_data()?;
    model(pid, &a[2], &sd)?;
    let epoch = u32_at(&sd, 120);
    check(u32_at(data, 0) == epoch)?;
    let p = u32_at(&sd, 104);
    let phase_epoch = u32_at(&sd, PHASE_EPOCH);
    check(matches!(p, 3 | 6 | 8 | 10 | 13) && phase_epoch != 0)?;
    let rows = block_rows(p);
    let mut cursor = u32_at(&sd, 116) as usize;
    check(cursor % rows == 0)?;
    for account in &a[3..] {
        check(cursor < total(&sd))?;
        owned(pid, account, BLOCK_SIZE)?;
        let bd = account.try_borrow_data()?;
        let n = rows.min(total(&sd) - cursor);
        check(&bd[..8] == b"SEABLCK1" && &bd[8..40] == a[0].key.as_ref()
            && u32_at(&bd, 40) as usize == cursor / rows && u32_at(&bd, 44) == phase_epoch
            && u32_at(&bd, 48) == p && u32_at(&bd, 52) as usize == cursor
            && u32_at(&bd, 56) as usize == n)?;
        if p == 13 {
            let value = f32_at(&bd, 128);
            if value > f32_at(&sd, 140) {
                set_f32(&mut sd, 140, value);
                set_u32(&mut sd, 128, u32_at(&bd, 132));
            }
        } else {
            let base = match p {
                3 => Q,
                6 | 10 => OUT,
                _ => GATE,
            };
            for i in 0..n {
                put(&mut sd, base + cursor + i, f32_at(&bd, 128 + i * 4));
            }
        }
        cursor += n;
    }
    if cursor == total(&sd) {
        phase(&mut sd, p + 1);
    } else {
        set_u32(&mut sd, 116, cursor as u32);
        bump(&mut sd)?;
    }
    Ok(())
}

// Reclaim blocks in bounded batches, as slices are reclaimed.
pub(super) fn close(pid: &Pubkey, a: &[AccountInfo]) -> ProgramResult {
    check(a.len() >= 3)?;
    state(pid, &a[0], &a[1])?;
    for account in &a[2..] {
        owned(pid, account, BLOCK_SIZE)?;
        let d = account.try_borrow_data()?;
        check(&d[..8] == b"SEABLCK1" && &d[8..40] == a[0].key.as_ref())?;
    }
    for account in &a[2..] {
        let balance = a[1].lamports().checked_add(account.lamports()).ok_or(E::ArithmeticOverflow)?;
        **account.try_borrow_mut_lamports()? = 0;
        **a[1].try_borrow_mut_lamports()? = balance;
        account.try_borrow_mut_data()?.fill(0);
    }
    Ok(())
}
