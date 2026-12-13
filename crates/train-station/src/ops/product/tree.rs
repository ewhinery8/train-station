//! Canonical product tree. Same block and lane shape as the sum, with multiply.

use crate::ops::shared::canonical::{
    BLOCK, IdentityLeaf, LANES, block_spans, spans_cover, split_point,
};
use crate::ops::shared::row_walk::RowLeaf;

const STACK: usize = 64;

/// Product of `n` loads. Empty input is `1`.
pub(crate) fn product_loaded(
    n: usize,
    schedule: (u32, u32),
    mut load: impl FnMut(usize) -> f32,
) -> f32 {
    if n == 0 {
        return 1.0;
    }

    let (workers, chunk_exp) = schedule;
    let blocks = n.div_ceil(BLOCK);
    let team = if spans_cover(blocks, workers, chunk_exp) {
        workers
    } else {
        1
    };

    let (spans, count) = block_spans(blocks, team, chunk_exp);
    if count <= 1 {
        return product_blocks(n, (0, blocks), &mut load);
    }

    let mut parts = [(0usize, 0usize, 1.0f32); 4];
    for (index, span) in spans.iter().take(count).enumerate() {
        let value = product_blocks(n, (span.lo, span.hi), &mut load);
        parts[index] = (span.lo, span.hi, value);
    }

    combine_product(blocks, &parts[..count])
}

pub(crate) fn product_blocks(
    n: usize,
    blocks: (usize, usize),
    load: &mut impl FnMut(usize) -> f32,
) -> f32 {
    reduce_product_blocks(blocks, |block| leaf(n, block, load))
}

pub(super) fn product_row_blocks(row: &RowLeaf<'_>, blocks: (usize, usize)) -> f32 {
    reduce_product_blocks(blocks, |block| {
        row.block::<IdentityLeaf, true>(block, IdentityLeaf)
    })
}

fn reduce_product_blocks(blocks: (usize, usize), mut leaf: impl FnMut(usize) -> f32) -> f32 {
    let (lo, hi) = blocks;
    if lo >= hi {
        return 1.0;
    }

    let mut stack = [1.0f32; STACK];
    let mut occupied = 0u64;
    for block in lo..hi {
        push_mul(&mut stack, &mut occupied, leaf(block));
    }

    finish_mul(&stack, occupied)
}

fn leaf(n: usize, block: usize, load: &mut impl FnMut(usize) -> f32) -> f32 {
    let mut lanes = [1.0f32; LANES];
    let start = block * BLOCK;
    let limit = n.min(start + BLOCK);

    for index in start..limit {
        lanes[(index - start) % LANES] *= load(index);
    }

    let mut width = LANES / 2;
    while width >= 1 {
        for index in 0..width {
            lanes[index] *= lanes[index + width];
        }
        width /= 2;
    }

    lanes[0]
}

fn push_mul(stack: &mut [f32; STACK], occupied: &mut u64, mut value: f32) {
    let mut slot = 0u32;
    while *occupied & (1u64 << slot) != 0 {
        value *= stack[slot as usize];
        *occupied &= !(1u64 << slot);
        slot += 1;
    }

    stack[slot as usize] = value;
    *occupied |= 1u64 << slot;
}

fn finish_mul(stack: &[f32; STACK], occupied: u64) -> f32 {
    if occupied == 0 {
        return 1.0;
    }

    let lowest = occupied.trailing_zeros();
    let mut acc = stack[lowest as usize];
    let mut higher = occupied & !(1u64 << lowest);
    while higher != 0 {
        let slot = higher.trailing_zeros();
        acc *= stack[slot as usize];
        higher &= higher - 1;
    }

    acc
}

pub(crate) fn combine_product(blocks: usize, parts: &[(usize, usize, f32)]) -> f32 {
    if blocks == 0 {
        1.0
    } else {
        eval_product(0, blocks, parts)
    }
}

fn eval_product(lo: usize, hi: usize, parts: &[(usize, usize, f32)]) -> f32 {
    if let Some(part) = parts.iter().find(|part| part.0 == lo && part.1 == hi) {
        return part.2;
    }

    let span = hi - lo;
    if span <= 1 {
        return 1.0;
    }

    let mid = lo + split_point(span);
    eval_product(lo, mid, parts) * eval_product(mid, hi, parts)
}
