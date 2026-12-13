//! Fixed F64 Welford, sum and square-sum trees for F32 normalization inputs.

use super::canonical::{BLOCK_F64, LANES_F64};

/// Counts, canonical sums, and centered moments of one logical subtree.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Moments {
    pub count: usize,
    pub total: f64,
    mean: f64,
    centered: f64,
}

impl Moments {
    const EMPTY: Self = Self {
        count: 0,
        total: 0.0,
        mean: 0.0,
        centered: 0.0,
    };

    #[inline]
    fn push(&mut self, value: f64) {
        self.count += 1;
        self.total += value;
        if self.count == 1 {
            self.mean = value;
        } else {
            let delta = value - self.mean;
            self.mean += delta / self.count as f64;
            self.centered += delta * (value - self.mean);
        }
    }

    #[inline]
    fn combine(self, right: Self) -> Self {
        if self.count == 0 {
            return right;
        }
        if right.count == 0 {
            return self;
        }
        let count = self.count + right.count;
        let delta = right.mean - self.mean;
        let fraction = right.count as f64 / count as f64;
        let correction = (delta * delta) * (self.count as f64 * fraction);
        Self {
            count,
            total: self.total + right.total,
            mean: self.mean + delta * fraction,
            centered: (self.centered + right.centered) + correction,
        }
    }

    /// Canonical sum-derived mean, independent of Welford's running mean.
    #[inline]
    pub(crate) fn mean(self) -> f64 {
        self.total / self.count as f64
    }

    #[inline]
    pub(crate) fn variance(self) -> f64 {
        self.centered / self.count as f64
    }
}

/// One source visit, with fixed logical leaves and left-before-right tree nodes.
pub(crate) fn moments(count: usize, load: impl Fn(usize) -> f32) -> Moments {
    tree(count.div_ceil(BLOCK_F64), |block| {
        let mut lanes = [Moments::EMPTY; LANES_F64];
        let start = block * BLOCK_F64;
        for index in start..count.min(start + BLOCK_F64) {
            lanes[(index - start) % LANES_F64].push(f64::from(load(index)));
        }

        fold(lanes)
    })
}

/// [`moments`] of `count` packed values. Each full lane row of a block updates the 32 lanes as
/// arrays, with the operations of [`Moments::push`] in the same order, so the bits are those of
/// the one-value-at-a-time walk on every ISA the caller compiles this body for.
///
/// # Safety
/// `values` addresses `count` initialized F32 values (possibly unaligned).
#[inline(always)]
pub(crate) unsafe fn moments_packed(values: *const f32, count: usize) -> Moments {
    tree(count.div_ceil(BLOCK_F64), |block| {
        let start = block * BLOCK_F64;
        let length = (count - start).min(BLOCK_F64);
        // SAFETY: this block is inside the caller's span.
        unsafe { packed_block(values.add(start), length) }
    })
}

/// # Safety
/// `values` addresses `length` initialized F32 values, at most one block.
#[inline(always)]
unsafe fn packed_block(values: *const f32, length: usize) -> Moments {
    let mut total = [0.0f64; LANES_F64];
    let mut mean = [0.0f64; LANES_F64];
    let mut centered = [0.0f64; LANES_F64];
    let rows = length / LANES_F64;

    for row in 0..rows {
        let mut value = [0.0f64; LANES_F64];
        for (lane, slot) in value.iter_mut().enumerate() {
            // SAFETY: full lane rows are inside the block.
            *slot = f64::from(unsafe { values.add(row * LANES_F64 + lane).read_unaligned() });
        }

        if row == 0 {
            mean = value;
            for (total, value) in total.iter_mut().zip(value) {
                *total += value;
            }
        } else {
            let count = (row + 1) as f64;
            for lane in 0..LANES_F64 {
                let delta = value[lane] - mean[lane];
                mean[lane] += delta / count;
                centered[lane] += delta * (value[lane] - mean[lane]);
                total[lane] += value[lane];
            }
        }
    }

    let mut lanes = [Moments::EMPTY; LANES_F64];
    if rows > 0 {
        for (lane, slot) in lanes.iter_mut().enumerate() {
            *slot = Moments {
                count: rows,
                total: total[lane],
                mean: mean[lane],
                centered: centered[lane],
            };
        }
    }
    for index in rows * LANES_F64..length {
        // SAFETY: the tail is inside the block.
        let value = unsafe { values.add(index).read_unaligned() };
        lanes[index % LANES_F64].push(f64::from(value));
    }

    fold(lanes)
}

/// The lane tree of one block: lane `j` joins lane `j + width` at each halving.
#[inline(always)]
fn fold(mut lanes: [Moments; LANES_F64]) -> Moments {
    let mut width = LANES_F64 / 2;
    while width > 0 {
        for lane in 0..width {
            lanes[lane] = lanes[lane].combine(lanes[lane + width]);
        }
        width /= 2;
    }

    lanes[0]
}

/// The block tree: aligned power-of-two runs of blocks join left before right.
#[inline(always)]
fn tree(blocks: usize, mut block_moments: impl FnMut(usize) -> Moments) -> Moments {
    // One block is its own tree: joining it with the empty subtree returns it unchanged.
    if blocks == 1 {
        return block_moments(0);
    }

    let mut stack = [Moments::EMPTY; usize::BITS as usize];
    let mut occupied = 0usize;
    for block in 0..blocks {
        let mut partial = block_moments(block);
        let mut slot = 0;
        while occupied & (1usize << slot) != 0 {
            partial = stack[slot].combine(partial);
            occupied &= !(1usize << slot);
            slot += 1;
        }
        stack[slot] = partial;
        occupied |= 1usize << slot;
    }

    let mut result = Moments::EMPTY;
    while occupied != 0 {
        let slot = occupied.trailing_zeros() as usize;
        result = stack[slot].combine(result);
        occupied &= occupied - 1;
    }

    result
}
