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
    let mut stack = [Moments::EMPTY; usize::BITS as usize];
    let mut occupied = 0usize;
    for block in 0..count.div_ceil(BLOCK_F64) {
        let mut lanes = [Moments::EMPTY; LANES_F64];
        let start = block * BLOCK_F64;
        for index in start..count.min(start + BLOCK_F64) {
            lanes[(index - start) % LANES_F64].push(f64::from(load(index)));
        }
        let mut width = LANES_F64 / 2;
        while width > 0 {
            for lane in 0..width {
                lanes[lane] = lanes[lane].combine(lanes[lane + width]);
            }
            width /= 2;
        }
        let mut partial = lanes[0];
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
