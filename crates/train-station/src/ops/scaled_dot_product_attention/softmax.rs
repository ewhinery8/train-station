//! One key leaf of scores turned into probabilities and row statistics, as the contract
//! defines them: the scalar walk every vector pass must reproduce bit for bit.

use crate::ops::shared::canonical::LANES;
use crate::ops::shared::lanes::{F32x1, Lanes};
use crate::ops::shared::math::exp::exp_lanes;

/// One leaf's scores for a group's rows, in either layout. Strides are in bytes.
///
/// A key-major tile holds a key's rows adjacently (`row_stride` is one element), a query-major
/// tile a row's keys (`key_stride` is one element). Every tile is one or the other. A
/// key-major tile may hold more lanes per key than rows, and a query-major tile more elements
/// per row than keys: those are initialized padding, which the vector passes read and
/// overwrite freely and nothing else reads.
#[derive(Clone, Copy)]
pub(super) struct Tile {
    pub(super) scores: *mut f32,
    pub(super) rows: usize,
    pub(super) count: usize,
    pub(super) row_stride: isize,
    pub(super) key_stride: isize,
}

impl Tile {
    /// # Safety
    /// `(row, key)` is inside the tile.
    #[inline(always)]
    pub(super) unsafe fn element(&self, row: usize, key: usize) -> *mut f32 {
        // SAFETY: the caller named an element of the tile.
        unsafe {
            self.scores
                .byte_offset(row as isize * self.row_stride + key as isize * self.key_stride)
        }
    }

    /// Whether a row's keys are adjacent: a query-major tile, or any tile of one row.
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    #[inline]
    pub(super) const fn query_major(&self) -> bool {
        self.key_stride == size_of::<f32>() as isize
    }
}

/// A leaf's maximum and sum of `exp(score - maximum)` for each row of a group.
#[derive(Clone, Copy, Debug)]
pub(super) struct LeafStatistics {
    pub(super) maxima: [f32; super::forward::GROUP],
    pub(super) sums: [f32; super::forward::GROUP],
}

/// First NaN wins. A tie keeps the earlier value, including its zero sign.
#[inline(always)]
pub(super) fn first_max(left: f32, right: f32) -> f32 {
    if left.is_nan() || left >= right {
        left
    } else {
        right
    }
}

/// The exponential every lane width computes with the same bits.
#[inline]
pub(super) fn exp(value: f32) -> f32 {
    let mut result = 0.0;
    // SAFETY: the scalar lane writes one exclusive element.
    unsafe { exp_lanes(F32x1::splat(value)).store(&mut result) };
    result
}

/// The maximum of one row in ascending key order.
///
/// # Safety
/// `scores` holds `count >= 1` initialized elements `key_stride` bytes apart.
pub(super) unsafe fn row_maximum(scores: *const f32, key_stride: isize, count: usize) -> f32 {
    // SAFETY: the caller proved the row.
    unsafe {
        let mut maximum = scores.read();
        for key in 1..count as isize {
            maximum = first_max(maximum, scores.byte_offset(key * key_stride).read());
        }
        maximum
    }
}

/// Replaces one row's scores with `exp(score - maximum)` (zeros under a `-inf` maximum) and
/// returns the maximum and the 64-lane sum of those probabilities.
///
/// # Safety
/// `scores` holds `count >= 1` initialized exclusive elements `key_stride` bytes apart.
pub(super) unsafe fn row(scores: *mut f32, key_stride: isize, count: usize) -> (f32, f32) {
    // SAFETY: the caller proved the row.
    unsafe {
        let maximum = row_maximum(scores, key_stride, count);
        let mut lanes = [0.0f32; LANES];

        for key in 0..count {
            let score = scores.byte_offset(key as isize * key_stride);
            let probability = if maximum == f32::NEG_INFINITY {
                0.0
            } else {
                exp(score.read() - maximum)
            };

            score.write(probability);
            lanes[key % LANES] += probability;
        }

        (maximum, fold(&mut lanes))
    }
}

/// The lanes summed by halves.
#[inline]
pub(super) fn fold(lanes: &mut [f32; LANES]) -> f32 {
    let mut half = LANES / 2;
    while half > 0 {
        for lane in 0..half {
            lanes[lane] += lanes[lane + half];
        }
        half /= 2;
    }

    lanes[0]
}

/// Every row of the tile through [`row`].
///
/// # Safety
/// The tile holds `rows × count` initialized exclusive scores, `count >= 1`.
pub(super) unsafe fn rows(tile: &Tile, statistics: &mut LeafStatistics) {
    for index in 0..tile.rows {
        // SAFETY: the row is inside the tile.
        let (maximum, sum) = unsafe { row(tile.element(index, 0), tile.key_stride, tile.count) };
        statistics.maxima[index] = maximum;
        statistics.sums[index] = sum;
    }
}
