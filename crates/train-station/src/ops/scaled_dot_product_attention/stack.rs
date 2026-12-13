//! Leaf triples `(maximum, sum, output)` of a group's rows on the binary level stack, and the
//! final divide. A published output is `+0.0` for either zero and `f32::NAN` for any NaN.
//!
//! Every row of a group meets the same leaves, so one occupancy word serves the group. A
//! combine rescales both sides to the larger maximum with two rounded products and one
//! rounded sum per element, earlier keys on the left.

use super::forward::GROUP;
use super::softmax::{LeafStatistics, exp};
#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
use crate::ops::shared::arch;
use crate::ops::shared::simd::Isa;

/// A group's rows of value sums: `rows × values` adjacent elements.
#[derive(Clone, Copy)]
pub(super) struct Block {
    pub(super) outputs: *mut f32,
    pub(super) rows: usize,
    pub(super) values: usize,
    pub(super) isa: Option<Isa>,
}

/// The level stack of one group. Level `n` holds `2^n` leaves.
pub(super) struct Levels {
    /// `levels × GROUP × values` output rows.
    outputs: *mut f32,
    /// `levels` statistics.
    statistics: *mut LeafStatistics,
    occupied: u64,
}

impl Levels {
    /// # Safety
    /// `outputs` holds `GROUP × values` and `statistics` one exclusive element for every
    /// level the group's leaves can reach.
    pub(super) const unsafe fn new(outputs: *mut f32, statistics: *mut LeafStatistics) -> Self {
        Self {
            outputs,
            statistics,
            occupied: 0,
        }
    }

    /// Pushes the next leaf, folding it into every occupied level below the first free one.
    /// The block and `leaf` are left holding the folded triple.
    ///
    /// # Safety
    /// The block holds the leaf's initialized exclusive outputs, and the host supports its
    /// ISA.
    pub(super) unsafe fn push(&mut self, block: &Block, leaf: &mut LeafStatistics) {
        let stride = GROUP * block.values;
        let mut level = 0usize;

        // SAFETY: an occupied level holds an initialized triple for the block's rows, and the
        // first free level is inside the stack.
        unsafe {
            while self.occupied & (1u64 << level) != 0 {
                let earlier = (
                    self.outputs.add(level * stride).cast_const(),
                    &*self.statistics.add(level),
                );
                combine(earlier, block, leaf);
                self.occupied &= !(1u64 << level);
                level += 1;
            }

            std::ptr::copy_nonoverlapping(
                block.outputs,
                self.outputs.add(level * stride),
                block.rows * block.values,
            );
            self.statistics.add(level).write(*leaf);
        }

        self.occupied |= 1u64 << level;
    }

    /// Folds every occupied level into the block and `leaf`, lowest level first.
    ///
    /// # Safety
    /// At least one leaf was pushed with this block's shape; the block's outputs are
    /// exclusive.
    pub(super) unsafe fn fold(&mut self, block: &Block, leaf: &mut LeafStatistics) {
        let stride = GROUP * block.values;
        let lowest = self.occupied.trailing_zeros() as usize;
        let mut higher = self.occupied & !(1u64 << lowest);

        // SAFETY: every occupied level holds an initialized triple for the block's rows.
        unsafe {
            std::ptr::copy_nonoverlapping(
                self.outputs.add(lowest * stride),
                block.outputs,
                block.rows * block.values,
            );
            *leaf = self.statistics.add(lowest).read();

            while higher != 0 {
                let level = higher.trailing_zeros() as usize;
                let earlier = (
                    self.outputs.add(level * stride).cast_const(),
                    &*self.statistics.add(level),
                );
                combine(earlier, block, leaf);
                higher &= higher - 1;
            }
        }

        self.occupied = 0;
    }
}

/// Folds the earlier triple into the later one, row by row.
///
/// # Safety
/// `earlier.0` and the block hold `rows × values` initialized elements, the block's exclusive,
/// and the host supports the block's ISA.
unsafe fn combine(
    earlier: (*const f32, &LeafStatistics),
    block: &Block,
    later: &mut LeafStatistics,
) {
    let (left, left_statistics) = earlier;

    for row in 0..block.rows {
        let (left_maximum, maximum) = (left_statistics.maxima[row], later.maxima[row]);
        let next = if left_maximum.is_nan() || maximum.is_nan() {
            f32::NAN
        } else if left_maximum >= maximum {
            left_maximum
        } else {
            maximum
        };

        let scales = if next == f32::NEG_INFINITY {
            (1.0, 1.0)
        } else {
            (exp(left_maximum - next), exp(maximum - next))
        };

        later.sums[row] = left_statistics.sums[row] * scales.0 + later.sums[row] * scales.1;
        later.maxima[row] = next;

        // SAFETY: the row is inside both triples.
        unsafe {
            let lines = (
                left.add(row * block.values),
                block.outputs.add(row * block.values),
            );
            let done = match block.isa {
                #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
                Some(Isa::Avx2 | Isa::Avx512) => combine_avx2(lines, block.values, scales),
                _ => 0,
            };

            for value in done..block.values {
                let later = lines.1.add(value);
                later.write(lines.0.add(value).read() * scales.0 + later.read() * scales.1);
            }
        }
    }
}

/// The whole vectors of one row's combine; returns the elements written.
///
/// # Safety
/// AVX2 is present; both lines hold `count` initialized elements, the second exclusive.
#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[target_feature(enable = "avx2")]
unsafe fn combine_avx2(lines: (*const f32, *mut f32), count: usize, scales: (f32, f32)) -> usize {
    let whole = count / 8 * 8;

    // SAFETY: each vector is inside both lines. The products round before the sum: no FMA.
    unsafe {
        let (left_scale, right_scale) = (
            arch::_mm256_set1_ps(scales.0),
            arch::_mm256_set1_ps(scales.1),
        );

        for value in (0..whole).step_by(8) {
            let left = arch::_mm256_mul_ps(arch::_mm256_loadu_ps(lines.0.add(value)), left_scale);
            let right = arch::_mm256_mul_ps(arch::_mm256_loadu_ps(lines.1.add(value)), right_scale);
            arch::_mm256_storeu_ps(lines.1.add(value), arch::_mm256_add_ps(left, right));
        }
    }

    whole
}

/// The canonical NaN of published attention outputs and statistics.
#[inline]
pub(super) fn finish(value: f32) -> f32 {
    if value.is_nan() { f32::NAN } else { value }
}

/// A published output or gradient element: the canonical NaN, and `+0.0` for either zero.
#[inline]
pub(super) fn published(value: f32) -> f32 {
    if value.is_nan() {
        f32::NAN
    } else {
        value + 0.0
    }
}

/// Where a group's finished rows go: `values` outputs and two statistics per row.
#[derive(Clone, Copy)]
pub(super) struct Published {
    pub(super) outputs: *mut f32,
    pub(super) statistics: *mut f32,
}

/// Divides each row by its sum (a row without a maximum above `-inf` keeps its sums) and
/// stores the outputs and the row statistics in their published form. Returns the rows that
/// published a NaN, one bit each.
///
/// # Safety
/// The block holds the group's folded outputs; `published` holds `rows × values` outputs and
/// `rows × 2` statistics nothing else reads or writes; the host supports the block's ISA.
pub(super) unsafe fn publish(block: &Block, folded: &LeafStatistics, published: Published) -> u16 {
    let mut unordered = 0u16;

    for row in 0..block.rows {
        let (maximum, sum) = (folded.maxima[row], folded.sums[row]);
        let divide = maximum != f32::NEG_INFINITY;

        // SAFETY: the row is inside the block and the published spans.
        unsafe {
            let lines = (
                block.outputs.add(row * block.values).cast_const(),
                published.outputs.add(row * block.values),
            );
            let (done, mut any) = match block.isa {
                #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
                Some(Isa::Avx2 | Isa::Avx512) => {
                    publish_avx2(lines, block.values, divide.then_some(sum))
                }
                _ => (0, false),
            };

            for value in done..block.values {
                let sum_of_values = lines.0.add(value).read();
                let quotient = if divide {
                    sum_of_values / sum
                } else {
                    sum_of_values
                };
                any |= quotient.is_nan();
                lines.1.add(value).write(self::published(quotient));
            }

            unordered |= u16::from(any) << row;
            published.statistics.add(2 * row).write(finish(maximum));
            published.statistics.add(2 * row + 1).write(finish(sum));
        }
    }

    unordered
}

/// The whole vectors of one published row; returns the elements written and whether any
/// of them is a NaN.
///
/// # Safety
/// AVX2 is present; `lines.0` holds `count` initialized elements and `lines.1` as many
/// exclusive ones.
#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[target_feature(enable = "avx2")]
unsafe fn publish_avx2(
    lines: (*const f32, *mut f32),
    count: usize,
    divisor: Option<f32>,
) -> (usize, bool) {
    let whole = count / 8 * 8;

    // SAFETY: each vector is inside both lines.
    unsafe {
        let canonical = arch::_mm256_set1_ps(f32::NAN);
        let zero = arch::_mm256_setzero_ps();
        let mut any = zero;

        for value in (0..whole).step_by(8) {
            let mut lanes = arch::_mm256_loadu_ps(lines.0.add(value));
            if let Some(divisor) = divisor {
                lanes = arch::_mm256_div_ps(lanes, arch::_mm256_set1_ps(divisor));
            }

            // Either zero plus `+0.0` is `+0.0`; every other value is unchanged.
            lanes = arch::_mm256_add_ps(lanes, zero);
            let unordered = arch::_mm256_cmp_ps::<{ arch::_CMP_UNORD_Q }>(lanes, lanes);
            any = arch::_mm256_or_ps(any, unordered);
            arch::_mm256_storeu_ps(
                lines.1.add(value),
                arch::_mm256_blendv_ps(lanes, canonical, unordered),
            );
        }

        (whole, arch::_mm256_movemask_ps(any) != 0)
    }
}
