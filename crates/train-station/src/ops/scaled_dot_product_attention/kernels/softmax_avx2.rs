//! AVX2+FMA softmax of one score leaf, with the bits of the scalar walk in `softmax.rs`.
//!
//! A key-major tile is walked one key at a time with a vector across the group's rows; a
//! query-major tile one row at a time with a vector across keys. Both find the maximum with
//! `max_ps` in any order, which is the ordered maximum whenever it is finite and nonzero, and
//! repeat the ordered scalar walk for the rows where order can pick another bit pattern
//! (zeros, infinities and NaNs). Probabilities are `exp_nonpositive` per lane, which has the
//! bits of `exp_lanes` on every argument a softmax forms, and each lands in the canonical lane
//! its key index names.

use crate::ops::scaled_dot_product_attention::forward::GROUP;
use crate::ops::scaled_dot_product_attention::softmax::{LeafStatistics, Tile, fold, row_maximum};
use crate::ops::shared::arch;
use crate::ops::shared::canonical::LANES;
use crate::ops::shared::lanes::{F32x8, Lanes};
use crate::ops::shared::math::exp::exp_nonpositive;

/// `exp` is `+0.0` below this argument: `EXP_UNDERFLOW` of `ops/shared/math_exp.rs`.
const UNDERFLOW: f32 = -103.972_084;

/// Head masks: entry `8 - lanes` starts a mask of `lanes` set lanes.
static HEAD: [i32; 16] = [-1, -1, -1, -1, -1, -1, -1, -1, 0, 0, 0, 0, 0, 0, 0, 0];

/// Mask selecting the first `lanes` lanes, `1..=8`.
///
/// # Safety
/// AVX is enabled in the caller.
#[inline(always)]
pub(in crate::ops::scaled_dot_product_attention) unsafe fn head(lanes: usize) -> arch::__m256i {
    debug_assert!((1..=8).contains(&lanes));
    // SAFETY: `8 - lanes` is in `0..8`, so the eight words read are inside the table.
    unsafe { arch::_mm256_loadu_si256(HEAD.as_ptr().add(8 - lanes).cast()) }
}

/// `exp(scores - maxima)` per lane, `+0.0` in the lanes `dead` selects.
///
/// Every live lane holds a NaN or a difference at or below zero, where `exp_lanes` is
/// `exp_nonpositive` above the underflow bound and `+0.0` below it. Lanes below the bound
/// (every masked score) are computed as `exp(0)` and cleared, so they never send a vector to
/// the out-of-range exponent path.
///
/// # Safety
/// AVX2 and FMA3 are enabled in the caller.
#[inline(always)]
pub(in crate::ops::scaled_dot_product_attention) unsafe fn raised(
    scores: arch::__m256,
    maxima: arch::__m256,
    dead: arch::__m256,
) -> arch::__m256 {
    // SAFETY: register arithmetic under the caller's features.
    unsafe {
        let shifted = arch::_mm256_sub_ps(scores, maxima);
        let below =
            arch::_mm256_cmp_ps::<{ arch::_CMP_LT_OQ }>(shifted, arch::_mm256_set1_ps(UNDERFLOW));
        let cleared = arch::_mm256_or_ps(below, dead);
        let argument = arch::_mm256_andnot_ps(cleared, shifted);
        let powers = exp_nonpositive(F32x8::from_bits(arch::_mm256_castps_si256(argument)));

        arch::_mm256_andnot_ps(cleared, arch::_mm256_castsi256_ps(powers.to_bits()))
    }
}

/// Softmax of a key-major tile: probabilities in place and each row's statistics.
///
/// # Safety
/// AVX2 and FMA3 are present. The tile holds `count >= 1` keys of eight or sixteen initialized
/// exclusive lanes, its rows first, and `lanes` holds `LANES × GROUP` exclusive elements.
#[target_feature(enable = "avx2,fma")]
pub(in crate::ops::scaled_dot_product_attention) unsafe fn key_major(
    tile: &Tile,
    lanes: *mut f32,
    statistics: &mut LeafStatistics,
) {
    // SAFETY: the caller proved the tile's lanes and the lane scratch.
    unsafe {
        if tile.key_stride == 16 * size_of::<f32>() as isize {
            across::<2>(tile, lanes, statistics);
        } else {
            across::<1>(tile, lanes, statistics);
        }
    }
}

/// `VECTORS` vectors of rows down every key of the tile.
///
/// # Safety
/// As for [`key_major`] with `8 × VECTORS` lanes per key.
#[inline(always)]
unsafe fn across<const VECTORS: usize>(
    tile: &Tile,
    lanes: *mut f32,
    statistics: &mut LeafStatistics,
) {
    let walk = (tile.scores, tile.key_stride, tile.count);

    // SAFETY: every key's lanes are inside the tile, and the lane scratch holds `LANES`
    // vectors for each of the `VECTORS` row vectors.
    unsafe {
        let mut maxima = [0.0f32; GROUP];
        let folded = across_maxima::<VECTORS>((walk.0.cast_const(), walk.1, walk.2));
        for (vector, &lanes) in folded.iter().enumerate() {
            arch::_mm256_storeu_ps(maxima.as_mut_ptr().add(8 * vector), lanes);
        }

        // Order can pick another bit pattern among zeros, and `max_ps` drops NaNs.
        for (index, maximum) in maxima[..tile.rows].iter_mut().enumerate() {
            if !maximum.is_finite() || *maximum == 0.0 {
                *maximum = row_maximum(tile.scores.add(index), tile.key_stride, tile.count);
            }
        }

        let mut held = [arch::_mm256_setzero_ps(); VECTORS];
        for (vector, held) in held.iter_mut().enumerate() {
            *held = arch::_mm256_loadu_ps(maxima.as_ptr().add(8 * vector));
        }

        let mut sums = [0.0f32; GROUP];
        let summed = across_exp::<VECTORS>(walk, held, lanes);
        for (vector, &lanes) in summed.iter().enumerate() {
            arch::_mm256_storeu_ps(sums.as_mut_ptr().add(8 * vector), lanes);
        }

        for index in 0..tile.rows {
            // A NaN sum under a finite maximum is a NaN score `max_ps` dropped: the ordered
            // maximum is that NaN.
            statistics.maxima[index] = if sums[index].is_nan() && maxima[index].is_finite() {
                f32::NAN
            } else {
                maxima[index]
            };
            statistics.sums[index] = sums[index];
        }
    }
}

/// The maximum of each lane in any order, ignoring NaNs: `-inf` where a lane has no other
/// value.
///
/// # Safety
/// AVX2 is enabled in the caller. `walk` is the first key's first lane, the byte stride
/// between keys and the key count; every key holds `8 × VECTORS` initialized lanes.
#[inline(always)]
unsafe fn across_maxima<const VECTORS: usize>(
    walk: (*const f32, isize, usize),
) -> [arch::__m256; VECTORS] {
    let (base, key_stride, count) = walk;

    // SAFETY: each load is one key's lanes.
    unsafe {
        let mut maxima = [[arch::_mm256_set1_ps(f32::NEG_INFINITY); VECTORS]; 4];
        let mut key = 0usize;

        while key + 4 <= count {
            for (chain, maxima) in maxima.iter_mut().enumerate() {
                let line = base.byte_offset((key + chain) as isize * key_stride);
                for (vector, maximum) in maxima.iter_mut().enumerate() {
                    *maximum =
                        arch::_mm256_max_ps(arch::_mm256_loadu_ps(line.add(8 * vector)), *maximum);
                }
            }
            key += 4;
        }

        while key < count {
            let line = base.byte_offset(key as isize * key_stride);
            for (vector, maximum) in maxima[0].iter_mut().enumerate() {
                *maximum =
                    arch::_mm256_max_ps(arch::_mm256_loadu_ps(line.add(8 * vector)), *maximum);
            }
            key += 1;
        }

        let mut folded = [arch::_mm256_setzero_ps(); VECTORS];
        for (vector, folded) in folded.iter_mut().enumerate() {
            *folded = arch::_mm256_max_ps(
                arch::_mm256_max_ps(maxima[0][vector], maxima[1][vector]),
                arch::_mm256_max_ps(maxima[2][vector], maxima[3][vector]),
            );
        }

        folded
    }
}

/// Replaces every key's scores with probabilities and returns the canonical lane sums of each
/// row.
///
/// # Safety
/// AVX2 and FMA3 are enabled in the caller. `walk` is as for [`across_maxima`] with exclusive
/// elements, and `lanes` holds `LANES × VECTORS` exclusive vectors.
#[inline(always)]
unsafe fn across_exp<const VECTORS: usize>(
    walk: (*mut f32, isize, usize),
    maxima: [arch::__m256; VECTORS],
    lanes: *mut f32,
) -> [arch::__m256; VECTORS] {
    let (base, key_stride, count) = walk;
    let width = 8 * VECTORS;

    // SAFETY: each load and store is one key's lanes; lane `lane` of row vector `vector` is
    // at `lanes + lane * width + 8 * vector`, inside the scratch.
    unsafe {
        let mut dead = [arch::_mm256_setzero_ps(); VECTORS];
        for (dead, &maximum) in dead.iter_mut().zip(&maxima) {
            *dead = arch::_mm256_cmp_ps::<{ arch::_CMP_EQ_OQ }>(
                maximum,
                arch::_mm256_set1_ps(f32::NEG_INFINITY),
            );
        }

        for lane in 0..LANES.min(count) {
            for vector in 0..VECTORS {
                arch::_mm256_storeu_ps(
                    lanes.add(lane * width + 8 * vector),
                    arch::_mm256_setzero_ps(),
                );
            }
        }

        for key in 0..count {
            let line = base.byte_offset(key as isize * key_stride);
            let lane = lanes.add(key % LANES * width);

            for vector in 0..VECTORS {
                let scores = arch::_mm256_loadu_ps(line.add(8 * vector));
                let lanes = raised(scores, maxima[vector], dead[vector]);
                arch::_mm256_storeu_ps(line.add(8 * vector), lanes);

                let sum = lane.add(8 * vector);
                arch::_mm256_storeu_ps(sum, arch::_mm256_add_ps(arch::_mm256_loadu_ps(sum), lanes));
            }
        }

        // Lanes no key reached hold the `+0.0` every lane starts from.
        let mut half = LANES / 2;
        while half > 0 {
            for lane in 0..half.min(count.saturating_sub(half)) {
                for offset in (0..width).step_by(8) {
                    let low = lanes.add(lane * width + offset);
                    let high = lanes.add((lane + half) * width + offset);
                    arch::_mm256_storeu_ps(
                        low,
                        arch::_mm256_add_ps(
                            arch::_mm256_loadu_ps(low),
                            arch::_mm256_loadu_ps(high),
                        ),
                    );
                }
            }
            half /= 2;
        }

        let mut sums = [arch::_mm256_setzero_ps(); VECTORS];
        for (vector, sum) in sums.iter_mut().enumerate() {
            *sum = arch::_mm256_loadu_ps(lanes.add(8 * vector));
        }

        sums
    }
}

/// Softmax of a query-major tile: probabilities in place and each row's statistics.
///
/// # Safety
/// AVX2 and FMA3 are present. The tile holds `rows × count` initialized exclusive scores with
/// adjacent keys, `count >= 1`.
#[target_feature(enable = "avx2,fma")]
pub(in crate::ops::scaled_dot_product_attention) unsafe fn query_major(
    tile: &Tile,
    statistics: &mut LeafStatistics,
) {
    for row in 0..tile.rows {
        // SAFETY: the row is inside the tile.
        let (maximum, sum) = unsafe { along(tile.element(row, 0), tile.count) };
        statistics.maxima[row] = maximum;
        statistics.sums[row] = sum;
    }
}

/// One adjacent row: probabilities in place, its maximum and its canonical sum.
///
/// # Safety
/// AVX2 and FMA3 are enabled in the caller; `scores` holds `count >= 1` initialized exclusive
/// elements.
#[inline(always)]
unsafe fn along(scores: *mut f32, count: usize) -> (f32, f32) {
    let whole = count / 8 * 8;

    // SAFETY: every load and store is inside the row; masks select only its tail.
    unsafe {
        let mut maximum = along_maximum(scores, count);
        if !maximum.is_finite() || maximum == 0.0 {
            maximum = row_maximum(scores, size_of::<f32>() as isize, count);
        }

        if maximum == f32::NEG_INFINITY {
            std::ptr::write_bytes(scores, 0, count);
            return (maximum, 0.0);
        }

        let held = arch::_mm256_set1_ps(maximum);
        let alive = arch::_mm256_setzero_ps();
        let mut sums = [arch::_mm256_setzero_ps(); 8];

        for index in (0..whole).step_by(8) {
            let lanes = raised(arch::_mm256_loadu_ps(scores.add(index)), held, alive);
            arch::_mm256_storeu_ps(scores.add(index), lanes);
            let register = index / 8 % 8;
            sums[register] = arch::_mm256_add_ps(sums[register], lanes);
        }

        let mut lanes = [0.0f32; LANES];
        for (register, &sum) in sums.iter().enumerate() {
            arch::_mm256_storeu_ps(lanes.as_mut_ptr().add(8 * register), sum);
        }

        if whole < count {
            // The tail's lanes take the same vector exponential; dead lanes are cleared so
            // they stay on its in-range path, and only live lanes reach a canonical lane.
            let mask = head(count - whole);
            let tail = arch::_mm256_maskload_ps(scores.add(whole), mask);
            let dead = arch::_mm256_xor_ps(
                arch::_mm256_castsi256_ps(mask),
                arch::_mm256_castsi256_ps(arch::_mm256_set1_epi32(-1)),
            );
            let values = raised(tail, arch::_mm256_andnot_ps(dead, held), dead);
            arch::_mm256_maskstore_ps(scores.add(whole), mask, values);

            let mut spilled = [0.0f32; 8];
            arch::_mm256_storeu_ps(spilled.as_mut_ptr(), values);
            for (offset, &value) in spilled[..count - whole].iter().enumerate() {
                lanes[(whole + offset) % LANES] += value;
            }
        }

        let sum = fold(&mut lanes);
        if sum.is_nan() && maximum.is_finite() {
            maximum = f32::NAN;
        }

        (maximum, sum)
    }
}

/// The maximum of an adjacent row in any order, ignoring NaNs.
///
/// # Safety
/// AVX2 is enabled in the caller; `scores` holds `count` initialized elements.
#[inline(always)]
unsafe fn along_maximum(scores: *const f32, count: usize) -> f32 {
    // SAFETY: every load is inside the row; the mask selects only its tail.
    unsafe {
        let floor = arch::_mm256_set1_ps(f32::NEG_INFINITY);
        let mut maxima = [floor; 4];
        let mut index = 0usize;

        while index + 32 <= count {
            for (chain, maximum) in maxima.iter_mut().enumerate() {
                *maximum = arch::_mm256_max_ps(
                    arch::_mm256_loadu_ps(scores.add(index + 8 * chain)),
                    *maximum,
                );
            }
            index += 32;
        }

        while index + 8 <= count {
            maxima[0] = arch::_mm256_max_ps(arch::_mm256_loadu_ps(scores.add(index)), maxima[0]);
            index += 8;
        }

        if index < count {
            let mask = head(count - index);
            let tail = arch::_mm256_blendv_ps(
                floor,
                arch::_mm256_maskload_ps(scores.add(index), mask),
                arch::_mm256_castsi256_ps(mask),
            );
            maxima[1] = arch::_mm256_max_ps(tail, maxima[1]);
        }

        let folded = arch::_mm256_max_ps(
            arch::_mm256_max_ps(maxima[0], maxima[1]),
            arch::_mm256_max_ps(maxima[2], maxima[3]),
        );
        let mut spilled = [0.0f32; 8];
        arch::_mm256_storeu_ps(spilled.as_mut_ptr(), folded);

        let mut maximum = f32::NEG_INFINITY;
        for &lane in &spilled {
            if lane > maximum {
                maximum = lane;
            }
        }

        maximum
    }
}
