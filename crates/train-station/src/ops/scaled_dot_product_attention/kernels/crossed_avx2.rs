//! Scores of a few query rows against row-major keys, AVX2+FMA.
//!
//! A register tile over live key rows needs one output column per query row, so a few rows
//! leave most lanes idle. Here eight key rows are transposed in registers, eight depth terms
//! at a time, and every lane is one key's ascending-depth chain: the same chain the live
//! product runs, at eight keys per multiply.

use super::softmax_avx2::head;
use crate::ops::shared::arch;

/// Key vectors one tile rotates through. A vector's chains rest in memory between
/// eight-term steps, so the rotation hides the multiply-add latency of a step and gives
/// the next-line prefetch a step's lead on every key row.
const ROTATION: usize = 8;

/// One leaf of row-major keys: `count` rows of `depth` adjacent elements, `row` bytes apart.
#[derive(Clone, Copy)]
pub(in crate::ops::scaled_dot_product_attention) struct KeyRows {
    pub(in crate::ops::scaled_dot_product_attention) keys: *const f32,
    pub(in crate::ops::scaled_dot_product_attention) row: isize,
    pub(in crate::ops::scaled_dot_product_attention) count: usize,
    pub(in crate::ops::scaled_dot_product_attention) depth: usize,
    /// Whether to ask for key rows a tile ahead of use: the keys are beyond the second-level
    /// cache. Near keys measured a tenth slower when asked for.
    pub(in crate::ops::scaled_dot_product_attention) ahead: bool,
}

/// Packed scaled queries: `rows` adjacent rows of the leaf's depth.
pub(in crate::ops::scaled_dot_product_attention) type QueryRows = (*const f32, usize);

/// The query-major output: its first element and the elements between its rows.
pub(in crate::ops::scaled_dot_product_attention) type ScoreRows = (*mut f32, usize);

/// Where a tile goes: the output, its first key and its whole key vectors.
type Span = (ScoreRows, usize, usize);

/// Writes the query-major score tile `out.0[row · out.1 + key]`.
///
/// # Safety
/// AVX2 and FMA3 are present. The queries hold `rows × depth` initialized elements with
/// `rows` in `1..=CROSSED_ROWS` (see `tiles.rs`), the keys `count × depth`, and `out` holds `rows` exclusive rows of
/// `count` elements, `out.1 >= count` elements apart.
#[target_feature(enable = "avx2,fma")]
pub(in crate::ops::scaled_dot_product_attention) unsafe fn scores(
    queries: QueryRows,
    keys: &KeyRows,
    out: ScoreRows,
) {
    // SAFETY: the caller proved the operands; each arm names its row count.
    unsafe {
        match queries.1 {
            1 => tiles::<1>(queries.0, keys, out),
            2 => tiles::<2>(queries.0, keys, out),
            3 => tiles::<3>(queries.0, keys, out),
            4 => tiles::<4>(queries.0, keys, out),
            5 => tiles::<5>(queries.0, keys, out),
            6 => tiles::<6>(queries.0, keys, out),
            7 => tiles::<7>(queries.0, keys, out),
            _ => tiles::<8>(queries.0, keys, out),
        }
    }
}

/// Every tile of `ROWS` query rows over the leaf, then its last partial key vector.
///
/// # Safety
/// As for [`scores`] with `ROWS` query rows.
#[inline(always)]
unsafe fn tiles<const ROWS: usize>(queries: *const f32, keys: &KeyRows, out: ScoreRows) {
    let whole = keys.count / 8;

    // SAFETY: every tile starts inside the leaf and stops at its end.
    unsafe {
        for vector in (0..whole).step_by(ROTATION) {
            let span = (out, 8 * vector, (whole - vector).min(ROTATION));
            if keys.ahead {
                tile::<ROWS, true>(queries, keys, span);
            } else {
                tile::<ROWS, false>(queries, keys, span);
            }
        }
        if !keys.count.is_multiple_of(8) {
            edge::<ROWS>(queries, keys, out);
        }
    }
}

/// One tile: `ROWS` query rows by `span.2` whole vectors of keys.
///
/// # Safety
/// As for [`scores`]; the span's keys are inside the leaf.
#[inline(always)]
unsafe fn tile<const ROWS: usize, const AHEAD: bool>(
    queries: *const f32,
    keys: &KeyRows,
    span: Span,
) {
    let (out, first_key, vectors) = span;
    let depth = keys.depth;
    let whole = depth / 8 * 8;

    // SAFETY: every load is inside a key row or a query row, and every store inside the
    // tile's keys.
    unsafe {
        let mut sums = [[arch::_mm256_setzero_ps(); ROWS]; ROTATION];
        // The next tile's rows, spread over this tile's steps in ascending order.
        let next = first_key + 8 * ROTATION;
        let asked = (8 * ROTATION).div_ceil(whole.max(1));

        for term in (0..whole).step_by(8) {
            for (vector, sums) in sums.iter_mut().enumerate().take(vectors) {
                if AHEAD {
                    for row in (term + vector) * asked..(term + vector + 1) * asked {
                        ahead(keys, (next, row));
                    }
                }

                let lines = crossed(keys, first_key + 8 * vector, term);
                chain(sums, &lines, (queries.add(term), depth, 8));
            }
        }

        if whole < depth {
            for (vector, sums) in sums.iter_mut().enumerate().take(vectors) {
                let lines =
                    crossed_partial(keys, (first_key + 8 * vector, 8), (whole, depth - whole));
                chain(sums, &lines, (queries.add(whole), depth, depth - whole));
            }
        }

        for (vector, sums) in sums.iter().enumerate().take(vectors) {
            publish(sums, (out.0.add(first_key + 8 * vector), out.1), 8);
        }
    }
}

/// The leaf's last key vector when its keys are not a multiple of eight.
///
/// # Safety
/// As for [`scores`].
#[inline(always)]
unsafe fn edge<const ROWS: usize>(queries: *const f32, keys: &KeyRows, out: ScoreRows) {
    let depth = keys.depth;
    let live = keys.count % 8;
    let key = keys.count - live;

    // SAFETY: the vector's live keys and every term are inside the leaf.
    unsafe {
        let mut sums = [arch::_mm256_setzero_ps(); ROWS];

        for term in (0..depth).step_by(8) {
            let width = (depth - term).min(8);
            let lines = crossed_partial(keys, (key, live), (term, width));
            chain(&mut sums, &lines, (queries.add(term), depth, width));
        }

        publish(&sums, (out.0.add(key), out.1), live);
    }
}

/// Asks for row `row.1` of the tile starting at key `row.0` ahead of its use; a row past
/// the tile or the leaf is not asked for.
///
/// A tile reads its sixty-four rows a half line at a time, an order no hardware streamer
/// follows once the keys are outside the second-level cache. Rows asked for in ascending
/// order a tile ahead are an order it does follow. Asking in the transposition's own order,
/// or two and more tiles ahead, measured slower than not asking at all.
///
/// # Safety
/// SSE is enabled in the caller. No element is read, so any row is sound.
#[inline(always)]
unsafe fn ahead(keys: &KeyRows, row: (usize, usize)) {
    let key = row.0 + row.1;
    if row.1 >= 8 * ROTATION || key >= keys.count {
        return;
    }

    let first = keys
        .keys
        .wrapping_byte_offset(key as isize * keys.row)
        .cast::<i8>();
    for offset in (0..keys.depth * size_of::<f32>()).step_by(64) {
        // SAFETY: a prefetch names an address without reading it.
        unsafe { arch::_mm_prefetch::<{ arch::_MM_HINT_T0 }>(first.wrapping_add(offset)) };
    }
}

/// Advances every row's chain of one key vector by `factors.2` ascending terms.
///
/// # Safety
/// AVX2 and FMA3 are enabled in the caller; `factors.0` is the first row's element of the
/// first term and rows are `factors.1` elements apart.
#[inline(always)]
unsafe fn chain<const ROWS: usize>(
    sums: &mut [arch::__m256; ROWS],
    lines: &[arch::__m256; 8],
    factors: (*const f32, usize, usize),
) {
    let (first, stride, width) = factors;
    let mut chains = *sums;

    for (offset, &line) in lines.iter().enumerate().take(width) {
        for (row, sum) in chains.iter_mut().enumerate() {
            // SAFETY: the term is inside the row's depth; the rest is register arithmetic.
            unsafe {
                let factor = arch::_mm256_broadcast_ss(&*first.add(row * stride + offset));
                *sum = arch::_mm256_fmadd_ps(factor, line, *sum);
            }
        }
    }

    *sums = chains;
}

/// Stores one key vector of every row. A NaN chain keeps the payload the hardware gave it:
/// nothing published keeps a NaN's payload.
///
/// # Safety
/// `placed.0` is the first row's element of the vector's first key, rows are `placed.1`
/// elements apart, and `live` keys of the vector are inside the tile.
#[inline(always)]
unsafe fn publish<const ROWS: usize>(
    sums: &[arch::__m256; ROWS],
    placed: (*mut f32, usize),
    live: usize,
) {
    // SAFETY: the caller proved the stores; registers hold the finished chains.
    unsafe {
        for (row, &sum) in sums.iter().enumerate() {
            let line = placed.0.add(row * placed.1);

            if live == 8 {
                arch::_mm256_storeu_ps(line, sum);
            } else {
                arch::_mm256_maskstore_ps(line, head(live), sum);
            }
        }
    }
}

/// Eight terms of eight key rows, transposed: vector `offset` holds term `term + offset` of
/// keys `key ..`, one key per lane.
///
/// # Safety
/// AVX2 is enabled in the caller; eight keys from `key` and eight terms from `term` are
/// inside the leaf.
#[inline(always)]
unsafe fn crossed(keys: &KeyRows, key: usize, term: usize) -> [arch::__m256; 8] {
    // SAFETY: each half is four terms of the eight key rows.
    unsafe {
        let base = keys.keys.byte_offset(key as isize * keys.row).add(term);
        let low = crossed_half(base, keys.row);
        let high = crossed_half(base.add(4), keys.row);
        [
            low[0], low[1], low[2], low[3], high[0], high[1], high[2], high[3],
        ]
    }
}

/// Four terms of eight key rows `row` bytes apart, transposed.
///
/// Rows `n` and `n + 4` are loaded as the halves of one register, so the transposition is
/// two in-lane stages: sixteen shuffles for an eight-by-eight block where three stages of
/// whole-register loads take twenty-four, and shuffles share a port with the multiply-adds.
///
/// # Safety
/// AVX2 is enabled in the caller; four elements at `base` in each of the eight rows are
/// initialized.
#[inline(always)]
unsafe fn crossed_half(base: *const f32, row: isize) -> [arch::__m256; 4] {
    // SAFETY: the caller proved the eight loads; the rest is register arithmetic.
    unsafe {
        let upper = base.byte_offset(4 * row);
        let first = paired(base, upper);
        let second = paired(base.byte_offset(row), upper.byte_offset(row));
        let third = paired(base.byte_offset(2 * row), upper.byte_offset(2 * row));
        let fourth = paired(base.byte_offset(3 * row), upper.byte_offset(3 * row));

        let (low_even, high_even) = (
            arch::_mm256_unpacklo_ps(first, second),
            arch::_mm256_unpackhi_ps(first, second),
        );
        let (low_odd, high_odd) = (
            arch::_mm256_unpacklo_ps(third, fourth),
            arch::_mm256_unpackhi_ps(third, fourth),
        );

        [
            arch::_mm256_shuffle_ps::<0x44>(low_even, low_odd),
            arch::_mm256_shuffle_ps::<0xee>(low_even, low_odd),
            arch::_mm256_shuffle_ps::<0x44>(high_even, high_odd),
            arch::_mm256_shuffle_ps::<0xee>(high_even, high_odd),
        ]
    }
}

/// Four elements at `low` in the low half and four at `high` in the high half.
///
/// # Safety
/// AVX is enabled in the caller; both loads are initialized.
#[inline(always)]
unsafe fn paired(low: *const f32, high: *const f32) -> arch::__m256 {
    // SAFETY: the caller proved both loads.
    unsafe {
        arch::_mm256_insertf128_ps::<1>(
            arch::_mm256_castps128_ps256(arch::_mm_loadu_ps(low)),
            arch::_mm_loadu_ps(high),
        )
    }
}

/// [`crossed`] at a leaf's edge: `rows.1 <= 8` keys and `terms.1 <= 8` terms, with zeros in
/// every other lane and vector.
///
/// # Safety
/// AVX2 is present; the named keys and terms are inside the leaf.
#[inline(never)]
#[target_feature(enable = "avx2")]
unsafe fn crossed_partial(
    keys: &KeyRows,
    rows: (usize, usize),
    terms: (usize, usize),
) -> [arch::__m256; 8] {
    let (key, live) = rows;
    let (term, width) = terms;
    let mut padded = [[0.0f32; 8]; 8];

    // SAFETY: each read is one live term of one live key row.
    unsafe {
        let base = keys.keys.byte_offset(key as isize * keys.row).add(term);

        for (row, line) in padded.iter_mut().enumerate().take(live) {
            let source = base.byte_offset(row as isize * keys.row);
            for (offset, element) in line.iter_mut().enumerate().take(width) {
                *element = source.add(offset).read();
            }
        }

        let whole = KeyRows {
            keys: padded.as_ptr().cast(),
            row: size_of::<[f32; 8]>() as isize,
            count: 8,
            depth: 8,
            ahead: false,
        };
        crossed(&whole, 0, 0)
    }
}
