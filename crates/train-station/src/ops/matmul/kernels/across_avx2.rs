//! AVX2+FMA products of a few rows against a right operand whose columns are apart.
//!
//! A right operand that holds each column's K terms adjacently, as the weight of a linear
//! projection does, gives a tile no K row to load: a row of the tile is one element from
//! each of its columns. Squares of `LANES` columns by `LANES` terms are transposed in
//! registers instead, so each column stays one sequential stream and every load is a whole
//! vector. A few rows then cost a few fused multiply-adds per transposed vector, and the
//! right operand is read once without a pack.
//!
//! Every output is one ascending-K FMA chain: a lane of an accumulator takes its column's
//! terms in order, eight to a square.

use super::lanes_avx2::{Avx2Lanes, SQUARE};
use super::tile_avx2::BiasRow;
use crate::kernel::ACROSS_ROWS;

/// Vectors of columns a band keeps in flight at most. With up to four rows that is twelve
/// chains, as many as a register tile holds: enough to cover the latency of a fused
/// multiply-add on two units. It also bounds the column streams a band reads at once to
/// three vectors of them, which the stream prefetchers of the cores this runs on follow.
const VECTORS: usize = 3;

/// One product on live operands. Strides are in bytes.
#[derive(Clone, Copy)]
pub(in crate::ops::matmul) struct AcrossProduct<T> {
    /// At most [`ACROSS_ROWS`].
    pub(in crate::ops::matmul) rows: usize,
    pub(in crate::ops::matmul) columns: usize,
    pub(in crate::ops::matmul) terms: usize,
    pub(in crate::ops::matmul) left: *const T,
    pub(in crate::ops::matmul) left_row: isize,
    pub(in crate::ops::matmul) left_term: isize,
    /// The first column's first K term; a column's terms are adjacent.
    pub(in crate::ops::matmul) right: *const T,
    pub(in crate::ops::matmul) right_column: isize,
    /// The first output; a row's columns are adjacent.
    pub(in crate::ops::matmul) out: *mut T,
    pub(in crate::ops::matmul) out_row: isize,
    /// Whether finished chains take the element's published form.
    pub(in crate::ops::matmul) publish: bool,
    /// The bias finished chains take, from the product's first column.
    pub(in crate::ops::matmul) bias: BiasRow<T>,
}

/// Runs the whole product.
///
/// # Safety
/// AVX2 and FMA3 are present. The operands span `rows × terms` and `terms × columns`
/// initialized elements at the given strides, the bias the product's columns, and the
/// output spans `rows × columns` elements that nothing else reads or writes.
#[target_feature(enable = "avx2,fma")]
pub(in crate::ops::matmul) unsafe fn product<T: Avx2Lanes>(product: &AcrossProduct<T>) {
    // Twelve chains stay in flight where the rows allow it.
    let vectors = (12 / product.rows.max(1)).clamp(1, VECTORS);
    let mut column = 0usize;

    while column < product.columns {
        let width = (product.columns - column).min(vectors * T::LANES);
        // SAFETY: the band's columns are inside the product.
        unsafe { band(product, column, width) };
        column += width;
    }
}

/// Every K term of the `width` columns from `column`, at most [`VECTORS`] vectors.
///
/// # Safety
/// As for [`product`]; the columns are inside the product.
#[inline(always)]
unsafe fn band<T: Avx2Lanes>(product: &AcrossProduct<T>, column: usize, width: usize) {
    let vectors = width.div_ceil(T::LANES);
    let whole = product.terms / T::LANES * T::LANES;

    // SAFETY: every square is inside the band's columns and the product's terms; masks
    // keep the last square of each inside its live terms and columns.
    unsafe {
        let mut sums = [[T::zero(); VECTORS]; ACROSS_ROWS];

        for term in (0..whole).step_by(T::LANES) {
            for (vector, at) in (column..column + width).step_by(T::LANES).enumerate() {
                let live = (column + width - at).min(T::LANES);
                let square = square(product, (at, live), (term, T::LANES));
                chains(product, &square, (&mut sums[..product.rows], vector));
            }
        }

        if whole != product.terms {
            for (vector, at) in (column..column + width).step_by(T::LANES).enumerate() {
                let live = (column + width - at).min(T::LANES);
                let square = square(product, (at, live), (whole, product.terms - whole));
                chains(product, &square, (&mut sums[..product.rows], vector));
            }
        }

        let tail = width - (vectors - 1) * T::LANES;
        let edge = (tail != T::LANES).then(|| T::head(tail));
        let bias = product.bias.from(column, true);

        for (row, sums) in sums.iter().enumerate().take(product.rows) {
            let line = product
                .out
                .byte_offset(row as isize * product.out_row)
                .add(column);
            for (vector, &sum) in sums.iter().enumerate().take(vectors) {
                let mask = if vector + 1 == vectors { edge } else { None };
                let value = if product.publish {
                    T::publish(sum)
                } else {
                    sum
                };
                // One rounding after the finished chain.
                let value = match bias.lanes(vector * T::LANES, mask) {
                    Some(lanes) => T::add(value, lanes),
                    None => value,
                };
                match mask {
                    Some(mask) => T::store_head(line.add(vector * T::LANES), mask, value),
                    None => T::store(line.add(vector * T::LANES), value),
                }
            }
        }
    }
}

/// Successive K terms of one vector of columns, transposed.
struct Square<T: Avx2Lanes> {
    /// Vector `step` holds term `first + step` of each column, and zero for a column
    /// past the live ones.
    lanes: [T::Vector; SQUARE],
    first: usize,
    /// Terms the square holds, at most `LANES`.
    terms: usize,
}

/// The `terms.1` K terms from `terms.0` of the `columns.1` columns from `columns.0`.
///
/// # Safety
/// As for [`product`]; the columns and the terms are inside it, and there are at most
/// `LANES` of each.
#[inline(always)]
unsafe fn square<T: Avx2Lanes>(
    product: &AcrossProduct<T>,
    columns: (usize, usize),
    terms: (usize, usize),
) -> Square<T> {
    let (column, live) = columns;
    let (first, count) = terms;

    // SAFETY: the caller proved the columns and the terms; a mask keeps a short square
    // inside its terms.
    unsafe {
        let mask = (count != T::LANES).then(|| T::head(count));
        let mut rows = [T::zero(); SQUARE];
        for (lane, row) in rows.iter_mut().enumerate().take(live) {
            let source = product
                .right
                .byte_offset((column + lane) as isize * product.right_column)
                .add(first);
            *row = match mask {
                Some(mask) => T::load_head(source, mask),
                None => T::load(source),
            };
        }

        Square {
            lanes: T::transpose(rows),
            first,
            terms: count,
        }
    }
}

/// Adds the square's K terms to the chains `into` names, every row's accumulators and
/// the band's vector of columns the square holds: each accumulator takes the transposed
/// vectors in ascending K.
///
/// # Safety
/// As for [`product`]; `square` holds its terms of the vector's columns, and the
/// accumulators have one entry for each row of the product.
#[inline(always)]
unsafe fn chains<T: Avx2Lanes>(
    product: &AcrossProduct<T>,
    square: &Square<T>,
    into: (&mut [[T::Vector; VECTORS]], usize),
) {
    let (sums, vector) = into;

    for (row, sums) in sums.iter_mut().enumerate() {
        // SAFETY: the row holds the square's terms at its strides.
        unsafe {
            let left = product.left.byte_offset(
                row as isize * product.left_row + square.first as isize * product.left_term,
            );
            let mut sum = sums[vector];
            for (step, &lanes) in square.lanes.iter().enumerate().take(square.terms) {
                let scale = T::broadcast(left.byte_offset(step as isize * product.left_term));
                sum = T::fused(scale, lanes, sum);
            }
            sums[vector] = sum;
        }
    }
}
