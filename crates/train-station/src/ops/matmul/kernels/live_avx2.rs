//! AVX2+FMA matrix products straight from live operands, with no packing.
//!
//! A left operand whose rows hold their K terms adjacently and a right operand whose K rows
//! hold their columns adjacently already feed a register tile well: each left row is one
//! sequential stream and each right row is one contiguous load. Accumulating a few K terms
//! per sweep keeps the right rows of a sweep in L1 for every row strip that reuses them, so
//! the product needs no pack buffers and no copy of either operand.
//!
//! Every output is one ascending-K FMA chain. A sweep stores its partial sums to the output
//! and the next sweep resumes from them, which moves the same value through memory and
//! changes no bit.

use super::lanes_avx2::Avx2Lanes;
use super::tile_avx2::{BiasRow, Strip, run_strip};
use crate::ops::shared::arch;

/// Loop blocking of the live kernel, sized by the caller from the cache hierarchy.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
pub(in crate::ops::matmul) struct LiveBlocking {
    /// K terms accumulated per sweep over a row block.
    pub(in crate::ops::matmul) terms: usize,
    /// Output rows swept before the next K terms.
    pub(in crate::ops::matmul) rows: usize,
    /// Output columns finished before the next column block.
    pub(in crate::ops::matmul) columns: usize,
}

/// One matrix product on live operands. Strides are in bytes.
///
/// The right operand and the output hold a row's columns adjacently. One-column products
/// never reach these drivers (`super::column`).
#[derive(Clone, Copy)]
pub(in crate::ops::matmul) struct LiveProduct<T> {
    pub(in crate::ops::matmul) rows: usize,
    pub(in crate::ops::matmul) columns: usize,
    pub(in crate::ops::matmul) terms: usize,
    pub(in crate::ops::matmul) left: *const T,
    pub(in crate::ops::matmul) left_row: isize,
    pub(in crate::ops::matmul) left_term: isize,
    pub(in crate::ops::matmul) right: *const T,
    pub(in crate::ops::matmul) right_term: isize,
    pub(in crate::ops::matmul) out: *mut T,
    pub(in crate::ops::matmul) out_row: isize,
    /// Whether the output already holds every chain's partial sum, which the product
    /// continues instead of starting from zero.
    pub(in crate::ops::matmul) resume: bool,
    /// Whether finished chains take the element's published form.
    pub(in crate::ops::matmul) publish: bool,
    /// The bias finished chains take, from the product's first column.
    pub(in crate::ops::matmul) bias: BiasRow<T>,
    pub(in crate::ops::matmul) blocking: LiveBlocking,
}

/// K terms per sweep at or below which strips are one row high.
///
/// So few terms leave the output stores as the cost, and one row is one sequential stream
/// (measured on a 1024 by 1024 output: 2.1 times faster at one term, 1.5 times at four).
const STREAM_TERMS: usize = 4;

/// A block of output rows and columns.
#[derive(Clone, Copy)]
struct Window {
    row: usize,
    rows: usize,
    column: usize,
    columns: usize,
}

/// One sweep's K terms over a window's columns that share a tile width.
#[derive(Clone, Copy)]
struct Sweep {
    window: Window,
    first_term: usize,
    terms: usize,
    /// One vector of columns: strips grow to twelve rows so twelve chains stay in flight.
    narrow: bool,
}

/// Runs the whole product.
///
/// # Safety
/// AVX2 and FMA3 are present. The operands span `rows × terms` and `terms × columns`
/// initialized elements at the given strides, and the output spans `rows × columns` elements
/// that nothing else reads or writes, initialized when the product resumes. Blocking extents
/// are nonzero.
#[target_feature(enable = "avx2,fma")]
pub(in crate::ops::matmul) unsafe fn product<T: Avx2Lanes>(product: &LiveProduct<T>) {
    let tile = 2 * T::LANES;
    let block_columns = (product.blocking.columns / tile).max(1) * tile;
    let mut column = 0usize;

    while column < product.columns {
        let columns = (product.columns - column).min(block_columns);
        let mut row = 0usize;

        while row < product.rows {
            let rows = (product.rows - row).min(product.blocking.rows);
            let window = Window {
                row,
                rows,
                column,
                columns,
            };
            // SAFETY: the window is inside the product the caller proved.
            unsafe { block(product, window) };
            row += rows;
        }

        column += columns;
    }
}

/// All K terms of one window, a few per sweep.
///
/// # Safety
/// As for [`product`]; `window` is inside the product.
#[target_feature(enable = "avx2,fma")]
unsafe fn block<T: Avx2Lanes>(product: &LiveProduct<T>, window: Window) {
    let narrow = narrow_columns::<T>(window.columns);
    let wide = window.columns - narrow;
    let mut first_term = 0usize;

    while first_term < product.terms {
        let terms = (product.terms - first_term).min(product.blocking.terms);

        if wide != 0 {
            let sweep = Sweep {
                window: Window {
                    columns: wide,
                    ..window
                },
                first_term,
                terms,
                narrow: false,
            };
            // SAFETY: the sweep's rows, columns and terms are inside the product.
            unsafe { sweep_rows(product, sweep) };
        }

        if narrow != 0 {
            let sweep = Sweep {
                window: Window {
                    column: window.column + wide,
                    columns: narrow,
                    ..window
                },
                first_term,
                terms,
                narrow: true,
            };
            // SAFETY: the sweep's rows, columns and terms are inside the product.
            unsafe { sweep_rows(product, sweep) };
        }

        first_term += terms;
    }
}

/// Trailing columns that fill at most one vector.
///
/// A six-row strip would give them only six chains, so they are swept separately in strips
/// of up to twelve rows.
#[inline]
fn narrow_columns<T: Avx2Lanes>(columns: usize) -> usize {
    if columns <= T::LANES {
        return columns;
    }

    let spill = columns % (2 * T::LANES);
    if spill <= T::LANES { spill } else { 0 }
}

/// Rows of the next strip when `left` rows remain.
///
/// Heights are chosen so each strip's widest tile keeps close to twelve chains in flight:
/// four rows by three vectors would need a seventeenth register, so wide sweeps split four
/// rows into two strips of two.
#[inline]
fn strip_rows(left: usize, sweep: Sweep, lanes: usize) -> usize {
    if sweep.narrow {
        return left.min(12);
    }
    if sweep.terms <= STREAM_TERMS {
        return 1;
    }

    match left {
        4 if sweep.window.columns > 2 * lanes => 2,
        7 | 8 | 10 => 5,
        _ => left.min(6),
    }
}

/// One sweep: every row strip of the window across the sweep's columns.
///
/// # Safety
/// As for [`product`]; `sweep` is inside the product.
#[target_feature(enable = "avx2,fma")]
unsafe fn sweep_rows<T: Avx2Lanes>(product: &LiveProduct<T>, sweep: Sweep) {
    let window = sweep.window;
    let term = sweep.first_term as isize;
    let end = window.row + window.rows;
    let last = sweep.first_term + sweep.terms == product.terms;
    let mut row = window.row;

    while row < end {
        let height = strip_rows(end - row, sweep, T::LANES);
        // SAFETY: row, column and term are inside the operands and the output.
        let strip = unsafe {
            Strip {
                left: product
                    .left
                    .byte_offset(row as isize * product.left_row + term * product.left_term),
                left_row: product.left_row,
                left_term: product.left_term,
                right: product
                    .right
                    .byte_offset(term * product.right_term)
                    .add(window.column),
                right_term: product.right_term,
                padded: false,
                out: product
                    .out
                    .byte_offset(row as isize * product.out_row)
                    .add(window.column),
                out_row: product.out_row,
                columns: window.columns,
                terms: sweep.terms,
                resume: product.resume || sweep.first_term != 0,
                publish: product.publish && last,
                bias: product.bias.from(window.column, last),
            }
        };

        // SAFETY: the strip is inside the product; a prefetch never faults.
        unsafe {
            fetch_next_rows(&strip, height);
            run_strip(&strip, height);
        }

        row += height;
    }
}

/// Requests the left rows of the following strip while this one computes.
///
/// Successive strips read left rows a whole row stride apart, which hardware prefetchers do
/// not follow once that stride passes a page.
///
/// # Safety
/// SSE is present. The addresses are hints and may lie outside the operand.
#[inline(always)]
unsafe fn fetch_next_rows<T: Avx2Lanes>(strip: &Strip<T>, height: usize) {
    if strip.left_term != size_of::<T>() as isize {
        return;
    }

    let bytes = strip.terms * size_of::<T>();
    for row in height..2 * height {
        let start = strip
            .left
            .wrapping_byte_offset(row as isize * strip.left_row);

        for offset in (0..bytes + 63).step_by(64) {
            // SAFETY: prefetch reads no memory and ignores unmapped addresses.
            unsafe {
                arch::_mm_prefetch::<{ arch::_MM_HINT_T0 }>(start.wrapping_byte_add(offset).cast());
            }
        }
    }
}
