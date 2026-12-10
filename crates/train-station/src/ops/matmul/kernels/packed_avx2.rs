//! AVX2+FMA macro kernel over fixed-stride packs.
//!
//! Packing pays when the right operand's row stride is a multiple of the L1 way size, because
//! a live tile's K rows then land in the same cache sets. Packs here give every panel the
//! full register tile's stride, also at the edges, so one tile reads full and partial panels
//! alike and masks keep partial tiles inside their live elements. Slots past a panel's live
//! rows or columns are never written and never read.

use super::lanes_avx2::{Avx2Lanes, SQUARE};
use super::tile_avx2::{BiasRow, Strip, run_strip};
use crate::ops::shared::arch;

/// Rows of one left panel: with two vectors of columns they fill twelve accumulators.
pub(in crate::ops::matmul) const PANEL_ROWS: usize = 6;

/// K rows a right-panel copy requests ahead of the row it reads.
const PACK_AHEAD: isize = 8;

/// Columns of one right panel for element `T`.
#[inline]
pub(in crate::ops::matmul) const fn panel_columns<T: Avx2Lanes>() -> usize {
    2 * T::LANES
}

/// A window of a live operand to pack. Strides are in bytes.
#[derive(Clone, Copy)]
pub(in crate::ops::matmul) struct PackSource<T> {
    /// The window's first element.
    pub(in crate::ops::matmul) first: *const T,
    /// Bytes between rows of the left operand, or columns of the right operand.
    pub(in crate::ops::matmul) across: isize,
    /// Bytes between successive K terms.
    pub(in crate::ops::matmul) term: isize,
    /// Rows of the left operand, or columns of the right operand, in the window.
    pub(in crate::ops::matmul) extent: usize,
    pub(in crate::ops::matmul) terms: usize,
}

/// The left operand of a macro block, addressed in bytes from the block's first row and term.
///
/// A packed left operand stores panels of [`PANEL_ROWS`] rows K-major. A live one is read in
/// place: its rows already hold their K terms adjacently, so it needs no copy.
#[derive(Clone, Copy)]
pub(in crate::ops::matmul) struct BlockLeft<T> {
    pub(in crate::ops::matmul) first: *const T,
    /// Bytes per row between the starts of successive row strips.
    pub(in crate::ops::matmul) strip: isize,
    /// Bytes between rows inside a strip.
    pub(in crate::ops::matmul) row: isize,
    /// Bytes between successive K terms.
    pub(in crate::ops::matmul) term: isize,
}

impl<T> BlockLeft<T> {
    /// A pack written by [`pack_left`] for `terms` K terms.
    #[inline]
    pub(in crate::ops::matmul) const fn packed(first: *const T, terms: usize) -> Self {
        let element = size_of::<T>() as isize;
        Self {
            first,
            strip: terms as isize * element,
            row: element,
            term: PANEL_ROWS as isize * element,
        }
    }

    /// A live operand whose rows are `row` bytes apart and whose K terms are `term` apart.
    #[inline]
    pub(in crate::ops::matmul) const fn live(first: *const T, row: isize, term: isize) -> Self {
        Self {
            first,
            strip: row,
            row,
            term,
        }
    }
}

/// One macro block: left rows by packed right columns for one run of K terms.
#[derive(Clone, Copy)]
pub(in crate::ops::matmul) struct PackedBlock<T> {
    pub(in crate::ops::matmul) rows: usize,
    pub(in crate::ops::matmul) columns: usize,
    pub(in crate::ops::matmul) terms: usize,
    pub(in crate::ops::matmul) left: BlockLeft<T>,
    /// A pack written by [`pack_right`] for this block's columns and terms.
    pub(in crate::ops::matmul) right: *const T,
    /// The block's first output element; a row's columns are adjacent.
    pub(in crate::ops::matmul) out: *mut T,
    pub(in crate::ops::matmul) out_row: isize,
    /// Chains continue from the output left by the previous K terms.
    pub(in crate::ops::matmul) resume: bool,
    /// These terms end the chains and the element publishes them.
    pub(in crate::ops::matmul) publish: bool,
    /// The bias these terms' finished chains take, from the block's first column.
    pub(in crate::ops::matmul) bias: BiasRow<T>,
}

/// Packs left rows into panels of [`PANEL_ROWS`] rows, K-major, one slot per panel row.
///
/// # Safety
/// `source` spans `extent × terms` initialized elements. `dest` holds
/// `extent.next_multiple_of(PANEL_ROWS) × terms` exclusive elements.
#[target_feature(enable = "avx2")]
pub(in crate::ops::matmul) unsafe fn pack_left<T: Copy>(source: PackSource<T>, dest: *mut T) {
    let mut row = 0usize;

    while row < source.extent {
        let live = (source.extent - row).min(PANEL_ROWS);

        // SAFETY: rows and terms are inside the source window; each panel owns its slots.
        unsafe {
            let panel = dest.add(row * source.terms);

            // One row at a time keeps the read sequential; the six write streams of a panel
            // stay within a few lines of each other.
            for lane in 0..live {
                let from = source
                    .first
                    .byte_offset((row + lane) as isize * source.across);
                for term in 0..source.terms {
                    let value = from.byte_offset(term as isize * source.term).read();
                    panel.add(term * PANEL_ROWS + lane).write(value);
                }
            }
        }

        row += PANEL_ROWS;
    }
}

/// Packs right columns into panels of [`panel_columns`] columns, K-major, one slot per column.
/// The slots of a last panel past its columns are zeros.
///
/// # Safety
/// AVX2 is present. `source` spans `terms × extent` initialized elements. `dest` holds
/// `terms × extent.next_multiple_of(panel_columns())` exclusive elements.
#[target_feature(enable = "avx2")]
pub(in crate::ops::matmul) unsafe fn pack_right<T: Avx2Lanes>(source: PackSource<T>, dest: *mut T) {
    let width = panel_columns::<T>();
    let adjacent = source.across == size_of::<T>() as isize;
    let mut column = 0usize;

    while column < source.extent {
        let live = (source.extent - column).min(width);

        // SAFETY: columns and terms are inside the source window; each panel owns its slots.
        unsafe {
            let panel = dest.add(column * source.terms);
            let from = source.first.byte_offset(column as isize * source.across);

            if adjacent && live == width {
                for term in 0..source.terms {
                    let row = from.byte_offset(term as isize * source.term);
                    // A panel walks down K rows a whole row stride apart, which hardware
                    // prefetchers do not follow.
                    arch::_mm_prefetch::<{ arch::_MM_HINT_T0 }>(
                        row.wrapping_byte_offset(PACK_AHEAD * source.term).cast(),
                    );
                    let slots = panel.add(term * width);
                    T::store(slots, T::load(row));
                    T::store(slots.add(T::LANES), T::load(row.add(T::LANES)));
                }
            } else {
                if live != width {
                    // Tiles load whole vectors from a panel: its unused columns are zeros.
                    for term in 0..source.terms {
                        for slot in (0..width).step_by(T::LANES) {
                            T::store(panel.add(term * width + slot), T::zero());
                        }
                    }
                }

                let window = PackSource {
                    first: from,
                    extent: live,
                    ..source
                };
                let squared = if source.term == size_of::<T>() as isize {
                    pack_squares(window, panel)
                } else {
                    (0, 0)
                };
                pack_elements(window, panel, squared);
            }
        }

        column += width;
    }
}

/// Packs the whole squares of one panel whose columns hold their K terms adjacently:
/// `LANES` columns by `LANES` terms are transposed in registers, so every load and store
/// is one vector. Returns the `(columns, terms)` the squares covered.
///
/// # Safety
/// AVX2 is enabled in the caller. `source` spans the panel's `extent × terms` elements
/// with adjacent terms, and `panel` holds the panel's slots.
#[inline(always)]
unsafe fn pack_squares<T: Avx2Lanes>(source: PackSource<T>, panel: *mut T) -> (usize, usize) {
    let width = panel_columns::<T>();
    let columns = source.extent / T::LANES * T::LANES;
    let terms = source.terms / T::LANES * T::LANES;

    for column in (0..columns).step_by(T::LANES) {
        for term in (0..terms).step_by(T::LANES) {
            // SAFETY: the square is inside the source window and the panel.
            unsafe {
                let mut rows = [T::zero(); SQUARE];
                for (lane, row) in rows.iter_mut().enumerate().take(T::LANES) {
                    *row = T::load(
                        source
                            .first
                            .byte_offset((column + lane) as isize * source.across)
                            .add(term),
                    );
                }

                let slots = panel.add(term * width + column);
                for (step, &lanes) in T::transpose(rows).iter().enumerate().take(T::LANES) {
                    T::store(slots.add(step * width), lanes);
                }
            }
        }
    }

    (columns, terms)
}

/// Packs the elements of one panel outside the `squared` columns and terms, one at a time.
///
/// # Safety
/// `source` spans the panel's `extent × terms` elements and `panel` holds its slots.
#[inline(always)]
unsafe fn pack_elements<T: Avx2Lanes>(
    source: PackSource<T>,
    panel: *mut T,
    squared: (usize, usize),
) {
    let width = panel_columns::<T>();

    for term in 0..source.terms {
        // The squares hold these terms' first columns already.
        let first = if term < squared.1 { squared.0 } else { 0 };
        // SAFETY: the term and its columns are inside the source window and the panel.
        unsafe {
            let row = source.first.byte_offset(term as isize * source.term);
            for lane in first..source.extent {
                let value = row.byte_offset(lane as isize * source.across).read();
                panel.add(term * width + lane).write(value);
            }
        }
    }
}

/// Runs one macro block: every right panel against every left row strip.
///
/// # Safety
/// AVX2 and FMA3 are present. `left` addresses the block's rows for `terms` K terms, `right`
/// is a pack of the block's columns written by [`pack_right`] with [`panel_columns`] for the
/// same `terms`, and the block's output elements are exclusive.
#[target_feature(enable = "avx2,fma")]
pub(in crate::ops::matmul) unsafe fn block<T: Avx2Lanes>(block: &PackedBlock<T>) {
    let width = panel_columns::<T>();
    let element = size_of::<T>() as isize;
    let mut column = 0usize;

    // The right panel stays in L1 while the left rows stream past it.
    while column < block.columns {
        let columns = (block.columns - column).min(width);
        let mut row = 0usize;

        while row < block.rows {
            let height = (block.rows - row).min(PANEL_ROWS);

            // SAFETY: the left rows, the right panel and the output tile are inside the block.
            unsafe {
                let strip = Strip {
                    left: block
                        .left
                        .first
                        .byte_offset(row as isize * block.left.strip),
                    left_row: block.left.row,
                    left_term: block.left.term,
                    right: block.right.add(column * block.terms),
                    right_term: width as isize * element,
                    padded: true,
                    out: block
                        .out
                        .byte_offset(row as isize * block.out_row)
                        .add(column),
                    out_row: block.out_row,
                    columns,
                    terms: block.terms,
                    resume: block.resume,
                    publish: block.publish,
                    bias: block.bias.from(column, true),
                };
                fetch_tile(&strip, height);
                run_strip(&strip, height);
            }

            row += PANEL_ROWS;
        }

        column += width;
    }
}

/// Requests a tile's output rows before its K loop, which runs long enough to hide the miss.
///
/// # Safety
/// SSE is present. The addresses are hints.
#[inline(always)]
unsafe fn fetch_tile<T: Avx2Lanes>(strip: &Strip<T>, height: usize) {
    for row in 0..height {
        let line = strip.out.wrapping_byte_offset(row as isize * strip.out_row);

        // SAFETY: prefetch reads no memory and ignores unmapped addresses.
        unsafe {
            arch::_mm_prefetch::<{ arch::_MM_HINT_T0 }>(line.cast());
            arch::_mm_prefetch::<{ arch::_MM_HINT_T0 }>(
                line.wrapping_add(strip.columns - 1).cast(),
            );
        }
    }
}
