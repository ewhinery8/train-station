//! Leaf tiles: one chain per (group row, leaf key), written in whichever layout lets the
//! product read the leaf's rows in place.
//!
//! Row-major leaf rows are the left rows of a key-major tile `T[key][row]` against a
//! transposed pack of the group's rows. Leaf rows that are adjacent along the key axis are
//! the right rows of a query-major tile `T[row][key]` against the row pack. A few group rows
//! against row-major leaf rows also take a query-major tile, from leaf rows transposed in
//! registers. Every element is the same ascending chain in all three, so the layout never
//! changes a bit.

use super::forward::Call;
#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
use super::kernels::{crossed_avx2, crossed_avx2::KeyRows};
use super::softmax::Tile;
use crate::ops::matmul::chain::{self, ChainProduct};

const ELEMENT: isize = size_of::<f32>() as isize;

/// Group rows the in-register transposition takes in one pass.
pub(super) const CROSSED_ROWS: usize = 8;

/// How a group's leaf tiles are laid out and produced.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
pub(super) enum Layout {
    /// Key-major: live leaf rows are the left rows, the transposed row pack the right.
    Keys,
    /// Query-major: the row pack is the left rows, live key-adjacent leaf rows the right.
    Queries,
    /// Query-major from row-major leaf rows transposed in registers.
    Crossed,
}

/// One leaf tile's product: `rows` group rows against `count` leaf rows over `terms` terms.
#[derive(Clone, Copy)]
pub(super) struct Contraction {
    pub(super) layout: Layout,
    pub(super) rows: usize,
    /// Lanes per key of a key-major tile: at least `rows`.
    pub(super) lanes: usize,
    pub(super) terms: usize,
    /// The group's rows: `[terms × lanes]` for [`Layout::Keys`], `[rows × terms]` otherwise.
    pub(super) packed: *const f32,
    /// The leaf's first row, the bytes between its rows and the bytes between their terms.
    pub(super) live: *const f32,
    pub(super) live_row: isize,
    pub(super) live_term: isize,
    pub(super) count: usize,
    /// Elements per row of a query-major tile: at least `count`. Elements past `count` are
    /// written as `+0.0`.
    pub(super) span: usize,
    pub(super) out: *mut f32,
}

/// Writes the tile and returns its shape.
///
/// # Safety
/// The host supports the call's ISA. The pack and the leaf rows are initialized in the form
/// the layout names (term-adjacent leaf rows for [`Layout::Crossed`], key-adjacent ones for
/// [`Layout::Queries`]), and `out` holds `count × lanes` exclusive elements for a key-major
/// tile, `rows × span` for a query-major one.
pub(super) unsafe fn tile(call: &Call, contraction: &Contraction) -> Tile {
    let Contraction {
        layout,
        rows,
        lanes,
        terms,
        packed,
        live,
        count,
        span,
        out,
        ..
    } = *contraction;
    let key_major = layout == Layout::Keys;

    let product =
        |shape: (usize, usize), left: (*const f32, isize, isize), right: (*const f32, isize)| {
            ChainProduct {
                rows: shape.0,
                columns: shape.1,
                terms,
                left: left.0,
                left_row: left.1,
                left_term: left.2,
                right: right.0,
                right_term: right.1,
                out,
                out_row: if key_major { lanes } else { span } as isize * ELEMENT,
                resume: false,
                // Nothing published keeps a NaN's payload, so the chains keep the hardware's.
                publish: false,
                blocking: call.blocking,
            }
        };

    // SAFETY: the caller proved the operands in the layout's form and the tile's elements.
    unsafe {
        match layout {
            Layout::Keys => chain::product(
                call.isa,
                &product(
                    (count, lanes),
                    (live, contraction.live_row, contraction.live_term),
                    (packed, lanes as isize * ELEMENT),
                ),
            ),
            Layout::Queries => chain::product(
                call.isa,
                &product(
                    (rows, count),
                    (packed, terms as isize * ELEMENT, ELEMENT),
                    (live, contraction.live_term),
                ),
            ),
            #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
            Layout::Crossed => {
                let keys = KeyRows {
                    keys: live,
                    row: contraction.live_row,
                    count,
                    depth: terms,
                    ahead: call.distant,
                };
                crossed_avx2::scores((packed, rows), &keys, (out, span));
            }
            #[cfg(not(any(target_arch = "x86", target_arch = "x86_64")))]
            Layout::Crossed => unreachable!("only the AVX2 kernels choose a crossed tile"),
        }

        if !key_major {
            for row in 0..rows {
                std::ptr::write_bytes(out.add(row * span + count), 0, span - count);
            }
        }
    }

    Tile {
        scores: out,
        rows,
        count,
        row_stride: if key_major {
            ELEMENT
        } else {
            span as isize * ELEMENT
        },
        key_stride: if key_major {
            lanes as isize * ELEMENT
        } else {
            ELEMENT
        },
    }
}
