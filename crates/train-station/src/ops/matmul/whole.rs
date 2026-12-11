//! Whole-product steps: units of driver work a vector path may run with its own loops.
//!
//! The per-tile drivers call one microkernel for each register tile. A path that owns the
//! loops around its tile can keep operands live, choose its own packs and carry chains
//! across K sweeps, so the drivers offer it each unit of work first and fall back to the
//! tile walk when it declines.

use super::kernels::gemm::{Gemm, GemmRun};
use super::kernels::microkernel::GemmElement;
use crate::kernel::across_rows;

/// Whether the few rows of `gemm` run across its right operand where it lies when a
/// whole-product driver takes the call without packs: the operand's columns are apart and
/// each holds its K terms adjacently (`crate::kernel::TileFeed::Across`).
#[inline]
pub(crate) fn reads_across<T: GemmElement>(gemm: &Gemm) -> bool {
    let bytes = T::BYTES as isize;
    gemm.right_n != bytes && gemm.right_k == bytes && gemm.rows <= across_rows(T::BYTES)
}

/// A Kc×Nc window of the right operand: `(n0, k0, nc, kc)`.
pub(crate) type RightWindow = (usize, usize, usize, usize);

/// A finished product held in scratch with its rows and columns exchanged, to copy to the
/// output it belongs to. Strides are in bytes.
#[derive(Clone, Copy)]
pub(crate) struct Transposition<T> {
    /// Scratch element `[0][0]`; a scratch row holds its columns adjacently.
    pub(crate) from: *const T,
    pub(crate) from_row: isize,
    /// The output element of scratch `[0][0]`. A scratch column is adjacent in the output,
    /// and successive columns are `to_column` bytes apart.
    pub(crate) to: *mut T,
    pub(crate) to_column: isize,
    /// The scratch rows to copy, `(first, count)`.
    pub(crate) rows: (usize, usize),
    pub(crate) columns: usize,
    /// One element per scratch row, adjacent, added to each of the row's elements; null
    /// for none.
    pub(crate) bias: *const T,
}

// SAFETY: a copy reads scratch and bias elements nothing writes while it runs and writes
// the output elements of its own rows, which no other copy of the same product holds.
unsafe impl<T> Sync for Transposition<T> {}

/// One unit of driver work on a run's matrix. Extents are `(first, count)`.
// Only the x86 whole-product driver reads the payloads; gating the variants would touch every
// construction site.
#[cfg_attr(
    not(any(target_arch = "x86", target_arch = "x86_64")),
    allow(dead_code)
)]
pub(crate) enum Step<'a, T: GemmElement> {
    /// Asks whether the path runs this call's steps; nothing is read or written.
    Probe(&'a GemmRun<T>),
    /// Every output of the matrix. `pack_right` is false when the right pack already holds
    /// the matrix's only window.
    Matrix {
        run: &'a GemmRun<T>,
        pack_right: bool,
    },
    /// Every K term of an output window on live operands.
    Window {
        run: &'a GemmRun<T>,
        rows: (usize, usize),
        columns: (usize, usize),
    },
    /// The right panels of a window whose index is `rank` modulo `workers`, into the shared
    /// pack. `share` is `(rank, workers)`.
    RightPanels {
        run: &'a GemmRun<T>,
        window: RightWindow,
        share: (usize, usize),
    },
    /// One block of output rows against a packed window.
    Block {
        run: &'a GemmRun<T>,
        rows: (usize, usize),
        window: RightWindow,
    },
    /// The rows of a finished scratch product, copied out transposed with their bias.
    Transpose(&'a Transposition<T>),
}
