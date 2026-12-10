//! AVX2+FMA whole-product drivers: the loops around the register tile for F32 and F64.
//!
//! Two feeds reach the tile. Live operands need no copy when the right operand and the
//! output hold a row's columns adjacently. Packs are used when the schedule reserved them:
//! the right operand is copied into fixed-stride panels and the left operand is read in
//! place when its rows hold their K terms adjacently, and packed otherwise. A few rows
//! against a right operand whose columns each hold their K terms adjacently skip the tile:
//! squares of that operand are transposed in registers (`super::across_avx2`).

use super::across_avx2::AcrossProduct;
use super::gemm::GemmRun;
use super::lanes_avx2::Avx2Lanes;
use super::live_avx2::{LiveBlocking, LiveProduct, product};
use super::microkernel::GemmElement;
use super::packed_avx2::{
    BlockLeft, PANEL_ROWS, PackSource, PackedBlock, block, pack_left, pack_right, panel_columns,
};
use super::tile_avx2::BiasRow;
use crate::ops::matmul::whole::{RightWindow, Step, reads_across};

/// How a run's operands reach the register tile.
#[derive(Clone, Copy, Eq, PartialEq)]
enum Feed {
    Live,
    Packed,
    Across,
}

/// The feed for a run, or `None` when its layout needs the per-tile drivers.
fn feed<T: GemmElement + Avx2Lanes>(run: &GemmRun<T>) -> Option<Feed> {
    let gemm = &run.gemm;
    let bytes = T::BYTES as isize;

    // The tile stores whole vectors and applies no activation; it adds a bias whose
    // columns it can load as one.
    if !gemm.epilogue.is_null() || gemm.out_n != bytes {
        return None;
    }
    if !gemm.bias.is_null() && gemm.bias_stride != 0 && gemm.bias_stride != bytes {
        return None;
    }

    if run.packs.a_ptr::<T>().is_some() && run.packs.b_ptr::<T>().is_some() {
        let schedule = &run.schedule;
        let whole_panels = schedule.nc.is_multiple_of(panel_columns::<T>())
            && schedule.mc.is_multiple_of(PANEL_ROWS);
        return whole_panels.then_some(Feed::Packed);
    }

    if gemm.right_n == bytes {
        return Some(Feed::Live);
    }

    reads_across::<T>(gemm).then_some(Feed::Across)
}

/// Runs `step` and reports whether this driver took it.
///
/// # Safety
/// AVX2 and FMA3 are present. The step's run names operands that span the matrix at the
/// run's strides and offsets, packs sized for its schedule, and output elements that nothing
/// else reads or writes while the step runs.
pub(in crate::ops::matmul) unsafe fn step<T: GemmElement + Avx2Lanes>(step: Step<'_, T>) -> bool {
    // SAFETY: each arm passes on the caller's proof for the extents the step names.
    unsafe {
        match step {
            Step::Probe(run) => feed(run).is_some(),
            Step::Matrix { run, pack_right } => match feed(run) {
                Some(Feed::Live) => {
                    window(run, (0, run.gemm.rows), (0, run.gemm.n));
                    true
                }
                Some(Feed::Packed) => {
                    packed_matrix(run, pack_right);
                    true
                }
                Some(Feed::Across) => {
                    across(run, (0, run.gemm.rows), (0, run.gemm.n));
                    true
                }
                None => false,
            },
            Step::Window { run, rows, columns } => {
                if feed(run) == Some(Feed::Across) {
                    across(run, rows, columns);
                } else {
                    window(run, rows, columns);
                }
                true
            }
            Step::RightPanels { run, window, share } => {
                right_panels(run, window, share);
                true
            }
            Step::Block { run, rows, window } => {
                packed_block(run, rows, window);
                true
            }
            Step::Transpose(job) => {
                super::transpose_avx2::copy(job);
                true
            }
        }
    }
}

/// The bias row of a run whose feed [`feed`] accepted, from column `column`.
#[inline(always)]
fn bias_row<T: GemmElement + Avx2Lanes>(run: &GemmRun<T>, column: usize) -> BiasRow<T> {
    let gemm = &run.gemm;
    BiasRow::new(
        gemm.bias.wrapping_add(gemm.bias_off).cast::<T>(),
        usize::from(gemm.bias_stride != 0),
    )
    .from(column, true)
}

/// Every K term of an output window on live operands.
///
/// # Safety
/// As for [`step`]; the window is inside the matrix and its feed is live.
unsafe fn window<T: GemmElement + Avx2Lanes>(
    run: &GemmRun<T>,
    rows: (usize, usize),
    columns: (usize, usize),
) {
    let gemm = &run.gemm;
    let schedule = &run.schedule;
    let (row, row_count) = (rows.0 as isize, rows.1);
    let (column, column_count) = (columns.0 as isize, columns.1);

    // SAFETY: the offsets stay inside the operands and the output the caller proved.
    unsafe {
        let live = LiveProduct {
            rows: row_count,
            columns: column_count,
            terms: gemm.k,
            left: gemm
                .left
                .wrapping_add(run.bases.left)
                .cast::<T>()
                .byte_offset(row * gemm.left_row),
            left_row: gemm.left_row,
            left_term: gemm.left_k,
            right: gemm
                .right
                .wrapping_add(run.bases.right)
                .cast::<T>()
                .byte_offset(column * gemm.right_n),
            right_term: gemm.right_k,
            out: gemm
                .out
                .wrapping_add(run.bases.out)
                .cast::<T>()
                .byte_offset(row * gemm.out_row + column * gemm.out_n),
            out_row: gemm.out_row,
            resume: false,
            publish: gemm.finish_nan,
            bias: bias_row(run, columns.0),
            blocking: LiveBlocking {
                terms: schedule.kc.max(1),
                rows: schedule.mc.max(1),
                columns: schedule.nc.max(1),
            },
        };
        product(&live);
    }
}

/// Every K term of an output window of a few rows, on a right operand whose columns each
/// hold their K terms adjacently.
///
/// # Safety
/// As for [`step`]; the window is inside the matrix and the run's feed is [`Feed::Across`].
unsafe fn across<T: GemmElement + Avx2Lanes>(
    run: &GemmRun<T>,
    rows: (usize, usize),
    columns: (usize, usize),
) {
    let gemm = &run.gemm;
    let (row, column) = (rows.0 as isize, columns.0 as isize);

    // SAFETY: the offsets stay inside the operands and the output the caller proved.
    unsafe {
        super::across_avx2::product(&AcrossProduct {
            rows: rows.1,
            columns: columns.1,
            terms: gemm.k,
            left: gemm
                .left
                .wrapping_add(run.bases.left)
                .cast::<T>()
                .byte_offset(row * gemm.left_row),
            left_row: gemm.left_row,
            left_term: gemm.left_k,
            right: gemm
                .right
                .wrapping_add(run.bases.right)
                .cast::<T>()
                .byte_offset(column * gemm.right_n),
            right_column: gemm.right_n,
            out: gemm
                .out
                .wrapping_add(run.bases.out)
                .cast::<T>()
                .byte_offset(row * gemm.out_row + column * gemm.out_n),
            out_row: gemm.out_row,
            publish: gemm.finish_nan,
            bias: bias_row(run, columns.0),
        });
    }
}

/// The packed loops for one matrix: column blocks, then K panels, then row blocks.
///
/// # Safety
/// As for [`step`]; the run's feed is packed.
unsafe fn packed_matrix<T: GemmElement + Avx2Lanes>(run: &GemmRun<T>, pack_right: bool) {
    let gemm = &run.gemm;
    let schedule = &run.schedule;
    let mut n0 = 0usize;

    while n0 < gemm.n {
        let nc = (gemm.n - n0).min(schedule.nc);
        let mut k0 = 0usize;

        while k0 < gemm.k {
            let kc = (gemm.k - k0).min(schedule.kc);
            let window = (n0, k0, nc, kc);

            // SAFETY: the window and every row block are inside the matrix.
            unsafe {
                if pack_right {
                    right_panels(run, window, (0, 1));
                }

                let mut m0 = 0usize;
                while m0 < gemm.rows {
                    let mc = (gemm.rows - m0).min(schedule.mc);
                    packed_block(run, (m0, mc), window);
                    m0 += mc;
                }
            }

            k0 += kc;
        }

        n0 += nc;
    }
}

/// Packs the window's right panels whose index is `rank` modulo `workers`.
///
/// # Safety
/// As for [`step`]; the run holds a right pack and the window is inside the matrix. Ranks
/// of one team write disjoint panels.
unsafe fn right_panels<T: GemmElement + Avx2Lanes>(
    run: &GemmRun<T>,
    window: RightWindow,
    share: (usize, usize),
) {
    let gemm = &run.gemm;
    let (n0, k0, nc, kc) = window;
    let (rank, workers) = share;
    let Some(dest) = run.packs.b_ptr::<T>() else {
        return;
    };
    let width = panel_columns::<T>();

    // SAFETY: the window is inside the right operand and the pack holds `kc × nc` rounded
    // up to whole panels.
    unsafe {
        let first = gemm
            .right
            .wrapping_add(run.bases.right)
            .cast::<T>()
            .byte_offset(k0 as isize * gemm.right_k + n0 as isize * gemm.right_n);
        let source = PackSource {
            first,
            across: gemm.right_n,
            term: gemm.right_k,
            extent: nc,
            terms: kc,
        };

        if workers <= 1 {
            pack_right(source, dest);
            #[cfg(test)]
            note_packed(kc * nc);
            return;
        }

        let mut column = rank * width;
        while column < nc {
            let extent = (nc - column).min(width);
            pack_right(
                PackSource {
                    first: first.byte_offset(column as isize * gemm.right_n),
                    extent,
                    ..source
                },
                dest.add(column * kc),
            );
            #[cfg(test)]
            note_packed(kc * extent);
            column += workers * width;
        }
    }
}

/// Counts right-operand elements copied into the shared pack, for the pack-once tests.
#[cfg(test)]
fn note_packed(elements: usize) {
    super::pack::PACK_B_ELEMENTS.fetch_add(elements, std::sync::atomic::Ordering::Relaxed);
}

/// One block of output rows against the packed window.
///
/// # Safety
/// As for [`step`]; the right pack holds this window and the block's output rows are
/// exclusive to the caller, as is the run's left pack.
unsafe fn packed_block<T: GemmElement + Avx2Lanes>(
    run: &GemmRun<T>,
    rows: (usize, usize),
    window: RightWindow,
) {
    let gemm = &run.gemm;
    let (m0, mc) = rows;
    let (n0, k0, nc, kc) = window;
    let (Some(left_pack), Some(right_pack)) = (run.packs.a_ptr::<T>(), run.packs.b_ptr::<T>())
    else {
        return;
    };

    // SAFETY: the block is inside the operands and the output; the packs hold it.
    unsafe {
        let first = gemm
            .left
            .wrapping_add(run.bases.left)
            .cast::<T>()
            .byte_offset(m0 as isize * gemm.left_row + k0 as isize * gemm.left_k);

        // Rows that hold their K terms adjacently already are what a left panel provides.
        let left = if gemm.left_k == T::BYTES as isize {
            BlockLeft::live(first, gemm.left_row, gemm.left_k)
        } else {
            pack_left(
                PackSource {
                    first,
                    across: gemm.left_row,
                    term: gemm.left_k,
                    extent: mc,
                    terms: kc,
                },
                left_pack,
            );
            BlockLeft::packed(left_pack, kc)
        };

        block(&PackedBlock {
            rows: mc,
            columns: nc,
            terms: kc,
            left,
            right: right_pack,
            out: gemm
                .out
                .wrapping_add(run.bases.out)
                .cast::<T>()
                .byte_offset(m0 as isize * gemm.out_row + n0 as isize * gemm.out_n),
            out_row: gemm.out_row,
            resume: k0 != 0,
            publish: gemm.finish_nan && k0 + kc == gemm.k,
            bias: bias_row(run, n0).from(0, k0 + kc == gemm.k),
        });
    }
}
