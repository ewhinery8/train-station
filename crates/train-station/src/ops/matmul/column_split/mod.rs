//! One-column products with fewer outputs than workers: the team shares each output's
//! K terms.
//!
//! An output's tree combines its leaf blocks on a binary counter, so every aligned run of
//! `2^e` blocks is one subtree of it, and so is the ragged run after the last aligned one.
//! Workers sum disjoint subtrees and the caller combines them in the tree's own order
//! ([`Cut::combine`]), which is the serial sum bit for bit.

use std::cell::UnsafeCell;

use crate::error::TensorError;
use crate::kernel::{KernelCall, MATMUL_TEAM_LIMIT};
use crate::ops::shared::canonical::{CanonicalFloat, STACK, finish, push};
use crate::ops::shared::cpu::Offsets;

use super::column::{ColumnRows, Product, block_terms};
use super::kernels::cpu::partition_tiles;
use super::kernels::microkernel::GemmElement;

/// Subtrees each worker gets of an output with at least that many blocks: enough to even
/// out the ragged last one.
const WORKER_PARTS: usize = 4;

/// Most subtrees one output is cut into: under twice [`WORKER_PARTS`] for each worker.
const PARTS: usize = 2 * WORKER_PARTS * MATMUL_TEAM_LIMIT as usize;

/// Most outputs of a shared launch: one fewer than the widest team.
const OUTPUTS: usize = MATMUL_TEAM_LIMIT as usize - 1;

/// How one output's leaf blocks are cut into subtrees.
#[derive(Clone, Copy)]
struct Cut {
    /// Leaf blocks of the output.
    blocks: usize,
    /// Blocks of every subtree but a ragged last one: a power of two.
    chunk: usize,
    /// Subtrees.
    parts: usize,
}

impl Cut {
    fn of(blocks: usize, workers: usize) -> Self {
        let wanted = workers * WORKER_PARTS;
        let chunk = 1usize << (blocks / wanted).max(1).ilog2();

        Self {
            blocks,
            chunk,
            parts: blocks.div_ceil(chunk),
        }
    }

    /// The blocks `lo .. hi` of subtree `part`.
    fn span(self, part: usize) -> (usize, usize) {
        (
            part * self.chunk,
            ((part + 1) * self.chunk).min(self.blocks),
        )
    }

    /// The output's sum from its subtree sums, in the tree's order.
    ///
    /// The aligned subtrees meet on the binary counter exactly as their blocks would. A
    /// ragged last subtree is the counter's slots below them, already folded, so the
    /// final fold starts from it and takes the aligned slots from the lowest up.
    fn combine<T: CanonicalFloat>(self, sums: &[T]) -> T {
        let aligned = self.blocks / self.chunk;
        let mut stack = [T::ZERO; STACK];
        let mut occupied = 0u64;
        for &sum in &sums[..aligned] {
            push(&mut stack, &mut occupied, sum);
        }

        let Some(&ragged) = sums.get(aligned) else {
            return finish(&stack, occupied);
        };

        let mut total = ragged;
        while occupied != 0 {
            total = total + stack[occupied.trailing_zeros() as usize];
            occupied &= occupied - 1;
        }

        total
    }
}

/// Subtree sums of a shared launch: one row of slots for each output.
struct Sums<T>(UnsafeCell<[[T; PARTS]; OUTPUTS]>);

// SAFETY: each worker writes only the slots of its own subtrees, and the caller reads the
// slots after the team has joined.
unsafe impl<T: Send> Sync for Sums<T> {}

impl<T> Sums<T> {
    /// The slots of output `job`.
    fn row(&self, job: usize) -> *mut T {
        debug_assert!(job < OUTPUTS);
        // SAFETY: `job` is a row of the array, so the offset stays inside it.
        unsafe { self.0.get().cast::<T>().add(job * PARTS) }
    }
}

/// One worker's subtrees `first .. end` of an output, and the output's slots.
struct Share<T> {
    cut: Cut,
    parts: (usize, usize),
    sums: *mut T,
}

/// Runs a product whose `team.0` outputs are fewer than its `team.1` workers.
///
/// An output too short to cut, or more outputs than a launch holds, runs on the caller.
pub(super) fn run<T: GemmElement>(
    product: &Product<'_>,
    call: &KernelCall<'_>,
    team: (usize, usize),
) -> Result<(), TensorError> {
    let (jobs, workers) = team;
    let blocks = product.gemm.k.div_ceil(block_terms::<T>());
    let cut = Cut::of(blocks, workers);

    if jobs > OUTPUTS || cut.parts < 2 || cut.parts > PARTS {
        product.share::<T>((0, jobs));
        return Ok(());
    }

    let sums = Sums(UnsafeCell::new([[T::ZERO; PARTS]; OUTPUTS]));
    call.run_ranked(workers, |rank| {
        if rank >= workers {
            return;
        }

        let parts = partition_tiles(cut.parts, rank, workers);
        for job in 0..jobs {
            let (run, _) = product.output::<T>(job);
            let share = Share {
                cut,
                parts,
                sums: sums.row(job),
            };
            // SAFETY: the call proved the output's operands, and the subtrees of this rank
            // are no other rank's, so neither are their slots.
            unsafe { product.subtrees(&run, share) };
        }
    })?;

    let sums = sums.0.into_inner();
    for (job, row) in sums.iter().enumerate().take(jobs) {
        let sum = cut.combine(&row[..cut.parts]);
        let (_, slot) = product.output::<T>(job);
        // SAFETY: the call proved the output, and the team that could touch it has joined.
        unsafe { product.publish(slot, sum) };
    }

    Ok(())
}

impl Product<'_> {
    /// The run of flattened batch row `job`, with the byte offset of its matrix's outputs
    /// and its row in that matrix.
    fn output<T: GemmElement>(&self, job: usize) -> (ColumnRows<T>, (usize, usize)) {
        let gemm = &self.gemm;
        let (bases, row) = match self.axes {
            None => {
                let bases = Offsets {
                    left: gemm.left_off,
                    right: gemm.right_off,
                    out: gemm.out_off,
                };
                (bases, job)
            }
            Some(axes) => (axes.offsets(gemm, job / gemm.rows), job % gemm.rows),
        };
        let run = ColumnRows {
            left: gemm
                .left
                .wrapping_add(bases.left)
                .wrapping_offset(row as isize * gemm.left_row)
                .cast(),
            left_row: gemm.left_row,
            left_term: gemm.left_k,
            right: gemm.right.wrapping_add(bases.right).cast(),
            right_term: gemm.right_k,
            terms: gemm.k,
            ahead: self.ahead,
        };

        (run, (bases.out, row))
    }

    /// Sums the subtrees of `share` over the first row of `run`, each into its slot.
    ///
    /// # Safety
    /// The run's operands hold its terms at its strides, and nothing else touches the
    /// slots of these subtrees.
    unsafe fn subtrees<T: GemmElement>(&self, run: &ColumnRows<T>, share: Share<T>) {
        let size = block_terms::<T>();
        let (first, end) = share.parts;

        for part in first..end {
            let (lo, hi) = share.cut.span(part);
            let term = lo * size;
            let subtree = ColumnRows {
                left: run.left.wrapping_byte_offset(term as isize * run.left_term),
                right: run
                    .right
                    .wrapping_byte_offset(term as isize * run.right_term),
                terms: (hi * size).min(run.terms) - term,
                ..*run
            };
            // SAFETY: a subtree's terms are terms of the run, starting on a block of its
            // tree, and the caller proved the slot.
            unsafe { self.sums(&subtree, (share.sums.add(part), 1)) };
        }
    }
}

#[cfg(test)]
mod tests;
