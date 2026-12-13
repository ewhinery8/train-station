//! Team GEMM without barriers: workers claim units of the output and share nothing else.
//!
//! A unit is an output block that one worker finishes alone, running all of its K terms.
//! With nothing packed a unit is an Mc×Nc tile of a matrix. With private panels a unit
//! is a column window of a matrix over all of its rows, so each right window is packed
//! once, by the worker that claims it. Units that do not fill the team's rounds of claims
//! would leave one worker a unit more than another, so each worker then takes an equal
//! share of the call's rows instead, and a window that a share ends inside is packed by
//! both of its workers. Either way the team has no shared state to build and no barrier
//! to meet at: a worker that wakes late, or runs on a slower core, delays nobody.

use std::sync::atomic::{AtomicUsize, Ordering};

use crate::kernel::PartitionMode;
use crate::ops::shared::cpu::Offsets;

use super::{TeamShared, batch_offsets, pack_window, row_block, worker_run};
use crate::ops::matmul::kernels::cpu::partition_tiles;
use crate::ops::matmul::kernels::gemm::GemmRun;
use crate::ops::matmul::kernels::microkernel::GemmElement;
use crate::ops::matmul::whole::{Step, reads_across};

/// Claims a dynamic team's worker makes when there are many units: one claim then takes
/// several, so the counter's cache line is not handed around for every small unit. With
/// this many units for each worker an uneven last round of claims no longer shows.
const CLAIMS: usize = 8;

/// The right window a worker's private pack holds: the right operand's byte offset and
/// the window's first column and K term.
type Held = Option<(usize, usize, usize)>;

/// Whether `units` claimed one at a time leave equal workers an uneven last round: one
/// worker then runs a unit more than another, which shows while the units are few.
pub(super) const fn uneven(units: usize, workers: usize) -> bool {
    !units.is_multiple_of(workers) && units < workers * CLAIMS
}

/// The multiple of blocks along one extent that fills the team's rounds of claims when
/// each block is claimed with `across` blocks of the other extents.
pub(super) const fn full_rounds(workers: usize, across: usize) -> usize {
    if !uneven(across, workers) {
        return 1;
    }

    // The greatest common divisor of the team and the blocks it already has.
    let (mut shared, mut rest) = (workers, across % workers);
    while rest != 0 {
        (shared, rest) = (rest, shared % rest);
    }
    workers / shared
}

/// An extent cut into blocks of whole register tiles, spread as evenly as they divide.
///
/// A team claims blocks one at a time, so equal cores finish together only when the
/// blocks are alike: no block is more than a tile longer than another.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
pub(super) struct Spread {
    extent: usize,
    unit: usize,
    tiles: usize,
    count: usize,
}

impl Spread {
    /// The fewest blocks of `span.0` elements, in tiles of `span.1`, that are no longer
    /// than `longest` and number a multiple of `multiple`, as far as the tiles allow.
    pub(super) fn new(span: (usize, usize), longest: usize, multiple: usize) -> Self {
        let (extent, unit) = span;
        let unit = unit.min(longest).max(1);
        let tiles = extent.div_ceil(unit);
        let count = tiles
            .div_ceil((longest / unit).max(1))
            .next_multiple_of(multiple.max(1))
            .min(tiles);

        Self {
            extent,
            unit,
            tiles,
            count,
        }
    }

    /// Blocks in the extent; none when it is empty.
    #[inline]
    pub(super) const fn count(&self) -> usize {
        self.count
    }

    /// The first element and the length of block `index`, which is below the count.
    #[inline]
    pub(super) const fn block(&self, index: usize) -> (usize, usize) {
        let (each, longer) = (self.tiles / self.count, self.tiles % self.count);
        let ahead = if index < longer { index } else { longer };
        let first = (index * each + ahead) * self.unit;
        let tiles = each + (index < longer) as usize;
        let end = first + tiles * self.unit;
        let end = if end < self.extent { end } else { self.extent };

        (first, end - first)
    }
}

/// Runs `unit` on this rank's share of the units `0..share.2`; `share` is
/// `(rank, workers, units)`.
///
/// Without a `counter` each rank takes one contiguous run of units. With the team's
/// counter the ranks claim runs from it until none is left.
fn claim<F: FnMut(usize)>(
    counter: Option<&AtomicUsize>,
    share: (usize, usize, usize),
    mut unit: F,
) {
    let (rank, workers, total) = share;

    let Some(counter) = counter else {
        let (start, end) = partition_tiles(total, rank, workers);
        (start..end).for_each(unit);
        return;
    };

    let run = (total / (workers * CLAIMS)).max(1);
    loop {
        let first = counter.fetch_add(run, Ordering::Relaxed);
        if first >= total {
            break;
        }
        (first..(first + run).min(total)).for_each(&mut unit);
    }
}

/// The team's claim counter when its schedule claims dynamically.
#[inline]
fn counter<T: GemmElement>(shared: &TeamShared<T>) -> Option<&AtomicUsize> {
    (shared.schedule.partition == PartitionMode::Dynamic).then_some(&shared.m_cursor)
}

/// The offsets of matrix `batch`, found once for a run of units in one matrix.
#[inline]
fn bases_of<T: GemmElement>(
    shared: &TeamShared<T>,
    held: &mut Option<(usize, Offsets)>,
    batch: usize,
) -> Offsets {
    match *held {
        Some((at, bases)) if at == batch => bases,
        _ => {
            let bases = batch_offsets::<T>(shared, batch);
            *held = Some((batch, bases));
            bases
        }
    }
}

/// The rows of every lane of a call, cut into strips and laid end to end.
///
/// A lane is a block of columns of one matrix. A claim is a stretch of cells, so it can
/// be any share of the call's work: whole lanes, row blocks of them, or an equal part for
/// each worker that ends inside a lane.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
struct Cells {
    columns: Spread,
    lanes: usize,
    strips: usize,
    strip: usize,
    rows: usize,
}

/// The rows and the columns of an output block, each `(first, count)`.
type Block = ((usize, usize), (usize, usize));

impl Cells {
    fn new<T: GemmElement>(shared: &TeamShared<T>) -> Self {
        let (gemm, schedule) = (&shared.gemm, &shared.schedule);
        let columns = Spread::new((gemm.n, schedule.nr), schedule.nc, 1);
        // Rows that run across the right operand are one strip: every strip of a lane
        // reads each term of the lane's columns again.
        let across = shared.whole && shared.packs.packed_b.is_none() && reads_across::<T>(gemm);
        let strip = if across {
            gemm.rows.max(1)
        } else {
            schedule.mr.min(schedule.mc).max(1)
        };

        Self {
            columns,
            lanes: columns.count() * shared.batch,
            strips: gemm.rows.div_ceil(strip),
            strip,
            rows: gemm.rows,
        }
    }

    /// Calls `piece` with the matrix and the block of every stretch of a claim that lies
    /// in one lane and is at most `claim.2` strips; the claim is `claim.0` of `claim.1`.
    fn pieces<F: FnMut(usize, Block)>(&self, claim: (usize, usize, usize), mut piece: F) {
        let (unit, units, tallest) = claim;
        let (mut cell, end) = partition_tiles(self.lanes * self.strips, unit, units);

        while cell < end {
            let lane = cell / self.strips;
            let first = (cell - lane * self.strips) * self.strip;
            let stop = end
                .min((lane + 1) * self.strips)
                .min(cell.saturating_add(tallest.max(1)));
            let last = ((stop - lane * self.strips) * self.strip).min(self.rows);
            let columns = self.columns.block(lane % self.columns.count());

            piece(
                lane / self.columns.count(),
                ((first, last - first), columns),
            );
            cell = stop;
        }
    }
}

/// Runs this rank's share of the call's output tiles on operands where they lie.
///
/// # Safety
/// `shared` prefix pointers address the slices in the parent frame, the call holds no
/// packs, and `shared.whole` says whether the path's whole-product probe accepted it.
pub(super) unsafe fn tiles<T: GemmElement>(rank: usize, workers: usize, shared: &TeamShared<T>) {
    let cells = Cells::new(shared);
    let tallest = (shared.schedule.mc / cells.strip).max(1);

    // Row blocks no taller than Mc, in a count that fills the team's rounds. Where the
    // rows do not allow one, each worker takes an equal share of every lane's strips.
    let blocks = cells
        .strips
        .div_ceil(tallest)
        .next_multiple_of(full_rounds(workers, cells.lanes))
        .min(cells.strips);
    let tiles = cells.lanes * blocks;
    let units = if uneven(tiles, workers) {
        workers
    } else {
        tiles
    };
    let mut held = None;

    claim(counter(shared), (rank, workers, units), |unit| {
        cells.pieces((unit, units, tallest), |matrix, (rows, columns)| {
            let run = GemmRun {
                gemm: shared.gemm,
                schedule: shared.schedule,
                packs: shared.packs,
                bases: bases_of(shared, &mut held, matrix),
            };

            // SAFETY: the block is inside the matrix and no other worker claims it.
            unsafe {
                if shared.whole {
                    let window = Step::Window {
                        run: &run,
                        rows,
                        columns,
                    };
                    let ran = T::whole(shared.schedule.micro, window);
                    debug_assert!(ran);
                } else {
                    sweep::<T>((&run, false), (rows, columns), &mut None);
                }
            }
        });
    });
}

/// Runs this rank's share of the call's column windows on panels of its own.
///
/// # Safety
/// As for [`tiles`], except that the call holds a left block and a right window for
/// every rank.
pub(super) unsafe fn windows<T: GemmElement>(rank: usize, workers: usize, shared: &TeamShared<T>) {
    let cells = Cells::new(shared);

    // Whole windows where they fill the team's rounds. Otherwise each worker takes an
    // equal share of every window's strips, and packs each window its share reaches.
    let units = if uneven(cells.lanes, workers) {
        workers
    } else {
        cells.lanes
    };
    let mut matrix = None;
    let mut held = None;

    claim(counter(shared), (rank, workers, units), |unit| {
        cells.pieces((unit, units, usize::MAX), |index, block| {
            let run = worker_run::<T>(shared, rank, bases_of(shared, &mut matrix, index));

            // SAFETY: the block is inside the matrix, no other worker claims it, and the
            // run's panels are this rank's own.
            unsafe { sweep::<T>((&run, shared.whole), block, &mut held) };
        });
    });
}

/// Every K term of the output block `block.0 × block.1` (rows, then columns, each
/// `(first, count)`): each window of K terms in turn, over the rows one block at a time.
/// A packed run packs the window into its own right pack first, unless `held` says the
/// pack already holds it.
///
/// # Safety
/// The block is inside the run's matrix and its outputs are this thread's alone, as are
/// the run's packs. The columns are at most one right window wide.
unsafe fn sweep<T: GemmElement>(lane: (&GemmRun<T>, bool), block: Block, held: &mut Held) {
    let (run, _) = lane;
    let ((first, count), (n0, nc)) = block;
    let packed = run.packs.packed_b.is_some();
    let mut k0 = 0usize;

    while k0 < run.gemm.k {
        let kc = (run.gemm.k - k0).min(run.schedule.kc);
        let window = (n0, k0, nc, kc);
        let key = Some((run.bases.right, n0, k0));

        if packed && *held != key {
            // SAFETY: the pack is this thread's own and holds a window of this size.
            unsafe { pack_window::<T>(lane, (0, 1), window) };
            *held = key;
        }

        let mut m0 = first;
        while m0 < first + count {
            let mc = (first + count - m0).min(run.schedule.mc);
            // SAFETY: the rows are inside the block and the pack holds the window.
            unsafe { row_block::<T>(lane, (m0, mc), window) };
            m0 += mc;
        }

        k0 += kc;
    }
}

#[cfg(test)]
mod tests;
