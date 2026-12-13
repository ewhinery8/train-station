//! Multi-worker GEMM: one launch shares every product of a call.
//!
//! How a team shares the work follows what its schedule packs. With nothing packed the
//! workers claim output tiles of every matrix and run all K terms of each. With private
//! panels each worker packs for the column windows it claims. Neither shares anything
//! else, so neither ever waits; and where the tiles or windows would leave one worker a
//! claim more than another, each worker takes an equal share of the call's rows instead.
//! With a shared panel the team packs each right window once and claims its row blocks,
//! in a count the team divides, between barriers.

use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

use crate::error::{ErrorKind, TensorError};
use crate::kernel::{KernelCall, PartitionMode};
use crate::ops::shared::cpu::Offsets;

use super::barrier::TeamBarrier;
use super::packs::private_window_bytes;
use super::{Gemm, GemmRun, PackPtrs, Schedule, TileExtent, checkout_packs, micro_tiles};
use crate::ops::matmul::kernels::microkernel::GemmElement;
use crate::ops::matmul::kernels::pack::{LiveMatrix, PackJob, micro_offset, pack_a, pack_b};
use crate::ops::matmul::whole::{RightWindow, Step};
use {super::setup::Prefix, crate::ops::matmul::kernels::gemm};

/// Team launch plan: gemm, schedule, and worker count.
pub(in crate::ops::matmul) struct TeamPlan<T: GemmElement> {
    pub(in crate::ops::matmul) gemm: Gemm,
    pub(in crate::ops::matmul) schedule: Schedule<T>,
    pub(in crate::ops::matmul) workers: usize,
}

struct TeamShared<T: GemmElement> {
    gemm: Gemm,
    schedule: Schedule<T>,
    packs: PackPtrs,
    /// Bytes between the right windows of successive workers, or zero when the team
    /// shares one window.
    window_bytes: usize,
    batch: usize,
    left_s: *const isize,
    right_s: *const isize,
    out_s: *const isize,
    shape_s: *const usize,
    rank_axes: usize,
    /// Row blocks of one window of a shared panel.
    blocks: Spread,
    b_broadcast: bool,
    b_ready: AtomicBool,
    m_cursor: AtomicUsize,
    barrier: TeamBarrier,
    /// The path's whole-product driver runs this call's steps.
    whole: bool,
}

// SAFETY: prefix slices are immutable for the team. Shared B columns are disjoint
// until the barrier, then read-only; private panels have one writer and reader each.
// Each worker writes a disjoint C tile.
unsafe impl<T: GemmElement> Sync for TeamShared<T> {}

/// How the workers of one launch share the call.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
enum Share {
    /// Output tiles, or equal shares of the rows, claimed from one counter; nothing is
    /// packed.
    Tiles,
    /// Column windows, or equal shares of their rows, on panels each worker packs for
    /// itself.
    Windows,
    /// Row blocks of each window of one shared right pack, between barriers.
    Panels,
}

pub(in crate::ops::matmul) fn matmul_team<T: GemmElement>(
    plan: TeamPlan<T>,
    call: &mut KernelCall<'_>,
) -> Result<(), TensorError> {
    #[cfg(all(test, feature = "parallel"))]
    if tests::selected(&plan) {
        return tests::run(plan, call);
    }

    let TeamPlan {
        mut gemm,
        schedule,
        workers,
    } = plan;

    // A rank past the barrier's slots would panic on a worker thread and leave the team
    // waiting forever; refuse before any rank starts.
    if workers > TeamBarrier::CAPACITY {
        return Err(TensorError::new(
            ErrorKind::Execution,
            "matmul team is wider than its barrier",
        ));
    }

    gemm.out = super::setup::output_of(&gemm, call);
    let pack = checkout_packs::<T>(call, schedule, workers)?;
    let prefixes = PrefixBuffers::fill(gemm, call);
    let packs = PackPtrs {
        packed_a: pack
            .as_ref()
            .map(|(left_pack, _)| left_pack.as_ptr() as usize),
        packed_b: pack
            .as_ref()
            .map(|(_, right_pack)| right_pack.as_ptr() as usize),
        a_panel: schedule.mc.saturating_mul(schedule.kc),
    };
    let probe = GemmRun {
        gemm,
        schedule,
        packs,
        bases: Offsets {
            left: 0,
            right: 0,
            out: 0,
        },
    };
    // SAFETY: a probe reads the run's layout only.
    let whole = unsafe { T::whole(schedule.micro, Step::Probe(&probe)) };

    let shared = TeamShared {
        gemm,
        schedule,
        packs,
        window_bytes: private_window_bytes(schedule, workers),
        batch: prefixes.batch,
        left_s: prefixes.left.as_ptr(),
        right_s: prefixes.right.as_ptr(),
        out_s: prefixes.out.as_ptr(),
        shape_s: prefixes.shape.as_ptr(),
        rank_axes: prefixes.rank,
        blocks: Spread::new((gemm.rows, schedule.mr), schedule.mc, workers),
        b_broadcast: prefixes.b_broadcast && gemm.k <= schedule.kc && gemm.n <= schedule.nc,
        b_ready: AtomicBool::new(false),
        m_cursor: AtomicUsize::new(0),
        barrier: TeamBarrier::new(workers),
        whole,
    };

    // A schedule whose packs could not be checked out reads the operands where they lie.
    let share = if packs.packed_b.is_none() {
        Share::Tiles
    } else if shared.window_bytes != 0 {
        Share::Windows
    } else {
        Share::Panels
    };
    let workers = workers.max(1);
    call.run_ranked(workers, |rank_id| {
        if rank_id < workers {
            // SAFETY: prefix slices outlive this closure; every share writes disjoint C
            // and each rank owns its panels.
            unsafe {
                match share {
                    Share::Tiles => claims::tiles::<T>(rank_id, workers, &shared),
                    Share::Windows => claims::windows::<T>(rank_id, workers, &shared),
                    Share::Panels => worker_loop::<T>(rank_id, workers, &shared),
                }
            }
        }
    })?;

    drop(pack);
    Ok(())
}

struct PrefixBuffers {
    left: Vec<isize>,
    right: Vec<isize>,
    out: Vec<isize>,
    shape: Vec<usize>,
    rank: usize,
    batch: usize,
    b_broadcast: bool,
}

impl PrefixBuffers {
    fn fill(gemm: Gemm, call: &mut KernelCall<'_>) -> Self {
        let rank = gemm.batch_rank;
        let mut left = vec![0isize; rank];
        let mut right = vec![0isize; rank];
        let mut out = vec![0isize; rank];
        let mut shape = vec![1usize; rank];
        let out_layout = call.outputs()[0].spec().layout;

        if rank > 0 {
            gemm::setup::fill_prefix(
                Prefix {
                    layout: call.inputs()[0].spec().layout,
                    prefix_len: gemm.left_prefix,
                },
                &mut left,
                &out_layout.shape()[..rank],
            );
            gemm::setup::fill_prefix(
                Prefix {
                    layout: call.inputs()[1].spec().layout,
                    prefix_len: gemm.right_prefix,
                },
                &mut right,
                &out_layout.shape()[..rank],
            );
            out.copy_from_slice(&out_layout.byte_strides()[..rank]);
            shape.copy_from_slice(&out_layout.shape()[..rank]);
        }

        let batch = if rank == 0 {
            1
        } else {
            shape.iter().copied().product()
        };
        let b_broadcast = rank > 0 && right.iter().all(|stride| *stride == 0);

        Self {
            left,
            right,
            out,
            shape,
            rank,
            batch,
            b_broadcast,
        }
    }
}

/// # Safety
/// `shared` prefix pointers address the slices in the parent frame. Each worker
/// writes a disjoint C tile.
unsafe fn worker_loop<T: GemmElement>(rank: usize, workers: usize, shared: &TeamShared<T>) {
    for batch in 0..shared.batch {
        let bases = batch_offsets::<T>(shared, batch);
        let mut n0 = 0usize;
        while n0 < shared.gemm.n {
            let nc = (shared.gemm.n - n0).min(shared.schedule.nc);
            let mut k0 = 0usize;
            while k0 < shared.gemm.k {
                let kc = (shared.gemm.k - k0).min(shared.schedule.kc);
                one_kc::<T>(shared, (rank, workers), (bases, n0, k0, nc, kc));
                k0 += shared.schedule.kc;
            }
            n0 += shared.schedule.nc;
        }
    }
}

fn batch_offsets<T: GemmElement>(shared: &TeamShared<T>, batch: usize) -> Offsets {
    let rank = shared.rank_axes;

    // SAFETY: slices are the prefix buffers, length `rank_axes`.
    let (shape, left, right, out) = unsafe {
        (
            std::slice::from_raw_parts(shared.shape_s, rank),
            std::slice::from_raw_parts(shared.left_s, rank),
            std::slice::from_raw_parts(shared.right_s, rank),
            std::slice::from_raw_parts(shared.out_s, rank),
        )
    };

    Offsets {
        left: gemm::setup::offset_at(shared.gemm.left_off, batch, (shape, left)),
        right: gemm::setup::offset_at(shared.gemm.right_off, batch, (shape, right)),
        out: gemm::setup::offset_at(shared.gemm.out_off, batch, (shape, out)),
    }
}

fn one_kc<T: GemmElement>(
    shared: &TeamShared<T>,
    team: (usize, usize),
    place: (Offsets, usize, usize, usize, usize),
) {
    let (rank, workers) = team;
    let (bases, n0, k0, nc, kc) = place;

    if rank == 0 {
        shared.m_cursor.store(0, Ordering::Release);
    }

    shared.barrier.wait(rank);

    let run = worker_run::<T>(shared, rank, bases);
    let lane = (&run, shared.whole);
    let window = (n0, k0, nc, kc);

    if !shared.b_ready.load(Ordering::Acquire) {
        // SAFETY: the shared B lease holds one kc×nc panel; ranks pack disjoint columns.
        unsafe { pack_window::<T>(lane, team, window) };
        if rank == 0 && shared.b_broadcast {
            shared.b_ready.store(true, Ordering::Release);
        }
    }

    shared.barrier.wait(rank);

    let blocks = shared.blocks;
    let block = |tile: usize| {
        // SAFETY: the tile is claimed once; the window is packed and now read-only.
        unsafe { row_block::<T>(lane, blocks.block(tile), window) };
    };
    if shared.schedule.partition == PartitionMode::Dynamic {
        loop {
            let tile = shared.m_cursor.fetch_add(1, Ordering::Relaxed);
            if tile >= blocks.count() {
                break;
            }
            block(tile);
        }
    } else {
        let (start, end) =
            crate::ops::matmul::kernels::cpu::partition_tiles(blocks.count(), rank, workers);
        (start..end).for_each(block);
    }

    shared.barrier.wait(rank);
}

/// The run of `rank` on the matrix at `bases`: its own left blocks, and its own right
/// window when the team's panels are private.
fn worker_run<T: GemmElement>(shared: &TeamShared<T>, rank: usize, bases: Offsets) -> GemmRun<T> {
    GemmRun {
        gemm: shared.gemm,
        schedule: shared.schedule,
        packs: PackPtrs {
            packed_a: shared
                .packs
                .packed_a
                .map(|addr| addr + rank * shared.packs.a_panel * T::BYTES),
            packed_b: shared
                .packs
                .packed_b
                .map(|addr| addr + rank * shared.window_bytes),
            ..shared.packs
        },
        bases,
    }
}

/// Packs the right panels of `window` whose index is `share.0` modulo `share.1` into the
/// run's right pack. `lane` is the run and whether the whole-product drivers take it.
///
/// # Safety
/// The run's right pack holds `kc × nc`, the live window covers that panel, and no other
/// thread writes these panels or reads the pack while this runs.
unsafe fn pack_window<T: GemmElement>(
    lane: (&GemmRun<T>, bool),
    share: (usize, usize),
    window: RightWindow,
) {
    let (run, whole) = lane;
    let (rank, workers) = share;
    let (n0, k0, nc, kc) = window;

    let Some(dest) = run.packs.b_ptr::<T>() else {
        return;
    };

    if whole {
        let panels = Step::RightPanels { run, window, share };
        // SAFETY: the caller's contract is the step's.
        unsafe { T::whole(run.schedule.micro, panels) };
        return;
    }

    let live = LiveMatrix {
        base: run.gemm.right.wrapping_add(run.bases.right),
        row_stride: run.gemm.right_k,
        col_stride: run.gemm.right_n,
    };

    let nr = run.schedule.nr.max(1);
    let mut col = 0usize;
    let mut panel = 0usize;

    while col < nc {
        let width = (nc - col).min(nr);
        if panel % workers == rank {
            // SAFETY: this rank writes one nr panel; columns do not overlap.
            unsafe {
                pack_b(PackJob {
                    #[cfg(feature = "validation")]
                    native: run.schedule.native_packing,
                    dest: dest.add(micro_offset(col, nr, kc)),
                    live: LiveMatrix {
                        base: live.base.wrapping_offset(
                            (k0 as isize).wrapping_mul(live.row_stride)
                                + ((n0 + col) as isize).wrapping_mul(live.col_stride),
                        ),
                        ..live
                    },
                    major0: 0,
                    k0: 0,
                    major_len: width,
                    kc,
                    micro: width.max(1),
                });
            }
        }

        col += nr;
        panel += 1;
    }
}

/// One block of output rows `(first, count)` against `window`: the K terms of the window
/// are added to the block's chains. A packed run reads the window from its right pack.
///
/// # Safety
/// The rows are inside the matrix and no other thread writes their outputs. The run's
/// left pack is this thread's own, and its right pack holds the window.
unsafe fn row_block<T: GemmElement>(
    lane: (&GemmRun<T>, bool),
    rows: (usize, usize),
    window: RightWindow,
) {
    let (run, whole) = lane;
    let (m0, mc) = rows;
    let (n0, k0, nc, kc) = window;

    if whole && run.packs.packed_b.is_some() {
        let block = Step::Block { run, rows, window };
        // SAFETY: the caller's contract is the step's.
        unsafe { T::whole(run.schedule.micro, block) };
        return;
    }

    let a_live = LiveMatrix {
        base: run.gemm.left.wrapping_add(run.bases.left),
        row_stride: run.gemm.left_row,
        col_stride: run.gemm.left_k,
    };
    let b_live = LiveMatrix {
        base: run.gemm.right.wrapping_add(run.bases.right),
        row_stride: run.gemm.right_k,
        col_stride: run.gemm.right_n,
    };

    if let Some(dest) = run.packs.a_ptr::<T>() {
        // SAFETY: this worker's A lease holds one mc×kc panel.
        unsafe {
            pack_a(PackJob {
                #[cfg(feature = "validation")]
                native: run.schedule.native_packing,
                dest,
                live: LiveMatrix {
                    base: a_live.base.wrapping_offset(
                        (m0 as isize).wrapping_mul(a_live.row_stride)
                            + (k0 as isize).wrapping_mul(a_live.col_stride),
                    ),
                    ..a_live
                },
                major0: 0,
                k0: 0,
                major_len: mc,
                kc,
                micro: run.schedule.mr.max(1),
            });
        }
    }

    micro_tiles::<T>(
        *run,
        TileExtent {
            origin: (m0, n0, k0),
            size: (mc, nc, kc),
            left: a_live,
            right: b_live,
        },
    );
}

mod claims;
use claims::Spread;
#[cfg(all(test, feature = "parallel"))]
mod tests;
