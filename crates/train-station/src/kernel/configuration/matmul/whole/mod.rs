//! Schedules and team sizes when the AVX2 whole-product drivers run a matmul.

use super::MatmulSpec;
use crate::kernel::configuration::{IsaLane, PackingChoice};
use crate::kernel::matmul_blocking::{
    CacheBudget, MatmulBlocking, PackGate, PartitionMode, fit_team_tiles, microkernel_for_bytes,
    should_pack,
};

mod team;
use crate::kernel::matmul_whole::{
    TileFeed, WholeShape, feed_collides, feed_packs, whole_blocking,
};
pub(in crate::kernel::configuration) use team::{
    kept_slots, matmul_teams, pack_scratch, refit, team_tiles, widens,
};

/// Flops a product read in place needs before a team pays, with one row more counted for
/// reading its right operand.
///
/// Its workers claim output tiles and share nothing else. Helpers poll for a while after
/// a launch, so a launch onto them costs about a microsecond, which a product of this
/// size repays (measured: 64-cubed F32 runs in 4.1 microseconds on one worker and 2.5 on
/// four). A launch onto helpers that have gone to sleep costs their wake calls, a few
/// microseconds each; the caller then runs every rank no helper has started, so it never
/// waits for a sleeper.
const LIVE_FLOPS: u64 = 512 * 1024;

/// Claimed tiles a product read in place needs for each pair of workers. The flop floor
/// decides whether a team pays; this only keeps a few claims for every worker.
const LIVE_GRAIN: usize = 4;

/// Flops a product needs before a two-worker and a wider team of scalar or SSE kernels
/// pay: one chain per output repays a launch late.
const BARRIER_FLOPS: (u64, u64) = (16 * 1024 * 1024, 32 * 1024 * 1024);

fn runs_whole(spec: MatmulSpec) -> bool {
    spec.blocked && spec.isa == IsaLane::Avx2 && spec.feed != TileFeed::PerTile
}

fn shape(spec: MatmulSpec) -> WholeShape {
    WholeShape {
        rows: spec.rows,
        columns: spec.columns,
        k: spec.k,
    }
}

fn gate_packs(spec: MatmulSpec) -> bool {
    feed_packs(spec.feed, shape(spec), u32::from(spec.dtype_bytes.max(1)))
}

/// The analytic blocking when the whole-product drivers run `spec`, or `None` when the
/// per-tile drivers do. `packing` replaces the gate's choice.
pub(in crate::kernel::configuration) fn blocking_for(
    workers: u32,
    spec: MatmulSpec,
    packing: Option<PackingChoice>,
) -> Option<MatmulBlocking> {
    if !runs_whole(spec) {
        return None;
    }

    let forced = packing.is_some();
    let packing = packing.unwrap_or(if gate_packs(spec) {
        PackingChoice::SharedPanel
    } else {
        PackingChoice::Direct
    });
    let budget = CacheBudget {
        l1_bytes: spec.l1_bytes,
        l2_bytes: spec.l2_bytes,
        l3_bytes: spec.l3_bytes,
        workers,
        element_bytes: u32::from(spec.dtype_bytes.max(1)),
    };
    let mut blocking = whole_blocking(spec.feed, shape(spec), (budget, packing));

    if spec.hybrid_or_unknown && workers > 1 {
        blocking.partition = PartitionMode::Dynamic;
    }
    blocking = if forced {
        fit_team_tiles(blocking, (spec.rows, spec.columns, spec.batch), workers)
    } else {
        team_tiles(workers, spec, blocking)
    };

    // A team on a shared pack claims row blocks of one window at a time, so the rows alone
    // must give each worker several claims. Row blocks cost the same at any height.
    let claims = workers as usize * 4;
    while blocking.packing == PackingChoice::SharedPanel
        && workers > 1
        && blocking.mc >= 4 * blocking.mr
        && spec.rows.div_ceil(usize::from(blocking.mc)) < claims
    {
        blocking.mc = blocking.mc / 2 / blocking.mr * blocking.mr;
    }

    Some(blocking)
}

/// The analytic blocking for `packing`.
///
/// Whole-product tiles are sized per feed, so they are derived again; a per-tile schedule
/// keeps its tiles and only changes how operands reach them.
pub(in crate::kernel::configuration) fn repacked(
    workers: u32,
    spec: MatmulSpec,
    packing: PackingChoice,
) -> MatmulBlocking {
    blocking_for(workers, spec, Some(packing)).unwrap_or_else(|| {
        let tiles = MatmulBlocking {
            packing,
            ..super::tile_blocking(workers, spec)
        };
        refit(workers, spec, tiles)
    })
}

/// The packed schedule of a product the whole-product gate left on live operands, when it
/// clears the long-standing packing floor, and whether it can only be forced.
///
/// Where live right rows collide in L1 the pack is a tuning candidate: live sweeps win on
/// a 12-way L1, and a cache with fewer ways may decide otherwise.
pub(in crate::kernel::configuration) fn packed_alternative(
    spec: MatmulSpec,
) -> Option<(MatmulBlocking, bool)> {
    let (mr, _) = microkernel_for_bytes(IsaLane::Avx2, u32::from(spec.dtype_bytes.max(1)));
    let packable = should_pack(PackGate {
        rows: spec.rows,
        columns: spec.columns,
        k: spec.k,
        mr,
    });

    let force_only = !feed_collides(spec.feed);
    (packable && spec.columns > 1)
        .then(|| blocking_for(1, spec, Some(PackingChoice::SharedPanel)))
        .flatten()
        .map(|blocking| (blocking, force_only))
}

/// Whether live whole-product sweeps run `spec` under `blocking`.
///
/// Their blocking keeps every reuse inside a cache: a sweep's left terms and right rows in
/// L1 and its output block in L2. Each operand and the output is therefore one stream,
/// however many sweeps and strips revisit it. Operands a tile cannot read in place are not
/// swept live.
pub(in crate::kernel::configuration) fn sweeps_live(
    spec: MatmulSpec,
    blocking: MatmulBlocking,
) -> bool {
    runs_whole(spec)
        && matches!(spec.feed, TileFeed::InPlace { .. })
        && blocking.packing == PackingChoice::Direct
}

/// Independent jobs and the batch whose flops one team launch shares, for the tuning
/// shortlist; [`matmul_teams`] holds the rule for seed candidates.
///
/// A GEMM on a shared pack repeats its panel barriers for every matrix, so only one
/// matrix's rows and flops count. Live whole-product tiles of every matrix are claimed
/// from one counter. Scalar teams share flattened batch rows.
pub(in crate::kernel::configuration) fn team_work(spec: MatmulSpec) -> (usize, usize) {
    if !spec.blocked {
        return (spec.jobs, spec.batch);
    }
    if !runs_whole(spec) {
        return (spec.rows, 1);
    }
    if gate_packs(spec) {
        // Row blocks are claimed a few rows at a time, so a quarter of the per-tile grain
        // already gives each worker several claims.
        return (spec.rows.saturating_mul(4), 1);
    }

    let (_, nr) = microkernel_for_bytes(IsaLane::Avx2, u32::from(spec.dtype_bytes.max(1)));
    let tiles = spec.columns.div_ceil(usize::from(nr)).max(1);
    let jobs = spec.batch.saturating_mul(spec.rows).saturating_mul(tiles);
    (jobs, spec.batch)
}
