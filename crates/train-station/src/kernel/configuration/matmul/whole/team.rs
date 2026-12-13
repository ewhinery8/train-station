//! How a team shares a matmul: which team sizes pay, and what their workers pack.
//!
//! The drivers read a team's sharing off its schedule. A schedule that packs nothing
//! has its workers claim output tiles. Private panels have them claim column windows of
//! every matrix, or equal shares of the windows' rows when the windows do not fill the
//! team's rounds, and pack for themselves. Neither shares anything else, so neither ever
//! waits. A shared panel is packed once by the team, which then meets at barriers for
//! every window of every matrix: it packs nothing twice, and is kept for the large
//! matrices whose private panels would.

use super::{BARRIER_FLOPS, LIVE_FLOPS, LIVE_GRAIN, gate_packs, runs_whole};
use crate::kernel::configuration::matmul::MatmulSpec;
use crate::kernel::configuration::{
    ConfigurationSet, IsaLane, MATMUL_GRAIN, MATMUL_TEAM_LIMIT, MAX_TEAM, PackingChoice,
};
use crate::kernel::matmul_blocking::{
    MatmulBlocking, PackGate, aligned_bytes, fit_team_tiles, microkernel_for_bytes, should_pack,
};
use crate::kernel::matmul_whole::TileFeed;
use crate::kernel::team_budget::{wide_flops_pay, widest_paying};

/// The whole of a call's work: packing costs are parts of this.
const WHOLE: u64 = 1 << 16;

/// Windows for each worker past which the claims of `ops::matmul` take whole windows
/// however they divide; it mirrors the executor's constant of the same name.
const CLAIMS: usize = 8;

/// What private panels must pack again before a team shares one pack between barriers.
///
/// Measured on four workers, the barriers of a shared pack and the row blocks claimed
/// between them cost F32 products of 33 Mi to 537 Mi flops a tenth of their time: the
/// shared pack was 6 to 8 percent faster where private panels pack 13 to 26 percent
/// again, and 1 to 16 percent slower where they pack under a tenth.
const SHARED_MARGIN: u64 = WHOLE / 10;

/// Flops' worth of work that each matrix of a batch costs before its first term: its
/// offsets and a kernel entry (measured: 512 products of one row, 8 columns and 32 terms
/// take 20.7 microseconds on one worker, 40 nanoseconds each, 4 of them their flops).
const MATRIX_FLOPS: u64 = 4096;

/// How the workers of a team share products the drivers pack.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
enum PackedShare {
    /// Column windows of every matrix, or equal shares of their rows, on private panels.
    Private,
    /// Row blocks of each window of one shared right pack, between barriers.
    Panels,
}

fn element_bytes(spec: MatmulSpec) -> u32 {
    u32::from(spec.dtype_bytes.max(1))
}

/// Flops of `batch` products of `spec`.
fn flops(spec: MatmulSpec, batch: usize) -> u64 {
    (batch as u64)
        .saturating_mul(spec.rows as u64)
        .saturating_mul(spec.columns as u64)
        .saturating_mul(spec.k as u64)
        .saturating_mul(2)
}

/// Whether `work` gives a team of `workers` its grains: a team above four has two for each
/// worker, as a team of four has.
fn enough(work: usize, workers: u32, grain: usize) -> bool {
    if workers > MAX_TEAM {
        return work >= grain.saturating_mul(2 * workers as usize);
    }

    crate::kernel::configuration::access::team_counts_with(work, workers, grain)
        .any(|team| team == workers)
}

const fn barrier_flops(workers: u32) -> u64 {
    if workers <= 2 {
        BARRIER_FLOPS.0
    } else {
        BARRIER_FLOPS.1
    }
}

/// Whether the drivers pack the products of `spec`.
fn packs(spec: MatmulSpec) -> bool {
    if !spec.blocked || matches!(spec.isa, IsaLane::Scalar | IsaLane::Sse) {
        return false;
    }
    if runs_whole(spec) {
        return gate_packs(spec);
    }

    let (mr, _) = microkernel_for_bytes(spec.isa, element_bytes(spec));
    should_pack(PackGate {
        rows: spec.rows,
        columns: spec.columns,
        k: spec.k,
        mr,
    })
}

/// Whether a team that meets at the barriers of a shared right pack pays for one matrix.
fn shared_pays(workers: u32, spec: MatmulSpec) -> bool {
    // Row blocks of a whole-product window are claimed a few rows at a time, so a quarter
    // of the per-tile grain already gives each worker several claims.
    let rows = if runs_whole(spec) {
        spec.rows.saturating_mul(4)
    } else {
        spec.rows
    };

    enough(rows, workers, MATMUL_GRAIN) && flops(spec, 1) >= barrier_flops(workers)
}

/// What packing an operand again costs the drivers of `spec`: the columns' use of a left
/// block that packing the block costs, and the rows' use of a right window that packing
/// the window costs.
///
/// Measured on four workers of a Core Ultra 9 275HX from the windows that were fastest
/// for F32 products of 8 to 1024 rows, 16 to 1536 columns and 32 to 512 terms. The
/// per-tile drivers pack both operands of every window: 15 to 21 columns and 9 to 30
/// rows. The whole-product drivers read a left operand in place and copy a right one
/// whose columns are adjacent, which costs nothing that shows; packing a strided left
/// operand costs them 34 to 50 columns and a strided right one 9 to 37 rows.
fn pack_costs(spec: MatmulSpec) -> (u64, u64) {
    match spec.feed {
        TileFeed::Strided { left, right } if runs_whole(spec) => {
            (if left { 43 } else { 2 }, if right { 24 } else { 2 })
        }
        TileFeed::InPlace { .. } if runs_whole(spec) => (2, 2),
        _ => (18, 16),
    }
}

/// Shares that end inside a right window when a team claims `windows` windows.
///
/// The claims of `ops::matmul` take whole windows where those fill the team's rounds.
/// Otherwise each worker takes an equal share of the rows of every window, laid end to
/// end, and a window that a share ends inside is packed by both of its workers.
fn split_windows(team: usize, windows: usize) -> u64 {
    if windows.is_multiple_of(team) || windows >= team * CLAIMS {
        return 0;
    }

    // The team less its greatest common divisor with the windows.
    let (mut shared, mut rest) = (team, windows % team);
    while rest != 0 {
        (shared, rest) = (rest, shared % rest);
    }
    (team - shared) as u64
}

/// What a team on private panels packs again, in parts of [`WHOLE`] of the call's work,
/// when its windows are `window.0` columns and one worker's would be `window.1`.
///
/// A narrower window packs every left block once more, and a share that ends inside a
/// window packs that window once more.
fn private_cost(workers: u32, spec: MatmulSpec, window: (usize, usize)) -> u64 {
    let (window, widest) = (window.0.max(1) as u64, window.1.max(1) as u64);
    let (left_columns, right_rows) = pack_costs(spec);
    let windows = spec
        .batch
        .max(1)
        .saturating_mul(spec.columns.div_ceil(window as usize));
    let rows = (windows as u64).saturating_mul(spec.rows as u64).max(1);

    let left = (left_columns * WHOLE / window).saturating_sub(left_columns * WHOLE / widest);
    let right = right_rows * WHOLE * split_windows(workers as usize, windows) / rows;

    left + right
}

/// The columns of a private window of `spec` under its serial `blocking`, and what a
/// team of `workers` packs again with it: the count of windows that costs least. Equal
/// costs take the narrower window, which gives unequal cores more claims.
fn private_window(workers: u32, spec: MatmulSpec, blocking: MatmulBlocking) -> (u16, u64) {
    let nr = usize::from(blocking.nr.max(1));
    let tiles = spec.columns.div_ceil(nr).max(1);
    let widest = usize::from(blocking.nc).min(tiles * nr).max(nr);
    let mut best = (widest, private_cost(workers, spec, (widest, widest)));

    for windows in [2usize, 4, 8, 16] {
        let window = (tiles.div_ceil(windows) * nr).min(widest);
        let cost = private_cost(workers, spec, (window, widest));
        if cost <= best.1 {
            best = (window, cost);
        }
    }

    (best.0 as u16, best.1)
}

/// How a team of `workers` shares the packed products of `spec`, whose serial blocking
/// is `blocking`, or `None` when no sharing pays.
///
/// Private panels never wait, so a team takes them while what it packs again is within
/// half of what each added worker brings. A matrix large enough for the barriers of a
/// shared pack takes that instead when private panels would pack more than
/// [`SHARED_MARGIN`] again.
fn packed_share(workers: u32, spec: MatmulSpec, blocking: MatmulBlocking) -> Option<PackedShare> {
    let (_, cost) = private_window(workers, spec, blocking);

    if shared_pays(workers, spec) && cost > SHARED_MARGIN {
        Some(PackedShare::Panels)
    } else if cost <= u64::from(workers.saturating_sub(1)) * WHOLE / 2 || scalar_pays(workers, spec)
    {
        // The second test never leaves a scalar team as the widest schedule of a product.
        Some(PackedShare::Private)
    } else {
        None
    }
}

/// Whether a scalar team pays: its workers share the flattened rows of the batch.
fn scalar_pays(workers: u32, spec: MatmulSpec) -> bool {
    enough(spec.jobs, workers, MATMUL_GRAIN) && flops(spec, spec.batch) >= barrier_flops(workers)
}

/// Whether a team of `workers` is worth a seed candidate for `spec`, which has more than
/// one output column.
fn team_pays(workers: u32, spec: MatmulSpec) -> bool {
    if !spec.blocked {
        return scalar_pays(workers, spec);
    }
    if matches!(spec.isa, IsaLane::Scalar | IsaLane::Sse) {
        // One scalar chain per output: the floors of a team whose launch is repaid late.
        return enough(spec.rows, workers, MATMUL_GRAIN)
            && flops(spec, 1) >= barrier_flops(workers);
    }
    if packs(spec) {
        let serial = crate::kernel::configuration::matmul::matmul_blocking_for(1, spec);
        return packed_share(workers, spec, serial).is_some();
    }

    // Nothing is packed: output tiles of every matrix are claimed from one counter.
    let (_, nr) = microkernel_for_bytes(spec.isa, element_bytes(spec));
    let tiles = spec.columns.div_ceil(usize::from(nr)).max(1);
    let jobs = spec.batch.saturating_mul(spec.rows).saturating_mul(tiles);
    let matrices = MATRIX_FLOPS.saturating_mul(spec.batch.saturating_sub(1) as u64);
    // Every right term is read once however few the rows, which costs a product at least
    // one row more of work (measured: one row of 512 terms into 1536 outputs takes 29.8
    // microseconds on one worker, and four rows 58.2).
    let read = flops(MatmulSpec { rows: 1, ..spec }, spec.batch);
    let work = flops(spec, spec.batch)
        .saturating_add(read)
        .saturating_add(matrices);

    enough(jobs, workers, LIVE_GRAIN) && work >= LIVE_FLOPS
}

/// The widest team above four that pays for `spec`, which has more than one output column,
/// under a limit of `limit` workers: every worker has its share of the flops
/// ([`wide_flops_pay`]) and the team shares the product as a narrower one would.
///
/// Measured on a Core Ultra 9 275HX (24 cores of two classes) from F32 products and
/// `linear` layers with their backward passes: at 32 Mi flops eight workers are 1.6 to 1.9
/// times faster than four. Sixteen are 1.3 times faster than eight at 134 Mi flops, as
/// fast at 268 Mi and 1.1 to 1.7 times faster from 2 Gi.
fn wide_team(spec: MatmulSpec, limit: u32) -> Option<u32> {
    widest_paying(limit, |workers| {
        workers <= MATMUL_TEAM_LIMIT
            && wide_flops_pay(flops(spec, spec.batch), workers)
            && team_pays(workers, spec)
    })
}

/// Whether `spec` has a team above four under some worker limit. The answer does not
/// depend on the limit of `spec`, so a product keeps that team's slot under every limit.
pub(in crate::kernel::configuration) fn widens(spec: MatmulSpec) -> bool {
    spec.columns > 1 && wide_team(spec, u32::MAX).is_some()
}

/// Slots `set` keeps free for the team above four of `spec` that a wider worker limit
/// stores, so that every limit offers the same schedules beside that team.
pub(in crate::kernel::configuration) fn kept_slots(
    spec: MatmulSpec,
    set: &ConfigurationSet,
) -> usize {
    let stored = set.as_slice().iter().any(|item| item.workers() > MAX_TEAM);
    usize::from(widens(spec) && !stored)
}

/// Team sizes worth a seed candidate for `spec`: the narrow teams that pay, then the
/// widest team above four that pays.
pub(in crate::kernel::configuration) fn matmul_teams(
    spec: MatmulSpec,
) -> impl Iterator<Item = u32> {
    // A one-column product has its own team rule.
    let column = (spec.columns <= 1)
        .then(|| crate::kernel::configuration::matmul::column::column_team(spec));
    let wide = match column {
        Some(widest) => (widest > MAX_TEAM).then_some(widest),
        None => wide_team(spec, spec.worker_limit),
    };

    [1u32, 2, 4]
        .into_iter()
        .filter(move |&workers| {
            workers <= spec.worker_limit.max(1)
                && (workers == 1
                    || match column {
                        Some(widest) => workers <= widest,
                        None => team_pays(workers, spec),
                    })
        })
        .chain(wide)
}

/// `blocking`, which the packing gate chose for `spec`, fitted to how a team of `workers`
/// shares it.
///
/// Private panels keep the cache-sized row block, since a worker runs every row block of
/// its window itself, and only the window narrows. Tiles of operands read in place and
/// row blocks of a shared panel are claimed block by block, so both extents shrink until
/// every worker has several.
pub(in crate::kernel::configuration) fn team_tiles(
    workers: u32,
    spec: MatmulSpec,
    blocking: MatmulBlocking,
) -> MatmulBlocking {
    let shape = (spec.rows, spec.columns, spec.batch);
    if workers <= 1 || blocking.packing != PackingChoice::SharedPanel {
        return fit_team_tiles(blocking, shape, workers);
    }

    let serial = fit_team_tiles(blocking, shape, 1);
    if packed_share(workers, spec, serial) == Some(PackedShare::Panels) {
        return fit_team_tiles(blocking, shape, workers);
    }

    // A team the rule does not offer can still be asked for by name; it never waits.
    MatmulBlocking {
        packing: PackingChoice::PrivatePanel,
        nc: private_window(workers, spec, serial).0,
        ..serial
    }
}

/// `blocking` with a forced packing or microkernel, fitted to a team of `workers`.
pub(in crate::kernel::configuration) fn refit(
    workers: u32,
    spec: MatmulSpec,
    blocking: MatmulBlocking,
) -> MatmulBlocking {
    let claimed = if blocking.packing == PackingChoice::PrivatePanel {
        1
    } else {
        workers
    };

    fit_team_tiles(blocking, (spec.rows, spec.columns, spec.batch), claimed)
}

/// Pack bytes a schedule of `workers` checks out: a left block for each worker and one
/// right window, or a right window for each worker when the panels are private.
pub(in crate::kernel::configuration) fn pack_scratch(
    workers: u32,
    spec: MatmulSpec,
    blocking: MatmulBlocking,
) -> u64 {
    let bytes = u64::from(element_bytes(spec));
    let team = workers.max(1);
    let shared = blocking.team_scratch_bytes_for(team, bytes);

    match blocking.packing {
        PackingChoice::Direct => 0,
        PackingChoice::SharedPanel => shared,
        PackingChoice::PrivatePanel => {
            let window = aligned_bytes(u64::from(blocking.kc) * u64::from(blocking.nc), bytes);
            shared.saturating_add(window.saturating_mul(u64::from(team - 1)))
        }
    }
}

impl ConfigurationSet {
    /// The set with `bytes` more scratch declared by every schedule: memory the product
    /// holds beside its packs for as long as it runs.
    pub(crate) fn holding(mut self, bytes: u64) -> Self {
        for configuration in &mut self.slots[..usize::from(self.len)] {
            let resources = &mut configuration.resources;
            resources.scratch_bytes = resources.scratch_bytes.saturating_add(bytes);
        }
        self
    }
}
