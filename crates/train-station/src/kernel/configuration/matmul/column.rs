//! Schedule facts of one-column matmuls: their team sizes and how their leaves ask the
//! cache ahead of their loads.
//!
//! A one-column product is the canonical sum tree over its K terms for every schedule, so
//! none of these choices changes a result bit.

use super::{MatmulSpec, contraction_config};
use crate::kernel::COLUMN_BLOCK_BYTES;
use crate::kernel::configuration::{KernelConfiguration, MAX_TEAM};
use crate::kernel::matmul_blocking::MatmulBlocking;
use crate::kernel::team_budget::{BANDWIDTH_TEAM, bandwidth_floor, widest_paying};

/// Left operand bytes a two-worker and a four-worker team need before a launch pays.
///
/// A hot team launch costs a fraction of a microsecond; one worker sums this many bytes in
/// about one and a half and three microseconds.
const TEAM_BYTES: (u64, u64) = (128 * 1024, 256 * 1024);

/// Leaf blocks of an output each worker needs before a team shares the output's K terms.
const SHARED_BLOCKS: u64 = 2;

/// The leaves load only what the hardware streams bring.
pub(crate) const AHEAD_NONE: u16 = 0;
/// The leaves ask a page ahead for their left rows.
pub(crate) const AHEAD_LEFT: u16 = 1;
/// The leaves ask a page ahead for both operands.
pub(crate) const AHEAD_BOTH: u16 = 2;

/// Bytes of one K vector, and the left rows of every matrix of the batch.
fn extents(spec: MatmulSpec) -> (u64, u64) {
    let vector = (spec.k as u64).saturating_mul(u64::from(spec.dtype_bytes.max(1)));
    let rows = (spec.batch as u64).saturating_mul(spec.rows as u64);
    (vector, rows)
}

/// The widest team worth a seed candidate for a one-column `spec`.
///
/// A team shares the outputs when there is one for each worker, and otherwise shares each
/// output's leaf blocks. The body is bound by memory bandwidth, so its team above four is
/// the one a bandwidth-bound body takes: eight workers that each see
/// [`WIDE_BYTES_PER_WORKER`](crate::kernel::team_budget::WIDE_BYTES_PER_WORKER) of the
/// left operand (measured on a Core Ultra 9 275HX: an F32 product of 4096 rows and 4096
/// terms takes 0.75 ms on four workers and 0.41 ms on eight).
pub(in crate::kernel::configuration) fn column_team(spec: MatmulSpec) -> u32 {
    let (vector, rows) = extents(spec);
    let bytes = rows.saturating_mul(vector);
    let limit = spec.worker_limit.clamp(1, MAX_TEAM);
    let shares = |workers: u32| {
        let workers = u64::from(workers);
        rows >= workers || vector >= workers * SHARED_BLOCKS * COLUMN_BLOCK_BYTES
    };

    let wide = widest_paying(spec.worker_limit, |workers| {
        workers <= BANDWIDTH_TEAM && bytes >= bandwidth_floor(workers) && shares(workers)
    });

    if let Some(wide) = wide {
        wide
    } else if limit >= 4 && bytes >= TEAM_BYTES.1 && shares(4) {
        4
    } else if limit >= 2 && bytes >= TEAM_BYTES.0 && shares(2) {
        2
    } else {
        1
    }
}

/// The matmul schedule of `workers` for `spec` under `blocking`.
///
/// A one-column product has no row tiles: its schedule's row-tile field says how its
/// leaves ask the cache ahead. Other consumers of a contraction schedule, convolution
/// among them, keep the row tile ([`contraction_config`]).
pub(in crate::kernel::configuration) fn matmul_config(
    workers: u32,
    spec: MatmulSpec,
    blocking: MatmulBlocking,
) -> KernelConfiguration {
    let mut config = contraction_config(workers, spec, blocking);
    if spec.columns <= 1 {
        config.tile_m = column_ahead(workers, spec);
    }

    config
}

/// How a one-column schedule of `workers` asks the cache ahead, as an `AHEAD_*` value.
///
/// Each worker's share of the operands that fits its L2 is served by the hardware
/// streams, where asking ahead only costs loads. Operands beyond half the last-level
/// cache are bound by memory bandwidth, where it costs more. In between, asking a page
/// ahead keeps the last-level cache answering before the loads arrive: for the left rows
/// alone when the right vector stays in L2, for both operands when it does not.
fn column_ahead(workers: u32, spec: MatmulSpec) -> u16 {
    let (Some(near), Some(far)) = (spec.l2_bytes, spec.l3_bytes) else {
        return AHEAD_NONE;
    };
    let (vector, rows) = extents(spec);
    let workers = u64::from(workers.max(1));
    // A team with an output for each worker shares rows and reads the whole right
    // vector; a smaller product shares each output's terms.
    let (left, right) = if rows >= workers {
        (rows.div_ceil(workers).saturating_mul(vector), vector)
    } else {
        (rows.saturating_mul(vector) / workers, vector / workers)
    };

    if left.saturating_add(right) <= near
        || rows.saturating_mul(vector).saturating_add(vector) > far / 2
    {
        AHEAD_NONE
    } else if right <= near / 2 {
        AHEAD_LEFT
    } else {
        AHEAD_BOTH
    }
}
