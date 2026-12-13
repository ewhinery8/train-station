//! Team sizes shared by the schedule generators.
//!
//! Narrow teams are serial, two and four workers; each kernel family gates them itself, and
//! a bandwidth-bound body takes one when every worker sees 64 KiB of estimated issued
//! traffic ([`bandwidth_workers`]). Wide teams are the sizes above four that [`wide_teams`]
//! draws from the limit of a kernel family that asks with
//! [`team_limit`](crate::kernel::team_limit); they leave a quarter of that limit free. A
//! wide team repays waking helpers that have parked only when each worker has enough of the
//! work: [`WIDE_BYTES_PER_WORKER`] of issued traffic on a bandwidth-bound body, which stops
//! at [`BANDWIDTH_TEAM`] workers, and [`WIDE_FLOPS_PER_WORKER`] on a compute-bound one.
//! Autotuning may tune the byte shares.

use crate::kernel::configuration::MAX_TEAM;

/// Issued bytes that justify one additional worker on a bandwidth-bound body, up to four.
pub(crate) const ISSUED_BYTES_PER_WORKER: u64 = 64 * 1024;

/// Issued bytes each worker of a team above four must see on a bandwidth-bound body.
///
/// Measured on a Core Ultra 9 275HX (24 cores of two classes) from F32 elementwise, fused
/// and row-wise kernels of 64 to 16 Mi elements at 4, 8, 16 and 24 workers. Timed alone, a
/// team of eight is up to 2.7 times faster than four from 0.25 MiB a worker. Timed with the
/// reduction and the backward pass that follow it on four workers, eight is 1.4 times
/// slower than four on an add of 1 Mi elements (1.5 MiB a worker). The share is set well
/// above that: from 4 MiB a worker eight is 1.6 to 2.1 times faster alone, and at 19 MiB
/// a worker 1.2 to 1.5 times faster with the backward pass.
pub(crate) const WIDE_BYTES_PER_WORKER: u64 = 4 * 1024 * 1024;

/// Widest team of a bandwidth-bound body.
///
/// On the same host and kernels, teams of 16 and 24 are between a quarter faster and a
/// fifth slower than eight from 4 Mi to 16 Mi elements, with no trend, and 1.2 to 1.3
/// times slower on a fused chain of 16 Mi.
pub(crate) const BANDWIDTH_TEAM: u32 = 8;

/// Flops each worker of a team above four must have on a compute-bound body.
///
/// Measured on the same host from attention of 64 Mi to 6 Gi flops with its backward pass:
/// at 64 Mi flops eight workers are 1.8 times and sixteen 2.3 times faster than four, at
/// 1.6 Gi flops 1.9 and 2.8 times. Smaller attention was not measured on a wide team, so
/// the share starts wide teams near the smallest size measured.
pub(crate) const WIDE_FLOPS_PER_WORKER: u64 = 4 * 1024 * 1024;

/// Team sizes above four under `limit`, ascending: 8, 16 and 32 while they leave a quarter
/// of `limit` free. Empty when `limit` is below ten.
///
/// A team that takes every core waits for whichever worker lost its core to another
/// thread. Measured on the same host: attention of [8, 8, 64, 64] takes 0.058 ms on 16
/// workers and 0.050 ms on all 24 when nothing else runs, and 0.064 ms against 0.098 ms
/// with four cores busy; a packed team of all 24 on a linear layer of [128, 768] to 768
/// takes 0.76 ms where four workers take 0.25 ms and sixteen 0.13 ms.
pub(crate) fn wide_teams(limit: u32) -> impl Iterator<Item = u32> + Clone {
    let widest = limit - limit / 4;
    [8u32, 16, 32]
        .into_iter()
        .filter(move |&workers| workers <= widest)
}

/// Issued bytes at which a bandwidth-bound body first takes a team of `workers`.
#[inline]
pub(crate) const fn bandwidth_floor(workers: u32) -> u64 {
    let share = if workers > MAX_TEAM {
        WIDE_BYTES_PER_WORKER
    } else {
        ISSUED_BYTES_PER_WORKER
    };
    share.saturating_mul(workers as u64)
}

/// Whether `flops` of compute-bound work give every worker of a team above four its share.
/// Teams of up to four keep their family's own gates.
#[inline]
pub(crate) const fn wide_flops_pay(flops: u64, workers: u32) -> bool {
    workers <= MAX_TEAM || flops >= WIDE_FLOPS_PER_WORKER.saturating_mul(workers as u64)
}

/// The widest team above four under `limit` that `pays` admits, when the rungs below it pay
/// as well.
#[inline]
pub(crate) fn widest_paying(limit: u32, pays: impl Fn(u32) -> bool) -> Option<u32> {
    wide_teams(limit)
        .take_while(|&workers| pays(workers))
        .last()
}

/// Largest narrow team under `limit` whose workers each see 64 KiB of `issued_bytes`.
#[inline]
pub(crate) fn bandwidth_workers(issued_bytes: u64, limit: u32) -> u32 {
    if limit >= 4 && issued_bytes >= bandwidth_floor(4) {
        4
    } else if limit >= 2 && issued_bytes >= bandwidth_floor(2) {
        2
    } else {
        1
    }
}

/// Serial team plus every larger narrow team the issued traffic admits.
pub(crate) fn bandwidth_teams(issued_bytes: u64, limit: u32) -> impl Iterator<Item = u32> {
    let admitted = bandwidth_workers(issued_bytes, limit);
    [1, 2, 4]
        .into_iter()
        .filter(move |workers| *workers <= admitted)
}

/// The team above four of a bandwidth-bound body under `limit`: up to [`BANDWIDTH_TEAM`]
/// workers that each see [`WIDE_BYTES_PER_WORKER`] of `issued_bytes`.
#[inline]
pub(crate) fn bandwidth_wide(issued_bytes: u64, limit: u32) -> Option<u32> {
    widest_paying(limit, |workers| {
        workers <= BANDWIDTH_TEAM && issued_bytes >= bandwidth_floor(workers)
    })
}
