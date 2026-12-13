//! Selected-path traffic captured after the block, and observed timing flags.

use train_station::Runtime;
use train_station::runtime::{HardwareProfile, PlacementPreference};

use super::PathId;
use super::wire::{TimedFacts, TimingTicket};

const FLAG_BANDWIDTH: u8 = 1;
const FLAG_PEAK: u8 = 2;
pub(super) const FLAG_FENCE: u8 = 4;
pub(super) const FLAG_SKIP: u8 = 8;
pub(super) const FLAG_REUSE: u8 = 16;
const FLAG_DEBUG: u8 = 32;
pub(super) const FLAG_MATERIALIZE: u8 = 64;
/// Flags derived from observed work; the rest come from selected paths and build.
pub(super) const OBSERVED_FLAGS: u8 = FLAG_FENCE | FLAG_SKIP | FLAG_REUSE | FLAG_MATERIALIZE;

pub(super) struct PathSum {
    pub(super) flops: u64,
    pub(super) logical_bytes: u64,
    pub(super) issued_bytes: u64,
    pub(super) cache_bytes: u64,
    pub(super) admitted: u32,
    pub(super) isa: u8,
    pub(super) bandwidth_known: bool,
    pub(super) peak_known: bool,
    pub(super) ids: Vec<PathId>,
}

/// One owner's timed block and its untimed capture.
pub(super) struct Block {
    pub(super) ns: u64,
    pub(super) paths: PathSum,
    pub(super) output_bytes: u64,
    /// Flags aggregated from the owner's actual timed iteration receipts.
    pub(super) observed: u8,
}

pub(super) fn path_sum(runtime: &Runtime) -> PathSum {
    let selected = runtime.selected_paths();
    if selected.is_empty() {
        return PathSum::empty();
    }

    let mut sum = PathSum {
        bandwidth_known: true,
        peak_known: true,
        admitted: 0,
        ..PathSum::empty()
    };

    for path in selected {
        sum.flops = sum.flops.saturating_add(path.estimated_flops());
        sum.logical_bytes = sum.logical_bytes.saturating_add(path.logical_bytes());
        sum.issued_bytes = sum.issued_bytes.saturating_add(path.estimated_bytes());
        sum.cache_bytes = sum.cache_bytes.saturating_add(path.cache_bytes());
        sum.admitted = sum.admitted.max(path.workers());
        sum.isa = isa_tag(path.isa().as_str());
        sum.bandwidth_known &= path.bandwidth_known();
        sum.peak_known &= path.peak_known();
        let id = PathId::with_schedule(
            (path.name, path.version),
            (path.configuration().name(), path.workers()),
        );
        if !sum.ids.contains(&id) {
            sum.ids.push(id);
        }
    }

    sum
}

pub(super) fn facts(ticket: TimingTicket, block: &Block) -> TimedFacts {
    let paths = &block.paths;
    TimedFacts::new(
        block.ns,
        (
            paths.flops,
            paths.logical_bytes,
            paths.issued_bytes,
            paths.cache_bytes,
        ),
    )
    .with_output(block.output_bytes, ticket.iterations())
    .with_grant(granted_workers(ticket.workers()), paths.admitted)
    .with_isa(paths.isa)
    .with_flags(flag_bits(block))
}

/// Worker-budget-cap-v1: zero keeps automatic physical-core preference; positive
/// requests cap both engines to that count and the available topology/quota.
pub(crate) fn granted_workers(workers: u32) -> u32 {
    if workers == 1 {
        return 1;
    }
    budget_cap(
        workers,
        HardwareProfile::detect().preferred_workers(PlacementPreference::PhysicalCores),
    )
}

#[inline]
fn budget_cap(requested: u32, available: u32) -> u32 {
    let available = available.max(1);
    if requested == 0 {
        available
    } else {
        requested.min(available)
    }
}

fn flag_bits(block: &Block) -> u8 {
    let mut flags = block.observed & OBSERVED_FLAGS;
    if block.paths.bandwidth_known {
        flags |= FLAG_BANDWIDTH;
    }
    if block.paths.peak_known {
        flags |= FLAG_PEAK;
    }
    if cfg!(debug_assertions) {
        flags |= FLAG_DEBUG;
    }

    flags
}

fn isa_tag(name: &str) -> u8 {
    match name {
        "scalar" => 1,
        "sse" => 2,
        "avx2" => 3,
        "avx512" => 4,
        _ => 0,
    }
}

impl PathSum {
    pub(super) const fn empty() -> Self {
        Self {
            flops: 0,
            logical_bytes: 0,
            issued_bytes: 0,
            cache_bytes: 0,
            admitted: 0,
            isa: 1,
            bandwidth_known: false,
            peak_known: false,
            ids: Vec::new(),
        }
    }
}

#[cfg(test)]
mod tests;
