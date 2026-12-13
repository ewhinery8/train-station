//! Complete CPU kernel configurations and bounded analytical selection.
//!
//! The model has no hardware peak (`P`) or DRAM bandwidth (`B`) input.
//! [`estimate_cost`] is a structural prune: it charges dispatch and launch and
//! omits `FLOPs/P` and `bytes/B`. It is not the companion full-cost model and
//! not a measured winner. Catalog priority is the deterministic tie-break.
//!
//! Candidate limit: [`MAX_CANDIDATES`] complete schedules per kernel, not a
//! Cartesian product of tile/unroll/thread parameters. The catalog keeps a
//! bounded set of the best records and does not drop a later eligible winner.
//!
//! Grain: elementwise teams are 1, optionally 2, optionally 4 when `numel` pays for
//! wakeup. Elementwise, fused, row-wise, matrix-product, `linear` and attention kernels
//! also offer one team above four when its workers each have a measured share of the work
//! and it leaves a quarter of the limit free (`kernel::team_budget`); the other kernels
//! stop at four. Team size is also capped by detected physical cores when that count is
//! known. [`ConfigurationMode::Propose`] offers the actual worker classes to tuning trials.

use crate::kernel::KernelSignature;
use crate::kernel::matmul_blocking::PartitionMode;
use crate::runtime::HardwareSnapshot;
use crate::runtime::WorkerClasses;

/// Bounded complete schedules one kernel may enumerate for a call.
pub const MAX_CANDIDATES: usize = 8;
/// Widest team of the narrow ladder (serial, two, four), where [`cap_workers`] stops. A
/// kernel family whose teams grow past it asks with [`team_limit`] instead.
pub(crate) const MAX_TEAM: u32 = 4;
/// Elementwise grain: extra workers only when each would see at least this many elements.
pub(crate) const ELEMENTWISE_GRAIN: usize = 4096;
/// Independent output-row grain for matmul teams.
pub(crate) const MATMUL_GRAIN: usize = 64;
/// Widest matmul team its packed-panel barrier can hold. The analytical enumeration and
/// tuning proposals both stop here, so every schedule offered is one the body can run.
pub(crate) const MATMUL_TEAM_LIMIT: u32 = 32;
/// F32 elements per 64-byte cache line. Partition starts snap here when the split allows.
pub(crate) const CACHE_LINE_F32: usize = 16;

const CONFIG_VERSION: &str = "1.0.0";
/// Sum schedules whose numerical body is the canonical tree.
const CANONICAL_CONFIG_VERSION: &str = "1.0.0";
/// Matmul packed GEMM schedules. Identity names the ISA body and tiles.
const MATMUL_CONFIG_VERSION: &str = "1.0.0";
const DISPATCH_UNITS: u64 = 100;
const LAUNCH_UNITS: u64 = 4_000;
const PACK_UNITS: u64 = 0;

/// One complete, named CPU schedule.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
pub struct KernelConfiguration {
    identity: ConfigurationIdentity,
    resources: ResourceRequirements,
    isa: IsaLane,
    tail: TailStrategy,
    packing: PackingChoice,
    traversal: Traversal,
    replay: bool,
    tile_m: u16,
    tile_n: u16,
    tile_k: u16,
    mr: u16,
    nr: u16,
    partition: PartitionMode,
    work: WorkFacts,
    /// Complete schedule retained for exact forcing, outside automatic payback.
    force_only: bool,
}

/// Stack-resident enumerated configurations. An empty set means one opaque serial candidate.
///
/// [`Self::omitted`] counts legal schedules the set could not hold: later proposal
/// pages, or a push that found the set full. A full set never drops one silently.
#[derive(Clone, Copy, Debug)]
pub struct ConfigurationSet {
    slots: [KernelConfiguration; MAX_CANDIDATES],
    len: u8,
    omitted: u16,
}

/// Facts a kernel needs to enumerate a bounded candidate set.
///
/// The default [`ConfigurationMode::Seed`] is the analytical enumeration dispatch
/// ranks on every call. [`Self::proposing`] asks the shared helpers for a page of the
/// wider tuning shortlist instead.
#[derive(Clone, Copy, Debug)]
pub struct ConfigurationQuery<'a> {
    signature: KernelSignature<'a>,
    hardware: Option<&'a HardwareSnapshot>,
    worker_limit: u32,
    proposal: Proposal,
}

mod convolution;
pub(crate) use convolution::convolution_candidates;
mod access;
mod cost;
mod elementwise;
mod fallback;
mod identity;
mod isa;
mod matmul;
pub(crate) use matmul::column::{AHEAD_BOTH, AHEAD_LEFT};
mod names;
mod parameters;
mod proposals;
mod proposals_matmul;
mod reduction;
mod resources;
mod schedule;
mod selected_path;
mod selection;
mod set;
mod traversal;
mod work_facts;

pub(crate) use access::{
    cap_workers, detected_l1, detected_l2, detected_l3, hybrid_or_unknown_cores, layout_access,
    serial_direct, signature_access, span_bytes, team_limit,
};
pub(crate) use cost::{CostEstimate, CostInput};
pub(crate) use elementwise::{ElementwiseSpec, elementwise_candidates};
pub use fallback::{CandidateAdmission, FallbackReason};
pub use identity::ConfigurationIdentity;
pub use isa::{IsaLane, PackingChoice, TailStrategy};
pub(crate) use matmul::{MatmulSpec, matmul_candidates};
pub use parameters::ConfigurationParameters;
pub(crate) use proposals::Proposal;
pub use proposals::{ConfigurationMode, MAX_PROPOSALS};
pub(crate) use reduction::{mapped_reduction_tree_chunks, reduction_tree, reduction_tree_chunks};
pub use resources::ResourceRequirements;
pub use selected_path::SelectedPath;
pub use selection::SelectionKind;
pub(crate) use set::{
    ForcedSchedule, bind_configuration, bind_exact_configuration, estimate_cost,
    partition_contiguous,
};
pub(crate) use traversal::LiveSpan;
pub use traversal::Traversal;
pub use work_facts::{ConfigurationParts, WorkFacts};

/// Configuration body versions that tuning records depend on.
pub(crate) const fn configuration_versions() -> [&'static str; 3] {
    [
        CONFIG_VERSION,
        CANONICAL_CONFIG_VERSION,
        MATMUL_CONFIG_VERSION,
    ]
}

const fn assert_copy_hash<T: Copy + Eq + PartialEq + core::hash::Hash + core::fmt::Debug>() {}
const _: () = assert_copy_hash::<ConfigurationIdentity>();
const _: () = assert_copy_hash::<IsaLane>();
const _: () = assert_copy_hash::<TailStrategy>();
const _: () = assert_copy_hash::<PackingChoice>();
const _: () = assert_copy_hash::<LiveSpan>();
const _: () = assert_copy_hash::<ResourceRequirements>();
const _: () = assert_copy_hash::<KernelConfiguration>();
const _: () = assert_copy_hash::<CostEstimate>();
const _: () = assert_copy_hash::<FallbackReason>();
const _: () = assert_copy_hash::<SelectedPath>();
const _: () = assert_copy_hash::<SelectionKind>();
const _: () = assert_copy_hash::<CostInput>();
const _: () = assert_copy_hash::<WorkFacts>();
const _: () = assert_copy_hash::<ConfigurationParts>();
const _: () = assert_copy_hash::<CandidateAdmission>();
const _: () = assert_copy_hash::<ConfigurationParameters>();
const _: () = assert_copy_hash::<ConfigurationMode>();
const _: () = assert_copy_hash::<Proposal>();

#[cfg(test)]
pub(crate) mod tests;
