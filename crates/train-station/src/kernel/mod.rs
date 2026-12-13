//! Kernel authorship contracts.
//!
//! The [`Kernel`] trait, kernel identities and descriptors, the borrows a kernel receives
//! ([`KernelCall`]), and the configuration and selection types that describe how a kernel runs.
//! Concrete kernel types are in [`kernels`](crate::kernels).

mod tile;
pub use tile::{TileCall, TileFailure, TileImplementation, TilePairImplementation};
mod configuration;
#[cfg(any(test, feature = "validation"))]
pub(crate) mod elementwise_gate;
mod matmul_blocking;
mod matmul_whole;
pub(crate) mod team_budget;
pub(crate) use configuration::{
    AHEAD_BOTH, AHEAD_LEFT, CostEstimate, CostInput, ELEMENTWISE_GRAIN, ElementwiseSpec,
    ForcedSchedule, LiveSpan, MATMUL_TEAM_LIMIT, MatmulSpec, Proposal, bind_configuration,
    bind_exact_configuration, cap_workers, configuration_versions, detected_l1, detected_l2,
    detected_l3, elementwise_candidates, estimate_cost, hybrid_or_unknown_cores, layout_access,
    mapped_reduction_tree_chunks, matmul_candidates, partition_contiguous, reduction_tree,
    reduction_tree_chunks, serial_direct, signature_access, span_bytes, team_limit,
};
pub use configuration::{
    CandidateAdmission, ConfigurationIdentity, ConfigurationMode, ConfigurationParameters,
    ConfigurationParts, ConfigurationQuery, ConfigurationSet, FallbackReason, IsaLane,
    KernelConfiguration, MAX_CANDIDATES, MAX_PROPOSALS, PackingChoice, ResourceRequirements,
    SelectedPath, SelectionKind, TailStrategy, Traversal, WorkFacts,
};
#[cfg(feature = "validation")]
pub(crate) use elementwise_gate::with_elementwise_gate;
pub(crate) use matmul_blocking::gemm_scratch_bytes_for;
pub use matmul_blocking::{MatmulBlocking, PartitionMode};
#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
pub(crate) use matmul_whole::ACROSS_ROWS;
pub(crate) use matmul_whole::{COLUMN_BLOCK_BYTES, TileFeed, WholeShape, across_rows, feed_packs};

mod call;
mod catalog;
mod contract;
mod descriptor;
mod dispatch_mode;
mod erased;
mod identity;
pub use call::{KernelCall, KernelInput, KernelOutput};
pub(crate) use catalog::SelectedSchedule;
pub(crate) use catalog::{eligible_kernels, freeze_kernels, select_kernel};
pub use contract::{DEFAULT_KERNEL_PRIORITY, Kernel, KernelDomain, KernelOutcome, KernelSignature};
pub use descriptor::KernelDescriptor;
pub use dispatch_mode::DispatchMode;
pub use identity::{KernelFeature, KernelIdentity, KernelSpec};

const fn assert_send_sync<T: Send + Sync>() {}
const _: () = assert_send_sync::<KernelOutcome>();
const _: () = assert_send_sync::<KernelIdentity>();
const _: () = assert_send_sync::<KernelFeature>();
const _: () = assert_send_sync::<KernelSpec>();
const _: () = assert_send_sync::<KernelDescriptor>();
const _: () = assert_send_sync::<DispatchMode>();

pub(crate) use configuration::convolution_candidates;

#[cfg(test)]
pub(crate) use configuration::tests::proposal_harness::verify_multi_output;
