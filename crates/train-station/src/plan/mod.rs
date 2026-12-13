//! Compiled execution.
//!
//! [`Fusion`] graphs, [`Executable`] programs, compile options and reports, and the planning
//! extension types ([`Plan`], [`Region`], [`Lowering`], [`Generator`]), which are a preview and
//! may change in a 0.x release.

mod application;
mod author;
mod cache;
mod capture;
mod compile;
mod generator;
mod generator_device;
mod identity;
mod native;
pub(crate) use cache::PlanCache;
pub use cache::PlanCacheStats;
pub(crate) use identity::{Identity, InvocationIdentity};
mod definition;
mod dependencies;
mod executable;
mod fusion;
mod iteration;
pub(crate) mod layout;
pub(crate) mod reduction;
mod region;
mod row_fusion;
pub(crate) mod scratch;
mod structured_discovery;
mod tile_schedule;
mod tiled;
mod training;
pub(crate) use compile::VariantReplay;
pub(crate) use fusion::{automatic, make_up};
pub(crate) use tile_schedule::issued_per_element;
pub(crate) use tiled::{TileInput, TiledSchedule};

pub use compile::{
    Choice, CompileReport, DeclineReason, Declined, Explanation, MissReason, Operands, Producer,
    VariantKind, VariantReport,
};
pub use compile::{CompileLimits, CompileOptions, Specialization, SpecializationPolicy};
pub use definition::{
    Dimension, Fusion, FusionBuilder, FusionIdentity, FusionLimits, IntoTensors, Slot,
};
pub use dependencies::{DependencyDeclaration, GradientSupport};
pub use executable::Executable;
pub use fusion::{Lowering, LoweringIdentity, LoweringSpec};
pub(crate) use generator::GeneratorDescriptor;
pub use generator::{
    Applicability, Generation, GenerationKind, GenerationRequest, Generator, GeneratorIdentity,
    GeneratorSpec, NativeEntry,
};
pub use generator_device::DeviceEntry;
pub use native::{NativeAddMulProvider, NativeProbe, NativeTier};
pub use region::{Region, RegionNode, RegionSave};

use std::sync::Arc;

use crate::Runtime;
use crate::kernel::{CostEstimate, FallbackReason, KernelConfiguration, KernelIdentity};
use crate::operation::{CatalogOpId, FailureBehavior, Numerics, OutputAlias, TensorSpec};

/// Validated metadata and preferred schedule for an operation or interpreted region.
/// Actual storage, scratch and execution grants belong to each invocation.
/// Concurrent and reentrant uses share placements, never live writable frames.
///
/// # Stability
/// Preview: this planning extension surface may change in a 0.x release. [`Fusion`] and
/// [`FusionBuilder`] remain supported.
#[derive(Debug)]
pub struct Plan {
    pub(crate) source: Option<Arc<Fusion>>,
    pub(crate) tiled: Option<Box<TiledSchedule>>,
    pub(crate) scratch: Box<[scratch::ScratchPlan]>,
    pub(crate) physical: Option<Box<layout::PhysicalSchedule>>,
    pub(crate) operation: CatalogOpId,
    pub(crate) attributes: crate::operation::InvocationAttributes,
    pub(crate) inputs: Box<[TensorSpec]>,
    pub(crate) outputs: Box<[TensorSpec]>,
    pub(crate) numerics: Numerics,
    pub(crate) failure: FailureBehavior,
    pub(crate) aliases: Box<[OutputAlias]>,
    pub(crate) kernel: KernelIdentity,
    pub(crate) kernel_index: usize,
    pub(crate) configuration: KernelConfiguration,
    pub(crate) hardware_epoch: u64,
    pub(crate) worker_limit: u32,
    pub(crate) cost: CostEstimate,
    pub(crate) fallback: FallbackReason,
    pub(crate) extension: Extension,
}

/// Compiled capability attached to a plan beyond its ordinary schedule.
#[derive(Debug)]
pub(crate) enum Extension {
    None,
    Structured(Box<reduction::Structured>),
    /// A compiled definition: shared source, guarded variants and a shape program.
    Variants(Box<compile::variants::VariantSet>),
    /// Registered native code behind a guarded variant.
    Native(generator::Native),
    /// Registered device code behind a guarded variant.
    Device(generator_device::DeviceNative),
}

impl Extension {
    /// Whether the code serves only operands that have the output's shape and are packed.
    #[inline]
    pub(crate) fn packed_only(&self) -> bool {
        match self {
            Self::Native(native) => native.applicability.packed_only,
            Self::Device(_) => true,
            _ => false,
        }
    }
}

impl Plan {
    /// Complete data-free source of any automatic replacement.
    #[inline]
    pub fn fusion(&self) -> Option<&Fusion> {
        self.source.as_deref()
    }

    /// Finite interpreted tile candidates; empty for an ordinary single operation.
    #[inline]
    pub const fn tiled_configurations(&self) -> &[KernelConfiguration] {
        match &self.tiled {
            Some(schedule) => &schedule.configurations,
            None => &[],
        }
    }

    /// Source operations in an automatic replacement, or one for an ordinary plan.
    #[inline]
    pub fn operation_count(&self) -> usize {
        self.source.as_ref().map_or(1, |source| source.nodes.len())
    }

    /// Scheduled replacement operation, or terminal operation of an interpreter.
    #[inline]
    pub const fn operation(&self) -> CatalogOpId {
        self.operation
    }

    #[inline]
    /// Ordered operand specifications this plan binds.
    pub fn inputs(&self) -> &[TensorSpec] {
        &self.inputs
    }

    #[inline]
    /// Ordered output specifications this plan publishes.
    pub fn outputs(&self) -> &[TensorSpec] {
        &self.outputs
    }

    #[inline]
    /// Numerical permissions preserved by the schedule.
    pub const fn numerics(&self) -> Numerics {
        self.numerics
    }

    #[inline]
    /// Whether execution can reject tensor contents after metadata binding.
    pub const fn failure(&self) -> FailureBehavior {
        self.failure
    }

    #[inline]
    /// Output-to-input alias relationships in output order.
    pub fn aliases(&self) -> &[OutputAlias] {
        &self.aliases
    }

    #[inline]
    /// Selected kernel implementation identity.
    pub const fn kernel(&self) -> KernelIdentity {
        self.kernel
    }

    #[inline]
    /// Preferred kernel schedule before invocation binding.
    pub const fn configuration(&self) -> KernelConfiguration {
        self.configuration
    }

    #[inline]
    /// Hardware snapshot epoch used to select the schedule.
    pub const fn hardware_epoch(&self) -> u64 {
        self.hardware_epoch
    }

    #[inline]
    /// CPU client worker ceiling used during planning.
    pub const fn worker_limit(&self) -> u32 {
        self.worker_limit
    }
}

/// Workers the owning runtime's CPU client may use, never below one.
#[inline]
pub(in crate::plan) fn clamped_worker_limit(runtime: &Runtime) -> u32 {
    runtime
        .cpu_executor()
        .client_worker_limit(runtime.cpu_client())
        .max(1) as u32
}

pub(crate) use dependencies::{DependencyTable, validate_dependencies};
pub(crate) use fusion::LoweringDescriptor;

#[cfg(test)]
mod tests;
