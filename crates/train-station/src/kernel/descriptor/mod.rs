//! Selection and dispatch accessors of a registered kernel descriptor.
use std::any::Any;
use std::fmt::{Debug, Formatter};

use crate::error::TensorError;
use crate::kernel::erased::ErasedKernel;
use crate::kernel::{
    ConfigurationQuery, ConfigurationSet, KernelCall, KernelDomain, KernelFeature, KernelIdentity,
    KernelOutcome, KernelSignature, TileCall, TileFailure,
};
use crate::operation::{CatalogOpId, Numerics, OperationIdentity};
use crate::runtime::{CPU_DEVICE, ProviderIdentity};

/// Frozen kernel registration: its operation, identity, provider, priority and requirements.
// Selection reads `kernel`, `features`, `priority`, `requirements` and `op_index` of every
// candidate on every call, so they come first and fill one cache line; the identities, read when
// a path is named, follow. The descriptor is cache-line aligned so the frozen table's placement
// in the heap does not decide how many lines a candidate touches.
#[repr(C, align(64))]
pub struct KernelDescriptor {
    pub(super) kernel: Box<dyn ErasedKernel>,
    pub(super) features: Box<[KernelFeature]>,
    pub(super) priority: i32,
    pub(super) op_index: u32,
    /// Required numerics, dtype domain, dependency admission and CPU placement; one field so the
    /// descriptor keeps the field order the selection loop was tuned on.
    pub(super) requirements: (Numerics, KernelDomain, bool, bool),
    pub(super) provider_order: u32,
    pub(super) catalog: crate::dtype::CatalogToken,
    pub(super) operation: OperationIdentity,
    pub(super) identity: KernelIdentity,
    pub(super) provider: ProviderIdentity,
}

impl KernelDescriptor {
    #[inline]
    pub(super) const fn requires_cpu(&self) -> bool {
        self.requirements.3
    }

    #[inline]
    pub(super) fn devices_permitted(&self, signature: KernelSignature<'_>) -> bool {
        !self.requires_cpu()
            || signature
                .inputs
                .iter()
                .chain(signature.outputs)
                .all(|spec| spec.device == CPU_DEVICE)
    }

    #[inline]
    pub(crate) const fn accepts_dependencies(&self) -> bool {
        self.requirements.2
    }

    pub(crate) fn supports_pair(&self, left: &dyn Any, right: &dyn Any) -> bool {
        self.kernel.supports_pair(left, right)
    }

    pub(crate) fn run_pair(&self, attributes: (&dyn Any, &dyn Any), call: TileCall<'_>) {
        self.kernel.run_pair(attributes, call);
    }

    pub(crate) fn supports_tile(
        &self,
        attributes: &dyn Any,
        signature: KernelSignature<'_>,
    ) -> bool {
        self.kernel.supports_tile(attributes, signature)
    }

    pub(crate) fn run_tile(
        &self,
        attributes: &dyn Any,
        call: TileCall<'_>,
    ) -> Result<(), TileFailure> {
        self.kernel.run_tile(attributes, call)
    }

    /// Registered operation's stable name and version.
    #[inline]
    pub const fn operation(&self) -> OperationIdentity {
        self.operation
    }

    /// Kernel name and semantic version within its operation and provider.
    #[inline]
    pub const fn identity(&self) -> KernelIdentity {
        self.identity
    }

    /// Dense operation identifier belonging to this frozen catalog.
    #[inline]
    pub const fn operation_id(&self) -> CatalogOpId {
        CatalogOpId::new(self.catalog, self.op_index)
    }

    /// Catalog priority used to break equal-cost selection ties; higher wins.
    #[inline]
    pub const fn priority(&self) -> i32 {
        self.priority
    }

    /// Provider that registered this kernel.
    #[inline]
    pub const fn provider(&self) -> ProviderIdentity {
        self.provider
    }

    /// First requirement, if any. Use [`Self::features`] for the complete set.
    #[inline]
    pub const fn feature(&self) -> Option<KernelFeature> {
        match self.features.first() {
            Some(feature) => Some(*feature),
            None => None,
        }
    }

    /// Complete set of named capabilities required by this kernel.
    #[inline]
    pub const fn features(&self) -> &[KernelFeature] {
        &self.features
    }

    /// Whether every named requirement is enabled by the runtime.
    #[inline]
    pub fn features_enabled(&self, disabled: &[KernelFeature]) -> bool {
        self.features
            .iter()
            .all(|feature| !disabled.contains(feature))
    }

    /// Numerical permissions required before this kernel can be selected.
    #[inline]
    pub const fn required_numerics(&self) -> Numerics {
        self.requirements.0
    }

    /// Input domain this kernel serves; a candidate-list hint, not an eligibility rule.
    #[inline]
    pub const fn domain(&self) -> KernelDomain {
        self.requirements.1
    }

    pub(crate) fn require_feature(&mut self, feature: KernelFeature) {
        if !self.features.contains(&feature) {
            let mut features = self.features.to_vec();
            features.push(feature);
            self.features = features.into_boxed_slice();
        }
    }

    #[inline]
    pub(crate) const fn op_index(&self) -> u32 {
        self.op_index
    }

    #[inline]
    pub(crate) const fn provider_order(&self) -> u32 {
        self.provider_order
    }

    pub(crate) fn supports(&self, attributes: &dyn Any, signature: KernelSignature<'_>) -> bool {
        // Planning probes use this doorway too, without walking catalog eligibility.
        self.devices_permitted(signature) && self.kernel.supports(attributes, signature)
    }

    pub(crate) fn configurations(
        &self,
        attributes: &dyn Any,
        query: ConfigurationQuery<'_>,
    ) -> ConfigurationSet {
        self.kernel.configurations(attributes, query)
    }

    pub(crate) fn run(
        &self,
        attributes: &dyn Any,
        call: KernelCall<'_>,
    ) -> Result<KernelOutcome, TensorError> {
        self.kernel.run(attributes, call)
    }
}

impl Debug for KernelDescriptor {
    fn fmt(&self, formatter: &mut Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_struct("KernelDescriptor")
            .field("operation", &self.operation)
            .field("identity", &self.identity)
            .field("priority", &self.priority)
            .field("provider", &self.provider)
            .field("features", &self.features)
            .field("required_numerics", &self.requirements.0)
            .field("domain", &self.requirements.1)
            .field("cpu_only", &self.requirements.3)
            .finish_non_exhaustive()
    }
}

#[cfg(test)]
mod tests;
