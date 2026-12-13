//! The recorded dispatch identity of one kernel choice.

use super::{
    ConfigurationIdentity, ConfigurationParameters, CostEstimate, FallbackReason, IsaLane,
    KernelConfiguration, SelectionKind, TailStrategy,
};
use crate::runtime::ProviderIdentity;

/// Recorded dispatch identity: kernel, configuration, workers, and cost trace.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
pub struct SelectedPath {
    /// Registered kernel name, or the name of a synthetic execution path.
    pub name: &'static str,
    /// Semantic version of the recorded kernel or synthetic path.
    pub version: &'static str,
    provider: Option<ProviderIdentity>,
    parameters: ConfigurationParameters,
    workers: u32,
    fallback: FallbackReason,
    estimated_bytes: u64,
    estimated_flops: u64,
    logical_bytes: u64,
    cache_bytes: u64,
    bandwidth_known: bool,
    peak_known: bool,
    cache_known: bool,
    selection: SelectionKind,
}

impl SelectedPath {
    /// Registered provider, absent for synthetic compiled/interpreted path records.
    #[inline]
    pub const fn provider(self) -> Option<ProviderIdentity> {
        self.provider
    }

    /// Complete schedule passed to the body after grant-time binding.
    #[inline]
    pub const fn parameters(self) -> ConfigurationParameters {
        self.parameters
    }

    /// Name and version of the complete bound schedule.
    #[inline]
    pub const fn configuration(self) -> ConfigurationIdentity {
        self.parameters.identity()
    }

    /// Worker count recorded after grant-time binding.
    #[inline]
    pub const fn workers(self) -> u32 {
        self.workers
    }

    /// ISA lane group of the bound schedule.
    #[inline]
    pub const fn isa(self) -> IsaLane {
        self.parameters.isa()
    }

    /// Edge strategy of the bound schedule.
    #[inline]
    pub const fn tail(self) -> TailStrategy {
        self.parameters.tail()
    }

    /// Bound first tile parameter: matrix rows or fused-region node count.
    #[inline]
    pub const fn tile_m(self) -> u16 {
        self.parameters.tile_m()
    }

    /// Bound second tile parameter: matrix columns or elementwise block width.
    #[inline]
    pub const fn tile_n(self) -> u16 {
        self.parameters.tile_n()
    }

    /// Bound third tile parameter: matrix contraction extent or reduction chunk exponent.
    #[inline]
    pub const fn tile_k(self) -> u16 {
        self.parameters.tile_k()
    }

    /// Recorded reason for schedule selection or fallback.
    #[inline]
    pub const fn fallback(self) -> FallbackReason {
        self.fallback
    }

    /// Estimated issued traffic bytes used in the cost trace.
    #[inline]
    pub const fn estimated_bytes(self) -> u64 {
        self.estimated_bytes
    }

    /// Estimated floating-point operations used in the cost trace.
    #[inline]
    pub const fn estimated_flops(self) -> u64 {
        self.estimated_flops
    }

    /// Whether the cost trace had a known bandwidth rate.
    #[inline]
    pub const fn bandwidth_known(self) -> bool {
        self.bandwidth_known
    }

    /// Whether the cost trace had a known peak arithmetic rate.
    #[inline]
    pub const fn peak_known(self) -> bool {
        self.peak_known
    }

    /// Estimated logical access bytes, including repeated broadcast uses.
    #[inline]
    pub const fn logical_bytes(self) -> u64 {
        self.logical_bytes
    }

    /// Estimated unique cache footprint in bytes.
    #[inline]
    pub const fn cache_bytes(self) -> u64 {
        self.cache_bytes
    }

    /// Whether detected cache information informed the cost trace.
    #[inline]
    pub const fn cache_known(self) -> bool {
        self.cache_known
    }

    pub(crate) fn capture(
        kernel: crate::kernel::KernelIdentity,
        configuration: KernelConfiguration,
        facts: (u32, CostEstimate, FallbackReason),
    ) -> Self {
        let (workers, cost, fallback) = facts;
        Self {
            name: kernel.name,
            version: kernel.version,
            provider: None,
            parameters: configuration.parameters(),
            workers,
            fallback,
            estimated_bytes: cost.bytes(),
            estimated_flops: cost.flops(),
            logical_bytes: cost.logical_bytes(),
            cache_bytes: cost.cache_bytes(),
            bandwidth_known: cost.bandwidth_known(),
            peak_known: cost.peak_known(),
            cache_known: cost.cache_known(),
            selection: SelectionKind::Analytical,
        }
    }

    #[inline]
    pub(crate) const fn with_provider(mut self, provider: ProviderIdentity) -> Self {
        self.provider = Some(provider);
        self
    }

    /// Records how the choice was reached. A capture starts analytical.
    #[inline]
    #[must_use]
    pub(crate) const fn with_selection(mut self, selection: SelectionKind) -> Self {
        self.selection = selection;
        self
    }

    /// Whether an analytical ranking, a measured record, an expired record, a
    /// disabled tuner or an inconclusive session produced this choice.
    #[inline]
    pub const fn selection(self) -> SelectionKind {
        self.selection
    }
}
