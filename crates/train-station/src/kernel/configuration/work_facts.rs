//! Kernel-owned work facts and the checked parts of a complete configuration.

#[cfg(doc)]
use super::KernelConfiguration;
use super::{
    ConfigurationIdentity, IsaLane, PackingChoice, ResourceRequirements, TailStrategy, Traversal,
};
use crate::kernel::matmul_blocking::PartitionMode;

/// Kernel-owned work and traffic. Peak and bandwidth rates stay unknown here.
///
/// `logical_bytes` counts element accesses, including repeated broadcast uses.
/// `issued_bytes` counts the distinct stream: a zero-stride repeat is issued once.
/// `cache_bytes` is an estimated unique footprint, not a measurement.
/// Address-span holes are not issued reads. The model has no rate input.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
pub struct WorkFacts {
    pub(super) flops: u64,
    pub(super) logical_bytes: u64,
    pub(super) issued_bytes: u64,
    pub(super) cache_bytes: u64,
    pub(super) dtype_bytes: u16,
    pub(super) useful_lanes: u16,
    pub(super) lane_width: u16,
    pub(super) peak_known: bool,
    pub(super) bandwidth_known: bool,
    pub(super) cache_known: bool,
}

impl WorkFacts {
    /// No arithmetic or traffic work and no known hardware rates or cache fit.
    pub const NONE: Self = Self {
        flops: 0,
        logical_bytes: 0,
        issued_bytes: 0,
        cache_bytes: 0,
        dtype_bytes: 0,
        useful_lanes: 1,
        lane_width: 1,
        peak_known: false,
        bandwidth_known: false,
        cache_known: false,
    };

    /// Analytical facts. Rates stay unknown; a detected cache fit sets `cache_known`.
    #[inline]
    pub const fn analytical(
        traffic: (u64, u64, u64, u64),
        lanes: (u16, u16, u16),
        cache_known: bool,
    ) -> Self {
        let (flops, logical_bytes, issued_bytes, cache_bytes) = traffic;
        let (dtype_bytes, useful_lanes, lane_width) = lanes;
        Self {
            flops,
            logical_bytes,
            issued_bytes,
            cache_bytes,
            dtype_bytes,
            useful_lanes: if useful_lanes == 0 { 1 } else { useful_lanes },
            lane_width: if lane_width == 0 { 1 } else { lane_width },
            peak_known: false,
            bandwidth_known: false,
            cache_known,
        }
    }

    #[inline]
    pub(crate) const fn with_flops(mut self, flops: u64) -> Self {
        self.flops = flops;
        self
    }

    /// Floating-point operations in the modeled work.
    #[inline]
    pub const fn flops(self) -> u64 {
        self.flops
    }

    /// Logical access bytes, including repeated broadcast uses.
    #[inline]
    pub const fn logical_bytes(self) -> u64 {
        self.logical_bytes
    }

    /// Issued stream bytes, counting a zero-stride repeat once.
    #[inline]
    pub const fn issued_bytes(self) -> u64 {
        self.issued_bytes
    }

    /// Estimated unique footprint in bytes; this is not measured traffic.
    #[inline]
    pub const fn cache_bytes(self) -> u64 {
        self.cache_bytes
    }

    /// Bytes per modeled element.
    #[inline]
    pub const fn dtype_bytes(self) -> u16 {
        self.dtype_bytes
    }

    /// Useful elements in the modeled lane group.
    #[inline]
    pub const fn useful_lanes(self) -> u16 {
        self.useful_lanes
    }

    /// Elements in the configured ISA lane group.
    #[inline]
    pub const fn lane_width(self) -> u16 {
        self.lane_width
    }

    /// Whether a peak arithmetic rate is known; external analytical facts keep it false.
    #[inline]
    pub const fn peak_known(self) -> bool {
        self.peak_known
    }

    /// Whether a bandwidth rate is known; external analytical facts keep it false.
    #[inline]
    pub const fn bandwidth_known(self) -> bool {
        self.bandwidth_known
    }

    /// Whether detected cache information establishes the modeled cache fit.
    #[inline]
    pub const fn cache_known(self) -> bool {
        self.cache_known
    }
}

/// Checked inputs for [`KernelConfiguration::try_new`].
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
pub struct ConfigurationParts {
    /// Stable name and version of the complete schedule.
    pub identity: ConfigurationIdentity,
    /// Worker, scratch and barrier requirements.
    pub resources: ResourceRequirements,
    /// ISA lane group implemented by the body.
    pub isa: IsaLane,
    /// Strategy for elements outside full vectors or tiles.
    pub tail: TailStrategy,
    /// Operand representation and panel-sharing policy.
    pub packing: PackingChoice,
    /// Live layout traversal implemented by the body.
    pub traversal: Traversal,
    /// Replay marker retained in the complete configuration.
    pub replay: bool,
    /// Body-defined tile parameters; matmul uses `(rows, columns, contraction extent)`.
    pub tiles: (u16, u16, u16),
    /// Row extent of the register microkernel.
    pub mr: u16,
    /// Column extent of the register microkernel.
    pub nr: u16,
    /// Assignment of output macro tiles to workers.
    pub partition: PartitionMode,
    /// Analytical arithmetic, traffic and lane-use facts.
    pub work: WorkFacts,
}
