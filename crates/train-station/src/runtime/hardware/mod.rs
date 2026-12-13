//! Detected CPU topology, quota and ISA facts, and CPU execution options.

use std::hash::{Hash, Hasher};
use std::ops::Deref;
use std::sync::Arc;

use crate::ops::shared::simd::CpuFeatures;
use crate::runtime::tuning::HardwareFingerprint;

/// How library threads are bound to CPUs.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
pub enum AffinityPolicy {
    /// Pin when the OS supports hard affinity; otherwise run unpinned.
    Automatic,
    /// Fail construction if hard pinning cannot be established.
    Required,
    /// Never pin library threads.
    Unpinned,
}

/// Preferred hardware threads for persistent workers.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
pub enum PlacementPreference {
    /// One hardware thread per physical core when topology is known.
    PhysicalCores,
    /// Include SMT siblings as distinct workers.
    Smt,
    /// Use every allowed logical processor.
    Logical,
}

/// How a worker thread is placed on the hardware.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
#[repr(u8)]
pub enum PlacementClass {
    /// One thread on its own physical core.
    PhysicalCore = 0,
    /// A hardware thread that shares its physical core with a sibling.
    Smt = 1,
    /// A thread on a machine whose cores differ in capacity.
    Heterogeneous = 2,
    /// A thread with no CPU binding.
    Unpinned = 3,
}

/// Whether this process can hard-pin library threads.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
pub enum PinningSupport {
    /// The OS lets this process pin threads to CPUs.
    HardAffinity,
    /// The OS offers no hard pinning.
    Unsupported,
    /// Pinning support could not be determined.
    Unknown,
}

/// Provenance of a hardware fact. Unknown stays unknown.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
pub enum FactProvenance {
    /// Read from the OS or the hardware.
    Detected,
    /// Not determined; stays unknown rather than guessed.
    Unknown,
    /// The OS does not provide this fact.
    Unsupported,
}

/// CPU-time quota imposed on the process, such as a container limit.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
pub struct CpuQuota {
    max_micros: Option<u64>,
    period_micros: Option<u64>,
    provenance: FactProvenance,
    unlimited: bool,
}

/// Performance or efficiency class of one logical CPU on a hybrid processor.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
pub enum CoreClass {
    /// Performance / `cpu_core` / EfficiencyClass high.
    Performance,
    /// Efficiency / `cpu_atom` / EfficiencyClass low.
    Efficiency,
    /// Unknown under WSL, missing sysfs/CPUID, or non-hybrid hosts.
    Unknown,
}

/// One allowed logical CPU and its known topology.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
pub struct CorePlacement {
    pub(in crate::runtime) logical: u32,
    pub(in crate::runtime) physical: Option<u32>,
    pub(in crate::runtime) package: Option<u32>,
    pub(in crate::runtime) numa: Option<u32>,
    pub(in crate::runtime) smt_sibling: bool,
    pub(in crate::runtime) core_class: CoreClass,
}

/// One data or unified cache observed for a CPU: its size and how many logical CPUs share it.
///
/// Instruction caches are not reported. A sharing count of zero means unknown.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
pub struct CacheGroup {
    level: u8,
    size_bytes: Option<u64>,
    shared_cpu_count: u32,
}

/// Whether this client may run CPU work on library helper threads.
///
/// `HelpersAllowed` is permission. A build without the `parallel` feature has
/// no library helpers, and a caller-only client never submits even when that
/// feature is enabled by another crate.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
#[repr(u8)]
pub enum CpuThreading {
    /// Numeric work and preparation stay on the calling owner.
    CallerOnly = 0,
    /// Library helpers may be used when this build includes them.
    HelpersAllowed = 1,
}

/// Whether this client may plan prepared operand representations (padded or
/// packed copies of an operand that several consumers share).
///
/// It only narrows. It never grants helpers: [`CpuThreading::CallerOnly`], the
/// worker ceiling and the capacity bound preparation exactly as they bound
/// compute. `Disabled` keeps every consumer on its complete direct path.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
#[repr(u8)]
pub enum CpuPreparation {
    /// Prepared representations may be planned under the client's policy.
    Allowed = 0,
    /// No prepared representation is planned; consumers read their operands directly.
    Disabled = 1,
}

/// CPU execution policy for one runtime's client: worker ceiling, affinity, placement,
/// threading, preparation and an optional CPU subset.
///
/// Start from [`Self::new`] (the same as [`Self::DEFAULT`]) and adjust with the `with_*`
/// methods. Pass it to [`RuntimeBuilder::cpu_execution`](crate::RuntimeBuilder::cpu_execution).
/// Invalid combinations are rejected when the client is registered.
#[derive(Clone, Debug, Eq, PartialEq, Hash)]
pub struct CpuExecutionOptions {
    max_workers: Option<u32>,
    affinity: AffinityPolicy,
    placement: PlacementPreference,
    threading: CpuThreading,
    preparation: CpuPreparation,
    allowed_cpus: Option<Box<[u32]>>,
    spin_iterations: u16,
}

/// Owned snapshot of a [`HardwareProfile`] that stays valid after the executor refreshes
/// its topology. Dereferences to the profile.
#[derive(Clone, Debug)]
pub struct HardwareSnapshot {
    inner: Arc<HardwareProfile>,
}

/// Immutable ISA, topology, quota and pinning facts about the CPUs an executor may use.
#[derive(Clone, Debug, Eq, PartialEq, Hash)]
pub struct HardwareProfile {
    pub(in crate::runtime) cpu_features: CpuFeatures,
    pub(in crate::runtime) pinning: PinningSupport,
    pub(in crate::runtime) pinning_provenance: FactProvenance,
    pub(in crate::runtime) quota: CpuQuota,
    /// Portable estimate used only when quota detection is unknown.
    pub(in crate::runtime) fallback_worker_limit: Option<u32>,
    pub(in crate::runtime) allowed_cpus: Box<[u32]>,
    pub(in crate::runtime) cpu_ids_known: bool,
    pub(in crate::runtime) logical_count: u32,
    pub(in crate::runtime) physical_core_count: Option<u32>,
    pub(in crate::runtime) smt_count: Option<u32>,
    pub(in crate::runtime) heterogeneous: bool,
    pub(in crate::runtime) topology_known: bool,
    pub(in crate::runtime) numa_nodes: Box<[u32]>,
    pub(in crate::runtime) cache_groups: Box<[CacheGroup]>,
    pub(in crate::runtime) cores: Box<[CorePlacement]>,
    /// True when allowed cores span more than one known P/E class.
    pub(in crate::runtime) hybrid_core_classes: bool,
    /// True when every allowed core has a known P/E class (not [`CoreClass::Unknown`]).
    pub(in crate::runtime) core_classes_known: bool,
    /// Derived from the facts above when the profile is built or restricted.
    pub(in crate::runtime) worker_classes: WorkerClasses,
    /// Derived like `worker_classes`; excludes `epoch`.
    pub(in crate::runtime) fingerprint: HardwareFingerprint,
    pub(in crate::runtime) epoch: u64,
}

pub(in crate::runtime) struct DetectedHardware {
    pub cpu_features: CpuFeatures,
    pub pinning: PinningSupport,
    pub pinning_provenance: FactProvenance,
    pub quota: CpuQuota,
    pub allowed_cpus: Box<[u32]>,
    pub cpu_ids_known: bool,
    pub logical_count: u32,
    pub physical_core_count: Option<u32>,
    pub smt_count: Option<u32>,
    pub heterogeneous: bool,
    pub topology_known: bool,
    pub numa_nodes: Box<[u32]>,
    pub cache_groups: Box<[CacheGroup]>,
    pub cores: Box<[CorePlacement]>,
    pub hybrid_core_classes: bool,
    pub core_classes_known: bool,
    pub epoch: u64,
}

impl AffinityPolicy {
    /// Stable lowercase name used in reports.
    #[inline]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Automatic => "automatic",
            Self::Required => "required",
            Self::Unpinned => "unpinned",
        }
    }
}

impl CpuPreparation {
    /// Stable lowercase name used in reports.
    #[inline]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Allowed => "allowed",
            Self::Disabled => "disabled",
        }
    }
}

impl CpuThreading {
    /// Stable lowercase name used in reports.
    #[inline]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::CallerOnly => "caller_only",
            Self::HelpersAllowed => "helpers_allowed",
        }
    }

    /// Permission and build inclusion together. `HelpersAllowed` is not a promise
    /// that a helper exists.
    #[inline]
    pub const fn permits_library_helpers(self) -> bool {
        matches!(self, Self::HelpersAllowed) && cfg!(feature = "parallel")
    }
}

impl PlacementPreference {
    /// Stable lowercase name used in reports.
    #[inline]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::PhysicalCores => "physical_cores",
            Self::Smt => "smt",
            Self::Logical => "logical",
        }
    }
}

impl PlacementClass {
    /// Stable lowercase name used in reports.
    #[inline]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::PhysicalCore => "physical_core",
            Self::Smt => "smt",
            Self::Heterogeneous => "heterogeneous",
            Self::Unpinned => "unpinned",
        }
    }
}

impl PinningSupport {
    /// Stable lowercase name used in reports.
    #[inline]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::HardAffinity => "hard_affinity",
            Self::Unsupported => "unsupported",
            Self::Unknown => "unknown",
        }
    }
}

impl FactProvenance {
    /// Stable lowercase name used in reports.
    #[inline]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Detected => "detected",
            Self::Unknown => "unknown",
            Self::Unsupported => "unsupported",
        }
    }
}

impl CpuQuota {
    /// A quota that could not be read.
    #[inline]
    pub const fn unknown() -> Self {
        Self {
            max_micros: None,
            period_micros: None,
            provenance: FactProvenance::Unknown,
            unlimited: false,
        }
    }

    /// A quota that was read and imposes no limit, with the period when known.
    #[inline]
    pub const fn unlimited(period_micros: Option<u64>) -> Self {
        Self {
            max_micros: None,
            period_micros,
            provenance: FactProvenance::Detected,
            unlimited: true,
        }
    }

    /// A quota of `max_micros` of CPU time per period, with the period when known.
    #[inline]
    pub const fn limited(max_micros: u64, period_micros: Option<u64>) -> Self {
        Self {
            max_micros: Some(max_micros),
            period_micros,
            provenance: FactProvenance::Detected,
            unlimited: false,
        }
    }

    /// CPU time allowed per period in microseconds; `None` when unknown or unlimited.
    #[inline]
    pub const fn max_micros(self) -> Option<u64> {
        self.max_micros
    }

    /// Length of the quota period in microseconds, when known.
    #[inline]
    pub const fn period_micros(self) -> Option<u64> {
        self.period_micros
    }

    /// Whether the quota was detected or is unknown.
    #[inline]
    pub const fn provenance(self) -> FactProvenance {
        self.provenance
    }

    /// True when the quota was read and imposes no limit.
    #[inline]
    pub const fn is_unlimited(self) -> bool {
        self.unlimited
    }

    /// Whole workers the quota allows (at least one); `None` without a finite quota and period.
    pub fn worker_limit(self) -> Option<u32> {
        let max = self.max_micros?;
        let period = self.period_micros?;

        if period == 0 {
            return None;
        }

        Some(max.div_ceil(period).max(1) as u32)
    }

    /// Combines two quota readings (cgroup levels); only the Linux detector reads several.
    #[cfg(target_os = "linux")]
    pub(in crate::runtime) fn tighter(self, other: Self) -> Self {
        match (self.worker_limit(), other.worker_limit()) {
            (Some(_), Some(_)) => {
                if ratio_le(self, other) {
                    self
                } else {
                    other
                }
            }
            (Some(_), None) => self,
            (None, Some(_)) => other,
            (None, None) if self.provenance() == FactProvenance::Unknown => other,
            (None, None) if other.provenance() == FactProvenance::Unknown => self,
            (None, None) => self,
        }
    }
}

#[cfg(target_os = "linux")]
fn ratio_le(left: CpuQuota, right: CpuQuota) -> bool {
    match (
        left.max_micros(),
        left.period_micros(),
        right.max_micros(),
        right.period_micros(),
    ) {
        (Some(left_max), Some(left_period), Some(right_max), Some(right_period)) => {
            left_max.saturating_mul(right_period) <= right_max.saturating_mul(left_period)
        }
        _ => false,
    }
}

impl CoreClass {
    /// Stable lowercase name used in reports.
    #[inline]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Performance => "performance",
            Self::Efficiency => "efficiency",
            Self::Unknown => "unknown",
        }
    }
}

impl CorePlacement {
    /// Logical CPU id.
    #[inline]
    pub const fn logical(self) -> u32 {
        self.logical
    }

    /// Physical core id, when known.
    #[inline]
    pub const fn physical(self) -> Option<u32> {
        self.physical
    }

    /// Package (socket) id, when known.
    #[inline]
    pub const fn package(self) -> Option<u32> {
        self.package
    }

    /// NUMA node id, when known.
    #[inline]
    pub const fn numa(self) -> Option<u32> {
        self.numa
    }

    /// True when this CPU is an SMT sibling of another allowed CPU.
    #[inline]
    pub const fn smt_sibling(self) -> bool {
        self.smt_sibling
    }

    /// P/E class of this CPU.
    #[inline]
    pub const fn core_class(self) -> CoreClass {
        self.core_class
    }
}

impl CacheGroup {
    /// A cache group at `level` of `size_bytes` shared by `shared_cpu_count` CPUs.
    #[inline]
    pub const fn new(level: u8, size_bytes: Option<u64>, shared_cpu_count: u32) -> Self {
        Self {
            level,
            size_bytes,
            shared_cpu_count,
        }
    }

    /// Cache level (1, 2, 3, ..).
    #[inline]
    pub const fn level(self) -> u8 {
        self.level
    }

    /// Cache size in bytes, when known.
    #[inline]
    pub const fn size_bytes(self) -> Option<u64> {
        self.size_bytes
    }

    /// Observed logical CPUs sharing this cache; zero means unknown.
    #[inline]
    pub const fn shared_cpu_count(self) -> u32 {
        self.shared_cpu_count
    }
}

#[cfg(feature = "validation")]
mod cpuid_cache;
#[cfg(feature = "validation")]
pub use cpuid_cache::CpuidCacheFact;

mod classes;
mod detect;
#[cfg(target_os = "linux")]
mod linux;
mod process;
mod profile;
#[cfg(test)]
pub(in crate::runtime) mod tests;
pub use classes::{ClassTopology, MAX_WORKER_CLASSES, WorkerClasses};
