//! Checked CPU execution options and the read-only hardware profile and snapshot.

use super::{
    AffinityPolicy, Arc, CacheGroup, CoreClass, CorePlacement, CpuExecutionOptions, CpuFeatures,
    CpuPreparation, CpuQuota, CpuThreading, Deref, FactProvenance, HardwareFingerprint,
    HardwareProfile, HardwareSnapshot, Hash, Hasher, PinningSupport, PlacementClass,
    PlacementPreference, WorkerClasses,
};

impl CpuExecutionOptions {
    /// Options with no ceiling, unpinned workers, physical-core preference, helpers allowed and
    /// preparation allowed.
    pub const DEFAULT: Self = Self {
        max_workers: None,
        affinity: AffinityPolicy::Unpinned,
        placement: PlacementPreference::PhysicalCores,
        threading: CpuThreading::HelpersAllowed,
        preparation: CpuPreparation::Allowed,
        allowed_cpus: None,
        spin_iterations: Self::SPIN_ITERATIONS,
    };

    /// Default idle polls: roughly 100 to 200 microseconds on current x86 cores.
    pub const SPIN_ITERATIONS: u16 = 20_000;

    /// Same as [`Self::DEFAULT`].
    #[inline]
    pub const fn new() -> Self {
        Self::DEFAULT
    }

    /// Limits the workers one invocation may use, counting the calling thread.
    ///
    /// Zero is not an error and does not disable execution: it clamps to one,
    /// the caller alone, exactly like a one-worker ceiling. Use
    /// [`CpuThreading::CallerOnly`] to forbid library helpers explicitly. The
    /// ceiling is also clamped to the executor's capacity.
    #[inline]
    #[must_use]
    pub const fn with_max_workers(mut self, max_workers: u32) -> Self {
        self.max_workers = Some(max_workers);
        self
    }

    /// Sets how library threads are bound to CPUs.
    #[inline]
    #[must_use]
    pub const fn with_affinity(mut self, affinity: AffinityPolicy) -> Self {
        self.affinity = affinity;
        self
    }

    /// Sets which hardware threads persistent workers prefer.
    #[inline]
    #[must_use]
    pub const fn with_placement(mut self, placement: PlacementPreference) -> Self {
        self.placement = placement;
        self
    }

    /// Sets whether library helper threads may run this client's work.
    #[inline]
    #[must_use]
    pub const fn with_threading(mut self, threading: CpuThreading) -> Self {
        self.threading = threading;
        self
    }

    /// Restricts prepared operand representations for this client; see [`CpuPreparation`].
    #[inline]
    #[must_use]
    pub const fn with_preparation(mut self, preparation: CpuPreparation) -> Self {
        self.preparation = preparation;
        self
    }

    /// Restricts workers to the given logical CPU ids.
    #[must_use]
    pub fn with_allowed_cpus(mut self, cpus: &[u32]) -> Self {
        let mut cpus = cpus.to_vec();
        cpus.sort_unstable();
        cpus.dedup();
        self.allowed_cpus = Some(cpus.into_boxed_slice());
        self
    }

    /// Sets how many times an idle helper polls for new work before it parks, and how many
    /// times a caller polls for its helpers before it parks. `0` parks at once.
    ///
    /// Waking a parked thread costs microseconds, more than many team launches save, so a
    /// helper that has just finished a job keeps polling for the next one for a bounded
    /// time. The default is [`Self::SPIN_ITERATIONS`].
    #[inline]
    #[must_use]
    pub const fn with_spin_iterations(mut self, iterations: u16) -> Self {
        self.spin_iterations = iterations;
        self
    }

    /// Idle polls before a helper, or a caller waiting for helpers, parks.
    #[inline]
    pub const fn spin_iterations(&self) -> u16 {
        self.spin_iterations
    }

    /// Worker ceiling counting the calling thread, when set.
    #[inline]
    pub const fn max_workers(&self) -> Option<u32> {
        self.max_workers
    }

    /// Pinning policy.
    #[inline]
    pub const fn affinity(&self) -> AffinityPolicy {
        self.affinity
    }

    /// Preferred hardware threads for workers.
    #[inline]
    pub const fn placement(&self) -> PlacementPreference {
        self.placement
    }

    /// Whether helpers may run this client's work.
    #[inline]
    pub const fn threading(&self) -> CpuThreading {
        self.threading
    }

    /// Whether prepared operand representations may be planned.
    #[inline]
    pub const fn preparation(&self) -> CpuPreparation {
        self.preparation
    }

    /// Logical CPU ids workers are restricted to, when set.
    #[inline]
    pub fn allowed_cpus(&self) -> Option<&[u32]> {
        self.allowed_cpus.as_deref()
    }
}

impl Default for CpuExecutionOptions {
    #[inline]
    fn default() -> Self {
        Self::DEFAULT
    }
}

impl HardwareSnapshot {
    pub(in crate::runtime) fn from_arc(inner: Arc<HardwareProfile>) -> Self {
        Self { inner }
    }

    pub(in crate::runtime) fn arc(&self) -> Arc<HardwareProfile> {
        Arc::clone(&self.inner)
    }

    /// Borrows the profile this snapshot owns.
    #[inline]
    pub fn profile(&self) -> &HardwareProfile {
        &self.inner
    }
}

impl Deref for HardwareSnapshot {
    type Target = HardwareProfile;

    #[inline]
    fn deref(&self) -> &HardwareProfile {
        &self.inner
    }
}

impl PartialEq for HardwareSnapshot {
    fn eq(&self, other: &Self) -> bool {
        *self.inner == *other.inner
    }
}

impl Eq for HardwareSnapshot {}

impl Hash for HardwareSnapshot {
    fn hash<H: Hasher>(&self, state: &mut H) {
        self.inner.hash(state);
    }
}

impl HardwareProfile {
    /// ISA features of the allowed CPUs.
    #[inline]
    pub const fn cpu_features(&self) -> CpuFeatures {
        self.cpu_features
    }

    /// Whether this process can hard-pin threads.
    #[inline]
    pub const fn pinning(&self) -> PinningSupport {
        self.pinning
    }

    /// Whether the pinning fact was detected or is unknown.
    #[inline]
    pub const fn pinning_provenance(&self) -> FactProvenance {
        self.pinning_provenance
    }

    /// CPU-time quota of the process.
    #[inline]
    pub const fn quota(&self) -> CpuQuota {
        self.quota
    }

    /// Logical CPU ids this process may run on.
    #[inline]
    pub fn allowed_cpus(&self) -> &[u32] {
        &self.allowed_cpus
    }

    /// True when the allowed CPU ids were read, not assumed.
    #[inline]
    pub const fn cpu_ids_known(&self) -> bool {
        self.cpu_ids_known
    }

    /// Number of allowed logical processors.
    #[inline]
    pub const fn logical_processor_count(&self) -> u32 {
        self.logical_count
    }

    /// Number of allowed physical cores, when known.
    #[inline]
    pub const fn physical_core_count(&self) -> Option<u32> {
        self.physical_core_count
    }

    /// Number of allowed SMT siblings, when known.
    #[inline]
    pub const fn smt_count(&self) -> Option<u32> {
        self.smt_count
    }

    /// True when the allowed cores report different CPU capacities.
    #[inline]
    pub const fn heterogeneous(&self) -> bool {
        self.heterogeneous
    }

    /// True when allowed cores include both performance and efficiency classes.
    #[inline]
    pub const fn hybrid_core_classes(&self) -> bool {
        self.hybrid_core_classes
    }

    /// True when every allowed core reports a known P/E class.
    #[inline]
    pub const fn core_classes_known(&self) -> bool {
        self.core_classes_known
    }

    /// Aggregate core class for reporting: unknown if mixed or any unknown.
    #[inline]
    pub fn core_class(&self) -> CoreClass {
        if !self.core_classes_known || self.hybrid_core_classes {
            return CoreClass::Unknown;
        }
        self.cores
            .first()
            .map(|core| core.core_class)
            .unwrap_or(CoreClass::Unknown)
    }

    /// True when the CPU topology was read, not assumed.
    #[inline]
    pub const fn topology_known(&self) -> bool {
        self.topology_known
    }

    /// NUMA node ids of the allowed CPUs.
    #[inline]
    pub fn numa_nodes(&self) -> &[u32] {
        &self.numa_nodes
    }

    /// Cache groups observed for the first allowed CPU.
    #[inline]
    pub fn cache_groups(&self) -> &[CacheGroup] {
        &self.cache_groups
    }

    /// One entry per allowed logical CPU.
    #[inline]
    pub fn cores(&self) -> &[CorePlacement] {
        &self.cores
    }

    /// Counter stamped on each topology refresh; a newer epoch means a newer profile.
    #[inline]
    pub const fn epoch(&self) -> u64 {
        self.epoch
    }

    /// Bounded team-size ladder derived from this profile's allowed cores.
    #[inline]
    pub const fn worker_classes(&self) -> WorkerClasses {
        self.worker_classes
    }

    /// Stable digest of the facts that decide legality and speed. Equal across a
    /// topology refresh that finds the same machine; differs across machines.
    #[inline]
    pub const fn fingerprint(&self) -> HardwareFingerprint {
        self.fingerprint
    }

    /// Worker ceiling from quota, or the portable estimate when quota is unknown.
    #[inline]
    pub(in crate::runtime) fn worker_limit(&self) -> Option<u32> {
        self.quota.worker_limit().or(self.fallback_worker_limit)
    }

    /// Worker count for `preference`, capped by the detected capacity, at least one.
    #[inline]
    pub fn preferred_workers(&self, preference: PlacementPreference) -> u32 {
        let topology = match preference {
            PlacementPreference::PhysicalCores => self
                .physical_core_count
                .unwrap_or(self.logical_count)
                .max(1),
            PlacementPreference::Smt | PlacementPreference::Logical => self.logical_count.max(1),
        };

        match self.worker_limit() {
            Some(limit) => topology.min(limit).max(1),
            None => topology,
        }
    }
}

const fn assert_copy_hash<T: Copy + Eq + Hash + core::fmt::Debug>() {}
const fn assert_send_sync<T: Send + Sync>() {}
const _: () = assert_send_sync::<HardwareSnapshot>();
const _: () = assert_copy_hash::<AffinityPolicy>();
const _: () = assert_copy_hash::<CpuThreading>();
const _: () = assert_copy_hash::<CpuPreparation>();
const _: () = assert_copy_hash::<PlacementPreference>();
const _: () = assert_copy_hash::<PlacementClass>();
const _: () = assert_copy_hash::<PinningSupport>();
const _: () = assert_copy_hash::<FactProvenance>();
const _: () = assert_copy_hash::<CpuQuota>();
const _: () = assert_copy_hash::<CoreClass>();
const _: () = assert_copy_hash::<CorePlacement>();
const _: () = assert_copy_hash::<CacheGroup>();
