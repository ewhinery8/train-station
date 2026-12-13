//! Platform detection, CPU subset restriction, and worker pinning.

#[cfg(not(target_os = "linux"))]
use std::thread;

#[cfg(target_os = "linux")]
use super::linux;
#[cfg(target_os = "linux")]
use super::linux::detect as detect_platform;
use crate::error::{ErrorKind, TensorError};
#[cfg(not(target_os = "linux"))]
use crate::ops::shared::simd::CpuFeatures;
use crate::runtime::hardware::{
    ClassTopology, CoreClass, CorePlacement, DetectedHardware, HardwareProfile, WorkerClasses,
};
#[cfg(not(target_os = "linux"))]
use crate::runtime::hardware::{CpuQuota, FactProvenance, PinningSupport};
use crate::runtime::tuning::HardwareFingerprint;

#[cfg(not(target_os = "linux"))]
fn detect_platform() -> HardwareProfile {
    detect_portable()
}

impl HardwareProfile {
    /// Detects the hardware profile of the process from the operating system.
    ///
    /// Executors reuse a cached process profile;
    /// [`CpuExecutor::refresh_topology`](crate::runtime::CpuExecutor::refresh_topology) replaces
    /// that cache.
    pub fn detect() -> Self {
        detect_platform()
    }

    pub(in crate::runtime) fn slot_ceiling() -> usize {
        #[cfg(target_os = "linux")]
        {
            linux::online_cpu_count().clamp(1, 256)
        }

        #[cfg(not(target_os = "linux"))]
        {
            thread::available_parallelism()
                .map(|n| n.get())
                .unwrap_or(1)
                .clamp(1, 256)
        }
    }

    #[cfg(test)]
    pub(in crate::runtime) fn thread_affinity_cpus() -> Box<[u32]> {
        Self::current_thread_affinity_cpus().unwrap_or_default()
    }

    /// Logical CPU ids the operating system allows the calling thread to run on.
    ///
    /// Returns `None` when the platform cannot report an exact mask.
    pub fn current_thread_affinity_cpus() -> Option<Box<[u32]>> {
        #[cfg(target_os = "linux")]
        {
            linux::thread_affinity_cpus()
        }

        #[cfg(not(target_os = "linux"))]
        {
            None
        }
    }

    /// Sets the calling thread's CPU mask to exactly `cpus` and verifies it.
    ///
    /// Order and repeated ids do not matter. An empty or unrepresentable mask (Linux ids are
    /// limited to below 262,144) is rejected before affinity changes. Returns `false` if
    /// setting or reading back the mask fails, or if OS policy narrows the set; affinity may
    /// then already have changed. Callers should restore the mask previously returned by
    /// [`Self::current_thread_affinity_cpus`], even after a failure.
    pub fn set_current_thread_affinity(cpus: &[u32]) -> bool {
        #[cfg(target_os = "linux")]
        {
            matches!(linux::set_thread_affinity(cpus), Ok(true))
        }

        #[cfg(not(target_os = "linux"))]
        {
            let _ = cpus;
            false
        }
    }

    pub(super) fn from_detected(detected: DetectedHardware) -> Self {
        let mut profile = Self {
            cpu_features: detected.cpu_features,
            pinning: detected.pinning,
            pinning_provenance: detected.pinning_provenance,
            quota: detected.quota,
            fallback_worker_limit: None,
            allowed_cpus: detected.allowed_cpus,
            cpu_ids_known: detected.cpu_ids_known,
            logical_count: detected.logical_count,
            physical_core_count: detected.physical_core_count,
            smt_count: detected.smt_count,
            heterogeneous: detected.heterogeneous,
            topology_known: detected.topology_known,
            numa_nodes: detected.numa_nodes,
            cache_groups: detected.cache_groups,
            cores: detected.cores,
            hybrid_core_classes: detected.hybrid_core_classes,
            core_classes_known: detected.core_classes_known,
            worker_classes: WorkerClasses::SEED,
            fingerprint: HardwareFingerprint::from_digest(0),
            epoch: detected.epoch,
        };

        profile.refresh_derived();
        profile
    }

    /// Recomputes the facts derived from the topology: worker classes and fingerprint.
    pub(super) fn refresh_derived(&mut self) {
        let threads = match self.physical_core_count {
            Some(physical) if physical > 0 => (self.logical_count / physical).max(1),
            _ => 1,
        };

        let domains: Vec<u32> = self
            .cache_groups
            .iter()
            .filter(|group| group.level() >= 2 && group.shared_cpu_count() != 0)
            .map(|group| (group.shared_cpu_count() / threads).max(1))
            .collect();

        let performance = self.hybrid_core_classes.then(|| {
            self.cores
                .iter()
                .filter(|core| core.core_class() == CoreClass::Performance && !core.smt_sibling())
                .count() as u32
        });

        self.worker_classes = WorkerClasses::derive(ClassTopology {
            logical: self.logical_count,
            physical: self.physical_core_count,
            domains: &domains,
            performance,
            quota: self.worker_limit(),
        });

        self.fingerprint = HardwareFingerprint::of(self);
    }

    pub(in crate::runtime) fn restrict(&self, cpus: &[u32]) -> Result<Self, TensorError> {
        if cpus.is_empty() {
            return Err(TensorError::new(
                ErrorKind::Catalog,
                "cpu subset must be nonempty",
            ));
        }
        if !self.cpu_ids_known() {
            return Err(TensorError::new(
                ErrorKind::Catalog,
                "cpu subset requires known allowed CPU ids",
            ));
        }

        let mut allowed: Vec<u32> = cpus
            .iter()
            .copied()
            .filter(|cpu| self.allowed_cpus().contains(cpu))
            .collect();
        allowed.sort_unstable();
        allowed.dedup();

        if allowed.is_empty() {
            return Err(TensorError::new(
                ErrorKind::Catalog,
                "cpu subset is disjoint from the process affinity mask",
            ));
        }

        let cores: Vec<_> = self
            .cores()
            .iter()
            .copied()
            .filter(|core| allowed.contains(&core.logical()))
            .collect();

        let mut next = self.clone();
        next.set_restricted(allowed, cores);
        Ok(next)
    }

    #[must_use]
    pub(in crate::runtime) fn with_epoch(mut self, epoch: u64) -> Self {
        self.set_epoch(epoch);
        self
    }

    /// Formats the allowed CPU ids as compact ranges such as `0-3,8`, or `unknown` when the ids are
    /// not known.
    pub fn diagnostic_cpus(&self) -> String {
        if !self.cpu_ids_known() || self.allowed_cpus().is_empty() {
            return "unknown".to_string();
        }
        compact_cpus(self.allowed_cpus())
    }
}

impl HardwareProfile {
    fn set_restricted(&mut self, allowed: Vec<u32>, cores: Vec<CorePlacement>) {
        self.logical_count = allowed.len() as u32;
        self.physical_core_count = physical_count(&cores);
        self.smt_count = Some(cores.iter().filter(|core| core.smt_sibling()).count() as u32);
        self.allowed_cpus = allowed.into_boxed_slice();

        let (hybrid, known) = core_class_summary(&cores);
        self.hybrid_core_classes = hybrid;
        self.core_classes_known = known;
        self.cores = cores.into_boxed_slice();

        self.refresh_derived();
    }

    fn set_epoch(&mut self, epoch: u64) {
        self.epoch = epoch;
    }
}

#[cfg(target_os = "linux")]
impl HardwareProfile {
    #[cfg(feature = "parallel")]
    pub(in crate::runtime) fn pin_current_thread(cpu: u32) -> Result<bool, ()> {
        linux::pin_current_thread(cpu)
    }

    pub(in crate::runtime) fn pin_thread(thread: usize, cpu: u32) -> Result<bool, ()> {
        linux::pin_thread(thread, cpu)
    }

    #[cfg(feature = "parallel")]
    pub(in crate::runtime) fn current_pthread() -> usize {
        linux::current_pthread()
    }

    #[cfg(test)]
    pub(in crate::runtime) fn set_thread_affinity(cpus: &[u32]) -> bool {
        matches!(linux::set_thread_affinity(cpus), Ok(true))
    }
}

#[cfg(not(target_os = "linux"))]
impl HardwareProfile {
    #[cfg(feature = "parallel")]
    pub(in crate::runtime) fn pin_current_thread(_cpu: u32) -> Result<bool, ()> {
        Err(())
    }

    pub(in crate::runtime) fn pin_thread(_thread: usize, _cpu: u32) -> Result<bool, ()> {
        Err(())
    }

    #[cfg(feature = "parallel")]
    pub(in crate::runtime) fn current_pthread() -> usize {
        0
    }

    #[cfg(test)]
    pub(in crate::runtime) fn set_thread_affinity(_cpus: &[u32]) -> bool {
        false
    }
}

#[cfg(not(target_os = "linux"))]
fn detect_portable() -> HardwareProfile {
    let logical = thread::available_parallelism()
        .map(|n| n.get() as u32)
        .unwrap_or(1)
        .max(1);

    HardwareProfile::from_detected(DetectedHardware {
        cpu_features: CpuFeatures::detect(),
        pinning: PinningSupport::Unsupported,
        pinning_provenance: FactProvenance::Unsupported,
        quota: CpuQuota::unknown(),
        allowed_cpus: Box::new([]),
        cpu_ids_known: false,
        logical_count: logical,
        physical_core_count: None,
        smt_count: None,
        heterogeneous: false,
        topology_known: false,
        numa_nodes: Box::new([]),
        cache_groups: Box::new([]),
        cores: Box::new([]),
        hybrid_core_classes: false,
        core_classes_known: false,
        epoch: 0,
    })
}

fn physical_count(cores: &[CorePlacement]) -> Option<u32> {
    let mut ids = Vec::new();

    for core in cores {
        if core.smt_sibling() {
            continue;
        }

        let physical = core.physical()?;
        let key = (core.package().unwrap_or(0), physical);
        if !ids.contains(&key) {
            ids.push(key);
        }
    }

    Some(ids.len() as u32)
}

pub(super) fn core_class_summary(cores: &[CorePlacement]) -> (bool, bool) {
    if cores.is_empty() {
        return (false, false);
    }

    let mut saw_perf = false;
    let mut saw_eff = false;
    let mut known = true;

    for core in cores {
        match core.core_class() {
            CoreClass::Performance => saw_perf = true,
            CoreClass::Efficiency => saw_eff = true,
            CoreClass::Unknown => known = false,
        }
    }

    (saw_perf && saw_eff, known)
}

fn compact_cpus(cpus: &[u32]) -> String {
    let mut out = String::new();
    let mut index = 0;

    while index < cpus.len() {
        let start = cpus[index];
        let mut end = start;

        while index + 1 < cpus.len() && cpus[index + 1] == end + 1 {
            index += 1;
            end = cpus[index];
        }

        if !out.is_empty() {
            out.push(',');
        }

        if start == end {
            out.push_str(&start.to_string());
        } else {
            out.push_str(&format!("{start}-{end}"));
        }

        index += 1;
    }

    out
}
