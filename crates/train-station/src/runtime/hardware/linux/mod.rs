//! Linux affinity, cgroup quota, and sysfs topology. Detection never changes affinity.

#[cfg(target_arch = "x86")]
use std::arch::x86::{__cpuid, __cpuid_count};
#[cfg(target_arch = "x86_64")]
use std::arch::x86_64::{__cpuid, __cpuid_count};
use std::fs;
use std::thread;

use super::detect::core_class_summary;
use crate::ops::shared::simd::CpuFeatures;
use crate::runtime::hardware::{
    CacheGroup, CoreClass, CorePlacement, DetectedHardware, FactProvenance, HardwareProfile,
    PinningSupport,
};
use quota::read_quota;
use sysfs::{read_cache_size, read_list, read_numa, read_u32};

const WORD_BITS: usize = u64::BITS as usize;
const EINVAL: i32 = 22;
const MAX_CPU_PROBE: usize = 262_144;

unsafe extern "C" {
    fn sched_getaffinity(pid: i32, cpusetsize: usize, mask: *mut u8) -> i32;
    fn sched_setaffinity(pid: i32, cpusetsize: usize, mask: *const u8) -> i32;
    fn pthread_self() -> usize;
    fn pthread_setaffinity_np(thread: usize, cpusetsize: usize, cpuset: *const u8) -> i32;
    fn pthread_getaffinity_np(thread: usize, cpusetsize: usize, cpuset: *mut u8) -> i32;
    fn __errno_location() -> *mut i32;
}

pub(super) struct CpuSet {
    bytes: Box<[u8]>,
}

impl CpuSet {
    fn with_cpu_capacity(cpu_count: usize) -> Self {
        let words = cpu_count.div_ceil(WORD_BITS).max(1);
        Self {
            bytes: vec![0u8; words * (WORD_BITS / 8)].into_boxed_slice(),
        }
    }

    fn from_cpus(cpus: &[u32]) -> Option<Self> {
        let maximum = cpus.iter().copied().max()? as usize;

        if maximum >= MAX_CPU_PROBE {
            return None;
        }

        let mut set = Self::with_cpu_capacity(maximum + 1);
        for &cpu in cpus {
            set.set_cpu(cpu);
        }

        Some(set)
    }

    #[inline]
    fn size(&self) -> usize {
        self.bytes.len()
    }

    #[inline]
    fn cpu_capacity(&self) -> usize {
        self.bytes.len() * 8
    }

    fn set_cpu(&mut self, cpu: u32) {
        let bit = cpu as usize;
        self.bytes[bit / 8] |= 1 << (bit % 8);
    }

    fn contains(&self, cpu: u32) -> bool {
        let bit = cpu as usize;
        let byte = bit / 8;
        byte < self.bytes.len() && self.bytes[byte] & (1 << (bit % 8)) != 0
    }

    fn same_cpus(&self, other: &Self) -> bool {
        let common = self.size().min(other.size());
        self.bytes[..common] == other.bytes[..common]
            && self.bytes[common..].iter().all(|&byte| byte == 0)
            && other.bytes[common..].iter().all(|&byte| byte == 0)
    }

    fn cpus(&self) -> Vec<u32> {
        let mut out = Vec::new();

        for cpu in 0..self.cpu_capacity() as u32 {
            if self.contains(cpu) {
                out.push(cpu);
            }
        }

        out
    }
}

pub(super) fn online_cpu_count() -> usize {
    let list = read_list("/sys/devices/system/cpu/online");
    if list.is_empty() {
        thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(1)
            .max(1)
    } else {
        list.len().max(1)
    }
}

pub(super) fn thread_affinity_cpus() -> Option<Box<[u32]>> {
    let set = read_affinity_with(get_current_affinity)?;
    let cpus = set.cpus();
    if cpus.is_empty() {
        None
    } else {
        Some(cpus.into_boxed_slice())
    }
}

pub(super) fn pin_thread(thread: usize, cpu: u32) -> Result<bool, ()> {
    set_affinity_with(
        &[cpu],
        // SAFETY: the mask outlives the syscall; the caller keeps `thread` live.
        |set| unsafe { pthread_setaffinity_np(thread, set.size(), set.bytes.as_ptr()) == 0 },
        // SAFETY: the writable mask outlives the syscall; every retry addresses `thread`.
        |set| unsafe { pthread_getaffinity_np(thread, set.size(), set.bytes.as_mut_ptr()) },
    )
}

pub(super) fn set_thread_affinity(cpus: &[u32]) -> Result<bool, ()> {
    set_affinity_with(
        cpus,
        // SAFETY: the mask outlives the syscall; both calls address the calling thread.
        |set| unsafe {
            pthread_setaffinity_np(pthread_self(), set.size(), set.bytes.as_ptr()) == 0
                || sched_setaffinity(0, set.size(), set.bytes.as_ptr()) == 0
        },
        get_current_affinity,
    )
}

#[cfg(feature = "parallel")]
pub(super) fn current_pthread() -> usize {
    // SAFETY: pthread_self is the calling thread's handle.
    unsafe { pthread_self() }
}

pub(super) fn detect() -> HardwareProfile {
    let (cpus, ids_known) =
        match read_affinity_with(|set| get_affinity(std::process::id() as i32, set)) {
            Some(set) => {
                let cpus = set.cpus();
                if cpus.is_empty() {
                    portable_ids()
                } else {
                    (cpus.into_boxed_slice(), true)
                }
            }
            None => portable_ids(),
        };

    let logical = cpus.len().max(1) as u32;
    let quota = read_quota();
    let (cores, physical, smt, hetero, topology_known) = read_topology(&cpus);
    let (hybrid, classes_known) = core_class_summary(&cores);
    let (cache_groups, numa_nodes) = read_locality(&cpus);

    let mut profile = HardwareProfile::from_detected(DetectedHardware {
        cpu_features: CpuFeatures::detect(),
        pinning: PinningSupport::HardAffinity,
        pinning_provenance: FactProvenance::Detected,
        quota,
        allowed_cpus: cpus,
        cpu_ids_known: ids_known,
        logical_count: logical,
        physical_core_count: physical,
        smt_count: smt,
        heterogeneous: hetero,
        topology_known,
        numa_nodes,
        cache_groups,
        cores,
        hybrid_core_classes: hybrid,
        core_classes_known: classes_known,
        epoch: 0,
    });

    if quota.provenance() == FactProvenance::Unknown {
        let available = thread::available_parallelism()
            .ok()
            .map(|count| count.get().min(u32::MAX as usize) as u32);
        let caller_count = thread_affinity_cpus().map(|cpus| cpus.len() as u32);

        profile.fallback_worker_limit = fallback_worker_limit(available, caller_count, logical);
        profile.refresh_derived();
    }

    profile
}

fn fallback_worker_limit(
    available: Option<u32>,
    caller_count: Option<u32>,
    process_count: u32,
) -> Option<u32> {
    let available = available?;
    let caller_count = caller_count?;
    // std also reads the caller's affinity. A saturated narrower mask cannot prove a quota.
    (caller_count >= process_count || available < caller_count).then_some(available)
}

#[cfg(feature = "parallel")]
pub(crate) fn pin_current_thread(cpu: u32) -> Result<bool, ()> {
    set_thread_affinity(&[cpu])
}

fn set_affinity_with(
    cpus: &[u32],
    setter: impl FnOnce(&CpuSet) -> bool,
    getter: impl FnMut(&mut CpuSet) -> i32,
) -> Result<bool, ()> {
    let requested = CpuSet::from_cpus(cpus).ok_or(())?;

    if !setter(&requested) {
        return Err(());
    }

    let effective = read_affinity_with(getter).ok_or(())?;
    Ok(requested.same_cpus(&effective))
}

fn get_current_affinity(set: &mut CpuSet) -> i32 {
    get_affinity(0, set)
}

fn get_affinity(thread: i32, set: &mut CpuSet) -> i32 {
    // SAFETY: the writable mask outlives the syscall; the OS validates the thread id.
    let result = unsafe { sched_getaffinity(thread, set.size(), set.bytes.as_mut_ptr()) };

    if result == 0 {
        0
    } else {
        // SAFETY: errno is thread-local and read immediately after the failed syscall.
        unsafe { *__errno_location() }
    }
}

fn read_affinity_with(mut getter: impl FnMut(&mut CpuSet) -> i32) -> Option<CpuSet> {
    let mut cpu_capacity = WORD_BITS;

    while cpu_capacity <= MAX_CPU_PROBE {
        let mut set = CpuSet::with_cpu_capacity(cpu_capacity);
        let error = getter(&mut set);

        if error == 0 {
            return Some(set);
        }
        // pthread getters return the error number directly; sched callers normalize errno.
        if error != EINVAL {
            return None;
        }
        cpu_capacity *= 4;
    }

    None
}

fn portable_ids() -> (Box<[u32]>, bool) {
    let n = thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(1) as u32;
    ((0..n).collect(), false)
}

fn read_topology(cpus: &[u32]) -> (Box<[CorePlacement]>, Option<u32>, Option<u32>, bool, bool) {
    if cpus.is_empty() {
        return (Box::new([]), None, None, false, false);
    }

    // WSL and missing hybrid PMU lists leave classes unknown.
    let class_map = read_core_classes();
    let fallback_class = cpuid_core_class();
    let mut cores = Vec::with_capacity(cpus.len());
    let mut known = true;
    let mut physical_ids = Vec::new();
    let mut smt = 0u32;
    let mut capacities = Vec::new();

    for &logical in cpus {
        let core = read_u32(&format!(
            "/sys/devices/system/cpu/cpu{logical}/topology/core_id"
        ));
        let package = read_u32(&format!(
            "/sys/devices/system/cpu/cpu{logical}/topology/physical_package_id"
        ));
        let siblings = read_list(&format!(
            "/sys/devices/system/cpu/cpu{logical}/topology/thread_siblings_list"
        ));
        let numa = read_numa(logical);

        if core.is_none() && package.is_none() && siblings.is_empty() {
            known = false;
        }

        let smt_sibling = siblings.iter().any(|&other| other < logical);
        if smt_sibling {
            smt += 1;
        } else if let Some(core_id) = core {
            let key = (package.unwrap_or(0), core_id);
            if !physical_ids.contains(&key) {
                physical_ids.push(key);
            }
        }

        if let Some(capacity) = read_u32(&format!(
            "/sys/devices/system/cpu/cpu{logical}/cpu_capacity"
        )) && !capacities.contains(&capacity)
        {
            capacities.push(capacity);
        }

        let core_class = if is_wsl() {
            CoreClass::Unknown
        } else if let Some((ref perf, ref eff)) = class_map {
            if perf.contains(&logical) {
                CoreClass::Performance
            } else if eff.contains(&logical) {
                CoreClass::Efficiency
            } else {
                fallback_class
            }
        } else {
            fallback_class
        };

        cores.push(CorePlacement {
            logical,
            physical: core,
            package,
            numa,
            smt_sibling,
            core_class,
        });
    }

    let physical = if known && !physical_ids.is_empty() {
        Some(physical_ids.len() as u32)
    } else {
        None
    };
    let smt = if known { Some(smt) } else { None };

    (
        cores.into_boxed_slice(),
        physical,
        smt,
        capacities.len() > 1,
        known,
    )
}

/// Linux hybrid PMU lists. Absent under WSL → `None` (all classes unknown).
fn read_core_classes() -> Option<(Vec<u32>, Vec<u32>)> {
    if is_wsl() {
        return None;
    }

    let core = read_list("/sys/devices/cpu_core/cpus");
    let atom = read_list("/sys/devices/cpu_atom/cpus");

    if core.is_empty() && atom.is_empty() {
        return None;
    }

    Some((core, atom))
}

fn is_wsl() -> bool {
    fs::read_to_string("/proc/version")
        .map(|text| text.to_ascii_lowercase().contains("microsoft"))
        .unwrap_or(false)
}

/// A calling-CPU class can describe every CPU only on a non-hybrid processor.
fn cpuid_core_class() -> CoreClass {
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    {
        let max = __cpuid(0).eax;
        if max < 0x1A {
            return CoreClass::Unknown;
        }

        let hybrid = __cpuid_count(7, 0).edx & (1 << 15) != 0;
        uniform_core_class(hybrid, __cpuid(0x1A).eax)
    }

    #[cfg(not(any(target_arch = "x86", target_arch = "x86_64")))]
    {
        CoreClass::Unknown
    }
}

#[cfg(any(test, target_arch = "x86", target_arch = "x86_64"))]
fn uniform_core_class(hybrid: bool, native_model: u32) -> CoreClass {
    if hybrid {
        return CoreClass::Unknown;
    }
    // Leaf 0x1A EAX bits 31:24: 0x40 = Core, 0x20 = Atom (Intel SDM Vol. 2).
    match native_model >> 24 {
        0x40 => CoreClass::Performance,
        0x20 => CoreClass::Efficiency,
        _ => CoreClass::Unknown,
    }
}

fn read_locality(cpus: &[u32]) -> (Box<[CacheGroup]>, Box<[u32]>) {
    let mut groups = Vec::new();

    if let Some(&cpu) = cpus.first() {
        for index in 0..8 {
            let base = format!("/sys/devices/system/cpu/cpu{cpu}/cache/index{index}");
            let Some(level) = read_u32(&format!("{base}/level")) else {
                continue;
            };
            // Tile budgets size data; an instruction cache holds none of it.
            if fs::read_to_string(format!("{base}/type"))
                .is_ok_and(|kind| kind.trim() == "Instruction")
            {
                continue;
            }

            let size = read_cache_size(&format!("{base}/size"));
            let shared = read_list(&format!("{base}/shared_cpu_list"));
            groups.push(CacheGroup::new(level as u8, size, shared.len() as u32));
        }
    }

    let mut nodes = Vec::new();
    if let Ok(entries) = fs::read_dir("/sys/devices/system/node") {
        for entry in entries.flatten() {
            let name = entry.file_name();
            let Some(id) = name.to_str().and_then(|n| n.strip_prefix("node")) else {
                continue;
            };

            if let Ok(node) = id.parse() {
                let list = read_list(&format!("/sys/devices/system/node/node{node}/cpulist"));
                if list.iter().any(|cpu| cpus.contains(cpu)) {
                    nodes.push(node);
                }
            }
        }
    }
    nodes.sort_unstable();

    (groups.into_boxed_slice(), nodes.into_boxed_slice())
}

fn parse_cpu_list(text: &str) -> Vec<u32> {
    let mut out = Vec::new();

    if text.is_empty() {
        return out;
    }

    for part in text.split(',') {
        if let Some((start, end)) = part.split_once('-') {
            let Ok(start) = start.parse::<u32>() else {
                continue;
            };
            let Ok(end) = end.parse::<u32>() else {
                continue;
            };
            for cpu in start..=end {
                out.push(cpu);
            }
        } else if let Ok(cpu) = part.parse() {
            out.push(cpu);
        }
    }

    out
}

mod quota;
mod sysfs;

#[cfg(test)]
mod tests;
