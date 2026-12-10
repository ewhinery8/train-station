//! Worker-class derivation over synthetic topologies, and the profile digests.

use super::{
    CacheGroup, ClassTopology, CoreClass, CorePlacement, CpuQuota, DetectedHardware,
    FactProvenance, HardwareProfile, PinningSupport, WorkerClasses,
};
use crate::ops::shared::simd::CpuFeatures;

pub(in crate::runtime) fn sparse_profile(cpus: &[u32]) -> HardwareProfile {
    HardwareProfile::from_detected(DetectedHardware {
        cpu_features: CpuFeatures::NONE,
        pinning: PinningSupport::HardAffinity,
        pinning_provenance: FactProvenance::Detected,
        quota: CpuQuota::unknown(),
        allowed_cpus: Box::from(cpus),
        cpu_ids_known: true,
        logical_count: cpus.len() as u32,
        physical_core_count: Some(cpus.len() as u32),
        smt_count: Some(0),
        heterogeneous: false,
        topology_known: true,
        numa_nodes: Box::from([0]),
        cache_groups: Box::new([]),
        cores: cpus
            .iter()
            .map(|&cpu| CorePlacement {
                logical: cpu,
                physical: Some(cpu),
                package: Some(0),
                numa: Some(0),
                smt_sibling: false,
                core_class: CoreClass::Unknown,
            })
            .collect(),
        hybrid_core_classes: false,
        core_classes_known: false,
        epoch: 0,
    })
}

/// One machine shape. Performance cores carry `threads` hardware threads, efficiency
/// cores one. The last-level cache is shared by `llc_logical` processors per socket.
struct Machine {
    sockets: u32,
    cores_per_socket: u32,
    threads: u32,
    efficiency: u32,
    llc_logical: u32,
    quota: CpuQuota,
}

impl Machine {
    const fn new(sockets: u32, cores_per_socket: u32, threads: u32) -> Self {
        Self {
            sockets,
            cores_per_socket,
            threads,
            efficiency: 0,
            llc_logical: cores_per_socket * threads,
            quota: CpuQuota::unknown(),
        }
    }

    fn cores(&self) -> Vec<CorePlacement> {
        let class = if self.efficiency > 0 {
            CoreClass::Performance
        } else {
            CoreClass::Unknown
        };

        let mut cores = Vec::new();
        for socket in 0..self.sockets {
            for core in 0..self.cores_per_socket {
                for thread in 0..self.threads {
                    cores.push(placement(
                        cores.len() as u32,
                        (socket, socket * self.cores_per_socket + core),
                        (thread > 0, class),
                    ));
                }
            }
        }

        let base = self.sockets * self.cores_per_socket;
        for core in 0..self.efficiency {
            cores.push(placement(
                cores.len() as u32,
                (0, base + core),
                (false, CoreClass::Efficiency),
            ));
        }

        cores
    }

    fn profile(&self) -> HardwareProfile {
        let cores = self.cores();
        let (hybrid, known) = super::detect::core_class_summary(&cores);
        let siblings = cores.iter().filter(|core| core.smt_sibling()).count() as u32;

        HardwareProfile::from_detected(DetectedHardware {
            cpu_features: CpuFeatures::ALL,
            pinning: PinningSupport::HardAffinity,
            pinning_provenance: FactProvenance::Detected,
            quota: self.quota,
            allowed_cpus: (0..cores.len() as u32).collect(),
            cpu_ids_known: true,
            logical_count: cores.len() as u32,
            physical_core_count: Some(cores.len() as u32 - siblings),
            smt_count: Some(siblings),
            heterogeneous: hybrid,
            topology_known: true,
            numa_nodes: (0..self.sockets).collect(),
            cache_groups: Box::new([
                CacheGroup::new(1, Some(32 << 10), self.threads),
                CacheGroup::new(2, Some(1 << 20), self.threads),
                CacheGroup::new(3, Some(32 << 20), self.llc_logical),
            ]),
            cores: cores.into_boxed_slice(),
            hybrid_core_classes: hybrid,
            core_classes_known: known,
            epoch: 0,
        })
    }
}

fn placement(logical: u32, place: (u32, u32), kind: (bool, CoreClass)) -> CorePlacement {
    CorePlacement {
        logical,
        physical: Some(place.1),
        package: Some(place.0),
        numa: Some(place.0),
        smt_sibling: kind.0,
        core_class: kind.1,
    }
}

fn classes(machine: &Machine) -> Vec<u32> {
    machine.profile().worker_classes().counts().collect()
}

#[test]
fn smt_machine_reaches_its_physical_and_logical_counts() {
    assert_eq!(classes(&Machine::new(1, 8, 2)), [1, 2, 4, 8, 16]);
    assert_eq!(classes(&Machine::new(1, 12, 2)), [1, 2, 4, 8, 12, 24]);
}

#[test]
fn hybrid_machine_adds_the_performance_core_count() {
    let mut machine = Machine::new(1, 8, 2);
    machine.efficiency = 8;
    machine.llc_logical = 24;

    // 24 logical, 16 physical, 8 performance cores.
    assert_eq!(classes(&machine), [1, 2, 4, 8, 16, 24]);
}

#[test]
fn two_socket_machine_includes_the_cache_domain_size() {
    let machine = Machine::new(2, 16, 2);
    assert_eq!(classes(&machine), [1, 2, 4, 8, 16, 32, 64]);

    let domain = Machine {
        llc_logical: 24,
        ..Machine::new(2, 12, 2)
    };
    // Domain: 24 logical / 2 threads per core = 12 cores, beside physical 24, logical 48.
    assert_eq!(classes(&domain), [1, 2, 4, 8, 12, 16, 24, 48]);
}

#[test]
fn quota_bounds_every_class() {
    let mut machine = Machine::new(1, 12, 2);
    machine.quota = CpuQuota::limited(300_000, Some(100_000));
    assert_eq!(classes(&machine), [1, 2, 3]);

    machine.quota = CpuQuota::limited(100_000, Some(100_000));
    assert_eq!(classes(&machine), [1]);
}

#[test]
fn unknown_topology_stays_within_the_logical_count() {
    let unknown = WorkerClasses::derive(ClassTopology {
        logical: 6,
        physical: None,
        domains: &[],
        performance: None,
        quota: None,
    });
    assert_eq!(unknown.counts().collect::<Vec<_>>(), [1, 2, 4, 6]);

    let single = WorkerClasses::derive(ClassTopology {
        logical: 1,
        physical: None,
        domains: &[],
        performance: None,
        quota: None,
    });
    assert_eq!(single.counts().collect::<Vec<_>>(), [1]);
    assert!(!single.is_empty());
}

#[test]
fn huge_machines_keep_eight_ascending_classes_deterministically() {
    let topology = ClassTopology {
        logical: 256,
        physical: Some(128),
        domains: &[64],
        performance: None,
        quota: None,
    };

    let first = WorkerClasses::derive(topology);
    assert_eq!(first, WorkerClasses::derive(topology));

    let counts: Vec<u32> = first.counts().collect();
    assert_eq!(counts, [1, 2, 4, 16, 32, 64, 128, 256]);

    assert_eq!(first.len(), super::MAX_WORKER_CLASSES);
    assert_eq!(first.largest(), 256);
    assert!(first.contains(64) && !first.contains(8));
}

#[test]
fn the_seed_ladder_and_default_are_one_two_four() {
    assert_eq!(WorkerClasses::default(), WorkerClasses::SEED);
    assert_eq!(WorkerClasses::SEED.as_slice(), [1, 2, 4]);
}

#[test]
fn a_detected_profile_has_a_bounded_ascending_ladder() {
    let profile = HardwareProfile::detect();
    let classes = profile.worker_classes();

    assert!(classes.len() <= super::MAX_WORKER_CLASSES);
    assert!(classes.as_slice().windows(2).all(|pair| pair[0] < pair[1]));
    assert!(classes.largest() <= profile.logical_processor_count().max(1));
    assert_eq!(classes.as_slice()[0], 1);
}

#[test]
fn restricting_a_profile_rederives_classes_and_fingerprint() {
    let wide = Machine::new(1, 8, 2).profile();
    let narrow = wide.restrict(&[0, 1, 2, 3]).expect("subset");

    assert_eq!(narrow.worker_classes().largest(), 4);
    assert_ne!(narrow.fingerprint(), wide.fingerprint());
}

#[test]
fn fallback_worker_limits_separate_hardware_fingerprints() {
    let mut profile = sparse_profile(&[3, 7, 11, 15]);
    let original = profile.fingerprint();

    profile.fallback_worker_limit = Some(2);
    profile.refresh_derived();
    let limited = profile.fingerprint();
    assert_ne!(limited, original);

    profile.fallback_worker_limit = Some(3);
    profile.refresh_derived();
    assert_ne!(profile.fingerprint(), limited);
    assert_eq!(profile.quota().provenance(), FactProvenance::Unknown);
}

#[test]
fn fingerprints_survive_an_epoch_bump_and_separate_machines() {
    let machine = Machine::new(1, 8, 2).profile();

    assert_eq!(
        machine.clone().with_epoch(41).fingerprint(),
        machine.fingerprint()
    );
    assert_eq!(machine.clone().with_epoch(41).epoch(), 41);

    let others = [
        Machine::new(1, 8, 1).profile(),
        Machine::new(1, 16, 1).profile(),
        Machine::new(2, 8, 2).profile(),
        Machine {
            llc_logical: 8,
            ..Machine::new(1, 8, 2)
        }
        .profile(),
        Machine {
            quota: CpuQuota::limited(200_000, Some(100_000)),
            ..Machine::new(1, 8, 2)
        }
        .profile(),
    ];

    for other in &others {
        assert_ne!(other.fingerprint(), machine.fingerprint());
    }

    let mut features = machine.clone();
    features.cpu_features = CpuFeatures::NONE;
    features.refresh_derived();
    assert_ne!(features.fingerprint(), machine.fingerprint());

    let digest = machine.fingerprint().digest();
    assert_eq!(
        crate::runtime::HardwareFingerprint::from_digest(digest),
        machine.fingerprint()
    );
    assert_eq!(machine.fingerprint().to_string().len(), 16);
}

/// What a platform without affinity, quota or topology discovery reports (non-Linux
/// `detect_portable`): only a logical count and the compiled-in ISA facts.
fn undiscovered(logical: u32) -> HardwareProfile {
    HardwareProfile::from_detected(DetectedHardware {
        cpu_features: CpuFeatures::NONE,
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

#[test]
fn undiscovered_facts_stay_unknown_and_never_limit_the_default_budget() {
    use crate::runtime::PlacementPreference;

    let profile = undiscovered(6);
    assert_eq!(profile.quota().provenance(), FactProvenance::Unknown);
    assert_eq!(profile.quota().worker_limit(), None);
    assert!(!profile.cpu_ids_known());
    assert_eq!(profile.pinning(), PinningSupport::Unsupported);

    // Unknown physical count falls back to the logical count for every preference.
    for preference in [
        PlacementPreference::PhysicalCores,
        PlacementPreference::Smt,
        PlacementPreference::Logical,
    ] {
        assert_eq!(profile.preferred_workers(preference), 6);
    }

    // A detected quota narrows the default; an unknown one does not widen or narrow it.
    let mut limited = undiscovered(6);
    limited.quota = CpuQuota::limited(200_000, Some(100_000));
    assert_eq!(limited.preferred_workers(PlacementPreference::Logical), 2);
}

#[test]
fn an_explicit_worker_budget_does_not_depend_on_discovery() {
    use crate::runtime::{CpuExecutionOptions, CpuExecutor};

    // Within the 256-slot worker-set width the caller's number is the cap, whatever the
    // discovered logical count, quota or topology; above it the cap is that width.
    for (requested, capacity) in [(1, 1), (200, 200), (512, 256)] {
        let exec = CpuExecutor::try_new(CpuExecutionOptions::new().with_max_workers(requested))
            .expect("executor");
        assert_eq!(exec.worker_capacity(), capacity, "requested {requested}");
    }
}
