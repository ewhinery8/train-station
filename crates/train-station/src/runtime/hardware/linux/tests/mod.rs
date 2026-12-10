//! Linux affinity boundaries, cpuset lists, CPU quotas, and hybrid classification.

use std::path::Path;

use crate::runtime::hardware::linux::quota::{parse_cpu_max, read_quota_with};
use crate::runtime::hardware::linux::{
    CpuSet, EINVAL, MAX_CPU_PROBE, fallback_worker_limit, parse_cpu_list, read_affinity_with,
    set_affinity_with, uniform_core_class,
};
use crate::runtime::hardware::{CoreClass, FactProvenance, HardwareProfile, PlacementPreference};

fn fixture_reader<'a>(files: &'a [(&str, &str)]) -> impl FnMut(&Path) -> Option<String> + 'a {
    move |path| {
        files
            .iter()
            .find_map(|&(name, text)| (path == Path::new(name)).then(|| text.to_owned()))
    }
}

#[test]
fn v1_cpu_quota_uses_the_cpu_mount_and_tightest_ancestor() {
    let membership = "2:memory:/other\n3:cpuacct,cpu:/parent/job\n";
    let mounts = "20 1 0:20 / /cg/memory rw - cgroup cgroup rw,memory\n\
                  21 1 0:21 / /cg/cpu,cpuacct rw - cgroup cgroup rw,cpu,cpuacct\n";

    let files = [
        ("/cg/cpu,cpuacct/parent/job/cpu.cfs_quota_us", "250000\n"),
        ("/cg/cpu,cpuacct/parent/job/cpu.cfs_period_us", "100000\n"),
        ("/cg/cpu,cpuacct/parent/cpu.cfs_quota_us", "150000"),
        ("/cg/cpu,cpuacct/parent/cpu.cfs_period_us", "100000"),
        ("/cg/cpu,cpuacct/cpu.cfs_quota_us", "-1"),
        ("/cg/cpu,cpuacct/cpu.cfs_period_us", "100000"),
    ];

    let quota = read_quota_with(membership, mounts, fixture_reader(&files));

    assert_eq!(quota.max_micros(), Some(150_000));
    assert_eq!(quota.period_micros(), Some(100_000));
    assert_eq!(quota.worker_limit(), Some(2));
    assert_eq!(quota.provenance(), FactProvenance::Detected);
}

#[test]
fn v1_unlimited_and_unreadable_quotas_remain_distinct() {
    let membership = "1:cpu:/job\n";
    let mounts = "21 1 0:21 / /cg rw - cgroup cgroup rw,cpu\n";

    for (quota_text, period_text, expected) in [
        ("-1", "100000", FactProvenance::Detected),
        ("bad", "100000", FactProvenance::Unknown),
        ("100000", "0", FactProvenance::Unknown),
    ] {
        let files = [
            ("/cg/job/cpu.cfs_quota_us", quota_text),
            ("/cg/job/cpu.cfs_period_us", period_text),
        ];

        let quota = read_quota_with(membership, mounts, fixture_reader(&files));

        assert_eq!(quota.provenance(), expected);
        assert_eq!(quota.is_unlimited(), expected == FactProvenance::Detected);
        assert_eq!(quota.worker_limit(), None);
    }
}

#[test]
fn v2_quota_walk_preserves_the_tightest_visible_limit() {
    let membership = "0::/parent/job\n";
    let mounts = "21 1 0:21 / /cg rw - cgroup2 cgroup rw\n";

    let files = [
        ("/cg/parent/job/cpu.max", "250000 100000\n"),
        ("/cg/parent/cpu.max", "100000 100000\n"),
        ("/cg/cpu.max", "max 100000\n"),
    ];

    let quota = read_quota_with(membership, mounts, fixture_reader(&files));

    assert_eq!(quota, parse_cpu_max("100000 100000"));
}

#[test]
fn quota_walk_keeps_the_tightest_ratio_within_one_worker_bucket() {
    let membership = "0::/parent/job\n";
    let mounts = "21 1 0:21 / /cg rw - cgroup2 cgroup rw\n";

    let files = [
        ("/cg/parent/job/cpu.max", "190000 100000\n"),
        ("/cg/parent/cpu.max", "110000 100000\n"),
        ("/cg/cpu.max", "max 100000\n"),
    ];

    let quota = read_quota_with(membership, mounts, fixture_reader(&files));

    assert_eq!(quota, parse_cpu_max("110000 100000"));
}

#[test]
fn quota_walk_resolves_mount_roots_and_stops_at_the_mountpoint() {
    let membership = "0::/tenant/job\n";
    let mounts = "21 1 0:21 /tenant /cg\\040space rw - cgroup2 cgroup rw\n";

    let files = [
        ("/cg space/job/cpu.max", "max 100000"),
        ("/cg space/cpu.max", "200000 100000"),
        ("/cpu.max", "100000 100000"),
    ];

    let quota = read_quota_with(membership, mounts, fixture_reader(&files));

    assert_eq!(quota.worker_limit(), Some(2));
    assert_eq!(
        read_quota_with("0::/tenant/../escape", mounts, |_| panic!("escaped mount")).provenance(),
        FactProvenance::Unknown
    );
}

#[test]
fn hybrid_without_sysfs_lists_does_not_copy_the_calling_core_class() {
    for native_model in [0x4000_0000, 0x2000_0000, 0] {
        assert_eq!(uniform_core_class(true, native_model), CoreClass::Unknown);
    }
    assert_eq!(
        uniform_core_class(false, 0x4000_0000),
        CoreClass::Performance
    );
    assert_eq!(
        uniform_core_class(false, 0x2000_0000),
        CoreClass::Efficiency
    );
    assert_eq!(uniform_core_class(false, 0), CoreClass::Unknown);
}

#[test]
fn unknown_quota_fallback_caps_workers_without_inventing_quota_provenance() {
    let mut profile = crate::runtime::hardware::tests::sparse_profile(&[3, 7, 11, 15]);
    profile.fallback_worker_limit = Some(2);
    profile.refresh_derived();

    assert_eq!(profile.quota().provenance(), FactProvenance::Unknown);
    assert_eq!(profile.preferred_workers(PlacementPreference::Logical), 2);
    assert_eq!(
        profile
            .restrict(&[3, 7, 11])
            .unwrap()
            .preferred_workers(PlacementPreference::Logical),
        2
    );
}

#[test]
fn portable_fallback_does_not_mistake_a_pinned_thread_for_a_process_quota() {
    assert_eq!(fallback_worker_limit(Some(1), Some(1), 8), None);
    assert_eq!(fallback_worker_limit(Some(2), Some(4), 8), Some(2));
    assert_eq!(fallback_worker_limit(Some(2), Some(8), 8), Some(2));
    assert_eq!(fallback_worker_limit(None, Some(8), 8), None);
    assert_eq!(fallback_worker_limit(Some(1), None, 8), None);
}

#[test]
fn cpu_max_distinguishes_limited_unlimited_and_unreadable() {
    let limited = parse_cpu_max("250000 100000");
    assert_eq!(limited.max_micros(), Some(250_000));
    assert_eq!(limited.period_micros(), Some(100_000));
    assert_eq!(limited.worker_limit(), Some(3));
    assert_eq!(limited.provenance(), FactProvenance::Detected);

    let fraction = parse_cpu_max("50000 100000");
    assert_eq!(fraction.worker_limit(), Some(1));

    let unlimited = parse_cpu_max("max 100000");
    assert!(unlimited.is_unlimited());
    assert_eq!(unlimited.worker_limit(), None);
    assert_eq!(unlimited.provenance(), FactProvenance::Detected);

    // The period is optional on input; without it a limit cannot become a worker count.
    let no_period = parse_cpu_max("200000");
    assert_eq!(no_period.max_micros(), Some(200_000));
    assert_eq!(no_period.worker_limit(), None);

    // A zero period must not divide; unreadable text stays unknown, never unlimited.
    assert_eq!(parse_cpu_max("100000 0").worker_limit(), None);
    for text in ["", "abc 100000", "-1 100000"] {
        let quota = parse_cpu_max(text);
        assert_eq!(quota.provenance(), FactProvenance::Unknown, "{text:?}");
        assert!(!quota.is_unlimited(), "{text:?}");
        assert_eq!(quota.worker_limit(), None, "{text:?}");
    }
}

#[test]
fn the_tightest_ancestor_quota_wins_and_unknown_never_hides_a_limit() {
    let tight = parse_cpu_max("100000 100000");
    let loose = parse_cpu_max("400000 100000");
    let none = parse_cpu_max("max 100000");

    assert_eq!(tight.tighter(loose).worker_limit(), Some(1));
    assert_eq!(loose.tighter(tight).worker_limit(), Some(1));
    assert_eq!(none.tighter(tight).worker_limit(), Some(1));
    assert_eq!(tight.tighter(none).worker_limit(), Some(1));

    let unknown = parse_cpu_max("");
    assert_eq!(unknown.tighter(tight).worker_limit(), Some(1));
    assert_eq!(tight.tighter(unknown).worker_limit(), Some(1));
}

#[test]
fn cpu_lists_expand_ranges_and_skip_malformed_items() {
    assert_eq!(parse_cpu_list(""), Vec::<u32>::new());
    assert_eq!(parse_cpu_list("0-3,8,10-11"), [0, 1, 2, 3, 8, 10, 11]);
    assert_eq!(parse_cpu_list("2"), [2]);
    assert_eq!(parse_cpu_list("0-1,x,4-y,7"), [0, 1, 7]);
}

#[test]
fn linux_affinity_readback_grows_for_low_id() {
    let mut sizes = Vec::new();
    let mut changes = 0;

    let result = set_affinity_with(
        &[3],
        |requested| {
            changes += 1;
            assert_eq!(requested.cpus(), [3]);
            true
        },
        |effective| {
            sizes.push(effective.cpu_capacity());
            if effective.cpu_capacity() < 4096 {
                return EINVAL;
            }
            effective.set_cpu(3);
            0
        },
    );

    assert_eq!(result, Ok(true));
    assert_eq!(changes, 1, "readback retries must not repeat the setter");
    assert_eq!(sizes, [64, 256, 1024, 4096]);
}

#[test]
fn linux_affinity_compares_canonical_sets_and_reports_policy_narrowing() {
    for (effective_cpus, expected) in [
        (&[3, 300][..], true),
        (&[3][..], false),
        (&[3, 300, 4095][..], false),
        (&[][..], false),
    ] {
        let result = set_affinity_with(
            &[300, 3, 300, 3],
            |requested| {
                assert_eq!(requested.cpus(), [3, 300]);
                true
            },
            |effective| {
                if effective.cpu_capacity() < 4096 {
                    return EINVAL;
                }
                for &cpu in effective_cpus {
                    effective.set_cpu(cpu);
                }
                0
            },
        );

        assert_eq!(result, Ok(expected), "effective CPUs: {effective_cpus:?}");
    }

    // A short kernel mask also cannot verify a requested high bit.
    assert_eq!(
        set_affinity_with(
            &[3, 300],
            |_| true,
            |effective| {
                effective.set_cpu(3);
                0
            }
        ),
        Ok(false)
    );
}

#[test]
fn linux_affinity_rejects_unrepresentable_masks_before_setting() {
    for cpus in [&[][..], &[MAX_CPU_PROBE as u32][..], &[3, u32::MAX][..]] {
        assert_eq!(
            set_affinity_with(
                cpus,
                |_| panic!("invalid mask reached the setter"),
                |_| panic!("invalid mask reached the getter"),
            ),
            Err(())
        );
    }

    let maximum = CpuSet::from_cpus(&[(MAX_CPU_PROBE - 1) as u32]).unwrap();
    assert_eq!(maximum.cpu_capacity(), MAX_CPU_PROBE);
    assert_eq!(maximum.cpus(), [(MAX_CPU_PROBE - 1) as u32]);
}

#[test]
fn linux_affinity_stops_on_getter_errors_and_probe_limit() {
    let mut calls = 0;
    assert!(
        read_affinity_with(|_| {
            calls += 1;
            3 // ESRCH, returned directly by pthread_getaffinity_np.
        })
        .is_none()
    );
    assert_eq!(calls, 1);

    let mut capacities = Vec::new();
    assert!(
        read_affinity_with(|effective| {
            capacities.push(effective.cpu_capacity());
            EINVAL
        })
        .is_none()
    );
    assert_eq!(capacities, [64, 256, 1024, 4096, 16384, 65536, 262144]);

    assert_eq!(
        set_affinity_with(&[3], |_| false, |_| panic!("setter failed")),
        Err(())
    );
    assert_eq!(set_affinity_with(&[3], |_| true, |_| 3), Err(()));
}

#[derive(Debug)]
struct RestoreAffinity(Box<[u32]>);

impl Drop for RestoreAffinity {
    fn drop(&mut self) {
        assert!(HardwareProfile::set_current_thread_affinity(&self.0));
    }
}

#[test]
#[allow(clippy::print_stderr)] // Records before/after affinity for the verifier.
fn linux_affinity_caller_canonicalizes_and_restores_allowed_cpus() {
    let before = HardwareProfile::current_thread_affinity_cpus().expect("Linux affinity");
    let restore = RestoreAffinity(before.clone());

    let mut requested = before.to_vec();
    requested.reverse();
    requested.push(before[0]);

    assert!(HardwareProfile::set_current_thread_affinity(&requested));

    assert_eq!(
        HardwareProfile::current_thread_affinity_cpus(),
        Some(before.clone())
    );

    let cpu = before[0];
    assert!(HardwareProfile::set_current_thread_affinity(&[cpu, cpu]));
    let after = HardwareProfile::current_thread_affinity_cpus().unwrap();
    assert_eq!(after.as_ref(), &[cpu]);
    eprintln!("caller affinity before={before:?}, after={after:?}");

    for invalid in [&[][..], &[cpu, u32::MAX][..]] {
        assert!(!HardwareProfile::set_current_thread_affinity(invalid));
        assert_eq!(
            HardwareProfile::current_thread_affinity_cpus(),
            Some(after.clone())
        );
    }
    drop(restore);
    let restored = HardwareProfile::current_thread_affinity_cpus().unwrap();
    assert_eq!(restored, before);
    eprintln!("caller affinity restored={restored:?}");
}

#[cfg(feature = "parallel")]
#[test]
#[allow(clippy::print_stderr)] // Records both threads' masks across startup and rebind.
fn linux_affinity_pins_and_reads_the_target_thread() {
    use std::sync::mpsc;
    use std::thread;

    use crate::runtime::hardware::linux::{current_pthread, pin_current_thread, pin_thread};

    let before = HardwareProfile::current_thread_affinity_cpus().expect("Linux affinity");
    let restore = RestoreAffinity(before.clone());
    let initial_cpu = before[0];
    let rebound_cpu = *before.last().unwrap();

    thread::scope(|scope| {
        let (ready_sender, ready_receiver) = mpsc::channel();
        let (release_sender, release_receiver) = mpsc::channel();

        let worker = scope.spawn(move || {
            let original = HardwareProfile::current_thread_affinity_cpus().unwrap();
            let worker_restore = RestoreAffinity(original.clone());
            assert_eq!(pin_current_thread(initial_cpu), Ok(true));
            let startup = HardwareProfile::current_thread_affinity_cpus().unwrap();
            assert_eq!(startup.as_ref(), &[initial_cpu]);
            ready_sender.send(current_pthread()).unwrap();

            // A failed assertion in the caller drops its sender and releases this worker.
            if release_receiver.recv().is_ok() {
                let rebound = HardwareProfile::current_thread_affinity_cpus().unwrap();
                assert_eq!(rebound.as_ref(), &[rebound_cpu]);
                eprintln!(
                    "worker affinity before={original:?}, startup={startup:?}, rebound={rebound:?}"
                );
            }

            drop(worker_restore);
            assert_eq!(
                HardwareProfile::current_thread_affinity_cpus(),
                Some(original)
            );
        });

        let target = ready_receiver.recv().unwrap();
        assert!(HardwareProfile::set_current_thread_affinity(&[initial_cpu]));
        assert_eq!(pin_thread(target, rebound_cpu), Ok(true));

        let caller_after = HardwareProfile::current_thread_affinity_cpus().unwrap();
        assert_eq!(caller_after.as_ref(), &[initial_cpu]);
        eprintln!("rebind caller before={before:?}, after={caller_after:?}");

        release_sender.send(()).unwrap();
        worker.join().unwrap();
    });

    drop(restore);
    assert_eq!(
        HardwareProfile::current_thread_affinity_cpus(),
        Some(before)
    );
}
