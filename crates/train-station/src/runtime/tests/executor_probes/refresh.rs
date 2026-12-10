//! Executor probes for topology refresh, snapshots, registration lifetime and nested placement.

use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::thread;

use super::support::*;
#[cfg(feature = "parallel")]
use crate::error::ErrorKind;
use crate::runtime::{CpuExecutionOptions, CpuExecutor, HardwareProfile};

#[test]
fn retained_snapshots_survive_repeated_refresh() {
    let executor = Arc::new(CpuExecutor::try_new(CpuExecutionOptions::new()).expect("executor"));
    let old = executor.hardware();
    let epoch = old.epoch();
    let logical = old.logical_processor_count();

    executor.refresh_topology().expect("refresh one");
    executor.refresh_topology().expect("refresh two");

    assert_eq!(old.logical_processor_count(), logical);
    assert!(executor.hardware().epoch() >= epoch);

    let hits = Arc::new(AtomicUsize::new(0));
    thread::scope(|scope| {
        for _ in 0..4 {
            let executor = Arc::clone(&executor);
            let hits = Arc::clone(&hits);
            scope.spawn(move || {
                let held = executor.hardware();
                for _ in 0..32 {
                    executor.refresh_topology().expect("concurrent refresh");
                    let _ = held.logical_processor_count();
                    let fresh = executor.hardware();
                    let _ = fresh.epoch();
                    hits.fetch_add(1, Ordering::AcqRel);
                }
            });
        }
    });

    assert_eq!(hits.load(Ordering::Acquire), 128);
}

#[test]
#[cfg(feature = "parallel")]
fn nested_restriction_rejects_incompatible_cpu() {
    const PROBE: &str = "nestedrestrict";
    const EXACT: &str =
        "runtime::tests::executor_probes::refresh::nested_restriction_rejects_incompatible_cpu";
    if !isolated(PROBE) {
        isolate(PROBE, EXACT, None);
        return;
    }

    let profile = HardwareProfile::detect();
    if !profile.cpu_ids_known()
        || !profile.allowed_cpus().contains(&0)
        || !profile.allowed_cpus().contains(&1)
    {
        return;
    }

    let executor = CpuExecutor::try_new(
        CpuExecutionOptions::new().with_affinity(crate::runtime::AffinityPolicy::Automatic),
    )
    .expect("executor");

    let cpu0 = executor
        .register_client(
            CpuExecutionOptions::new()
                .with_affinity(crate::runtime::AffinityPolicy::Automatic)
                .with_allowed_cpus(&[0]),
        )
        .expect("cpu0");
    let cpu1 = executor
        .register_client(
            CpuExecutionOptions::new()
                .with_affinity(crate::runtime::AffinityPolicy::Automatic)
                .with_allowed_cpus(&[1]),
        )
        .expect("cpu1");

    executor
        .scoped_with(production(cpu0, 1), |_| {
            let error = executor
                .scoped_with(production(cpu1, 1), |_| panic!("incompatible nested body"))
                .expect_err("nested restriction");
            assert_eq!(error.kind(), ErrorKind::Catalog);
        })
        .expect("parent");

    executor
        .scoped_with(production(cpu0, 2), |grant| {
            grant
                .run(|_| {
                    let error = executor
                        .scoped_with(production(cpu1, 1), |_| panic!("worker nested body"))
                        .expect_err("worker nested restriction");
                    assert_eq!(error.kind(), ErrorKind::Catalog);
                })
                .expect("run")
        })
        .expect("worker parent");

    executor.unregister_client(cpu0).expect("drop cpu0");
    executor.unregister_client(cpu1).expect("drop cpu1");
}

#[test]
fn registration_survives_owner_release_during_work() {
    let executor = Arc::new(CpuExecutor::try_new(CpuExecutionOptions::new()).expect("executor"));
    let client = executor
        .register_client(CpuExecutionOptions::new())
        .expect("client");

    let entered = Arc::new(std::sync::Barrier::new(2));
    let finished = Arc::new(AtomicUsize::new(0));

    thread::scope(|scope| {
        let exec = Arc::clone(&executor);
        let worker_entered = Arc::clone(&entered);
        let finished = Arc::clone(&finished);

        scope.spawn(move || {
            exec.scoped_with(production(client, 1), |_| {
                worker_entered.wait();
                worker_entered.wait();
                finished.store(1, Ordering::Release);
            })
            .expect("scoped");
        });

        entered.wait();
        executor.unregister_client(client).expect("unregister");
        entered.wait();
    });

    assert_eq!(finished.load(Ordering::Acquire), 1);
}

#[test]
fn serial_reservation_covers_started_workers() {
    const PROBE: &str = "serialres";
    const EXACT: &str =
        "runtime::tests::executor_probes::refresh::serial_reservation_covers_started_workers";
    if !isolated(PROBE) {
        isolate(PROBE, EXACT, Some("0,1"));
        return;
    }

    let profile = HardwareProfile::detect();
    if !profile.cpu_ids_known() || !profile.allowed_cpus().contains(&0) {
        return;
    }

    let options = CpuExecutionOptions::new()
        .with_affinity(crate::runtime::AffinityPolicy::Automatic)
        .with_max_workers(1)
        .with_allowed_cpus(&[0]);

    let mut live = Vec::new();
    for _ in 0..3 {
        let executor = CpuExecutor::try_new(options.clone()).expect("executor");
        let started = executor.scoped(1, |grant| grant.run(|_| {}).expect("run"));
        live.push((executor, started.is_ok()));
    }

    let workers: usize = live
        .iter()
        .map(|(executor, _)| executor.started_worker_count())
        .sum();

    assert!(
        CpuExecutor::process_reserved() >= workers,
        "reserved={} workers={}",
        CpuExecutor::process_reserved(),
        workers
    );
    assert!(workers <= CpuExecutor::process_capacity());
    assert!(live.iter().any(|(_, ok)| !ok) || workers <= 2);
}
