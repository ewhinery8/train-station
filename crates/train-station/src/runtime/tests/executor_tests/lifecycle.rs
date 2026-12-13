use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::thread;

use super::support::*;
use crate::error::ErrorKind;
use crate::runtime::tests::support::builtin_runtime;
use crate::runtime::{
    AdmissionPriority, AdmissionRequest, BuiltinCpuProvider, ClientId, CpuExecutionOptions,
    CpuExecutor, Runtime,
};

#[test]
fn default_publication_race_shares_one_scheduler() {
    if crate::runtime::tests::support::isolate_quiet_process(
        "TS_LIFECYCLE_PUBLICATION",
        "runtime::tests::executor_tests::lifecycle::default_publication_race_shares_one_scheduler",
    ) {
        return;
    }

    for _ in 0..16 {
        let previous = CpuExecutor::process_default().expect("previous default");
        let start = std::sync::Barrier::new(9);

        let executors = thread::scope(|scope| {
            let joins: Vec<_> = (0..8)
                .map(|_| {
                    scope.spawn(|| {
                        start.wait();
                        let runtime = builtin_runtime();
                        runtime
                            .cpu_executor()
                            .scoped_with(production(runtime.cpu_client(), 1), |grant| {
                                grant.run(|_| {}).expect("run")
                            })
                            .expect("scoped");
                        Arc::clone(runtime.cpu_executor())
                    })
                })
                .collect();

            start.wait();
            drop(previous);
            joins
                .into_iter()
                .map(|join| join.join().expect("racer"))
                .collect::<Vec<_>>()
        });

        let first = &executors[0];
        assert!(
            executors
                .iter()
                .all(|executor| Arc::ptr_eq(executor, first))
        );

        let runtime = builtin_runtime();
        assert!(Arc::ptr_eq(runtime.cpu_executor(), first));

        let expired = Arc::downgrade(first);
        drop(runtime);
        drop(executors);
        assert!(expired.upgrade().is_none());
        assert_eq!(CpuExecutor::process_reserved(), 0);
    }
}

#[test]
fn retained_default_owner_churn_reuses_workers_and_slots() {
    if crate::runtime::tests::support::isolate_quiet_process(
        "TS_LIFECYCLE_CHURN",
        "runtime::tests::executor_tests::lifecycle::retained_default_owner_churn_reuses_workers_and_slots",
    ) {
        return;
    }

    let runtime = builtin_runtime();
    let executor = Arc::clone(runtime.cpu_executor());

    runtime
        .cpu_executor()
        .scoped_with(
            AdmissionRequest::new(runtime.cpu_client(), 2, AdmissionPriority::Production),
            |grant| grant.run(|_| {}).expect("prime"),
        )
        .expect("scoped");

    let storage = runtime.cpu_executor().task_storage();
    let ids = runtime.cpu_executor().worker_thread_ids();
    let reserved = CpuExecutor::process_reserved();
    drop(runtime);

    for _ in 0..16 {
        drop(builtin_runtime());
    }

    let runtime = builtin_runtime();
    runtime
        .cpu_executor()
        .scoped_with(
            AdmissionRequest::new(runtime.cpu_client(), 2, AdmissionPriority::Production),
            |grant| grant.run(|_| {}).expect("again"),
        )
        .expect("scoped");

    assert_eq!(runtime.cpu_executor().task_storage(), storage);
    assert_eq!(runtime.cpu_executor().worker_thread_ids(), ids);
    assert_eq!(CpuExecutor::process_reserved(), reserved);

    drop(runtime);
    drop(executor);
    assert_eq!(CpuExecutor::process_reserved(), 0);
}

#[test]
#[allow(
    clippy::print_stderr,
    reason = "records the admission lifetime regression's grants"
)]
fn dropping_the_last_default_owner_restores_isolated_capacity() {
    if crate::runtime::tests::support::isolate_quiet_process(
        "TS_LIFECYCLE_RELEASE",
        "runtime::tests::executor_tests::lifecycle::dropping_the_last_default_owner_restores_isolated_capacity",
    ) {
        return;
    }

    let before = CpuExecutor::process_reserved();
    let runtime = builtin_runtime();
    let capacity = CpuExecutor::process_capacity();

    let requested = runtime
        .cpu_executor()
        .client_worker_limit(runtime.cpu_client())
        .min(4);

    let granted = runtime
        .cpu_executor()
        .scoped_with(production(runtime.cpu_client(), requested), |grant| {
            grant.run(|_| {}).expect("use default workers");
            grant.team_size()
        })
        .expect("default grant");

    assert_eq!(granted, requested);
    let held = CpuExecutor::process_reserved();

    if granted > 1 {
        assert!(held >= granted);
        let error =
            CpuExecutor::isolated(CpuExecutionOptions::new().with_max_workers(capacity as u32))
                .expect_err("live workers still reserve capacity");
        assert_eq!(error.kind(), ErrorKind::Catalog);
    }

    let expired = Arc::downgrade(runtime.cpu_executor());
    drop(runtime);
    assert!(expired.upgrade().is_none());
    let after = CpuExecutor::process_reserved();
    assert_eq!(after, before);
    assert_eq!(CpuExecutor::process_active(), 0);

    let isolated =
        CpuExecutor::isolated(CpuExecutionOptions::new().with_max_workers(capacity as u32))
            .expect("default teardown returned the whole process budget");
    assert_eq!(CpuExecutor::process_reserved(), before + capacity);
    drop(isolated);
    assert_eq!(CpuExecutor::process_reserved(), before);

    let fresh = CpuExecutor::process_default().expect("fresh default");
    assert_eq!(fresh.started_worker_count(), 0);

    eprintln!(
        "capacity={capacity}, requested={requested}, granted={granted}, reserved={before}/{held}/{after}"
    );
}

#[test]
fn isolated_and_client_restrictions_are_checked() {
    if crate::runtime::tests::support::isolate_quiet_process(
        "TS_LIFECYCLE_ISOLATED",
        "runtime::tests::executor_tests::lifecycle::isolated_and_client_restrictions_are_checked",
    ) {
        return;
    }

    let reserved = CpuExecutor::process_reserved();
    let active = CpuExecutor::process_active();
    let available = CpuExecutor::process_capacity().saturating_sub(reserved.max(active));

    match CpuExecutor::isolated(CpuExecutionOptions::new().with_max_workers(1)) {
        Ok(isolated) => {
            isolated
                .scoped(1, |grant| grant.run(|_| {}).expect("iso"))
                .expect("scoped");
            assert_eq!(isolated.worker_capacity(), 1);
            let held = CpuExecutor::process_reserved();
            assert!(held >= reserved);
            drop(isolated);
            assert_eq!(CpuExecutor::process_reserved(), reserved);
        }
        Err(error) if available < 1 => assert_eq!(error.kind(), ErrorKind::Catalog),
        Err(error) => panic!("unexpected isolation failure: {error}"),
    }

    let left = Runtime::builder()
        .install(BuiltinCpuProvider)
        .expect("builtin")
        .cpu_execution(CpuExecutionOptions::new().with_max_workers(1))
        .build()
        .expect("left");

    let right = Runtime::builder()
        .install(BuiltinCpuProvider)
        .expect("builtin")
        .cpu_execution(CpuExecutionOptions::new().with_max_workers(2))
        .build()
        .expect("right");

    assert!(Arc::ptr_eq(left.cpu_executor(), right.cpu_executor()));
    assert_eq!(
        left.cpu_executor().client_worker_limit(left.cpu_client()),
        1
    );

    left.cpu_executor()
        .scoped_with(production(left.cpu_client(), 8), |grant| {
            assert_eq!(grant.team_size(), 1);
            grant.run(|_| {}).expect("capped")
        })
        .expect("client cap");

    let profile = left.cpu_executor().hardware();
    if profile.cpu_ids_known() {
        let cpu = profile.allowed_cpus()[0];
        let restricted = Runtime::builder()
            .install(BuiltinCpuProvider)
            .expect("builtin")
            .cpu_execution(CpuExecutionOptions::new().with_allowed_cpus(&[cpu]))
            .build()
            .expect("restricted client");
        assert!(Arc::ptr_eq(left.cpu_executor(), restricted.cpu_executor()));

        if profile.allowed_cpus().len() > 1 {
            assert_ne!(restricted.cpu_executor().hardware().allowed_cpus(), &[cpu]);
        }

        let failed = Runtime::builder()
            .install(BuiltinCpuProvider)
            .expect("builtin")
            .cpu_execution(CpuExecutionOptions::new().with_allowed_cpus(&[u32::MAX]))
            .build();

        let Err(error) = failed else {
            panic!("disjoint cpu subset must fail");
        };
        assert_eq!(error.kind(), ErrorKind::Catalog);
    }

    drop(left);
    drop(right);
    assert_eq!(CpuExecutor::process_reserved(), reserved);
}

#[test]
fn competing_owners_progress_without_flooding_or_over_budget() {
    if crate::runtime::tests::support::isolate_quiet_process(
        "TS_LIFECYCLE_COMPETE",
        "runtime::tests::executor_tests::lifecycle::competing_owners_progress_without_flooding_or_over_budget",
    ) {
        return;
    }
    let exec = Arc::new(
        CpuExecutor::try_new(CpuExecutionOptions::new().with_max_workers(2)).expect("executor"),
    );
    let short = exec
        .register_client(CpuExecutionOptions::new().with_max_workers(1))
        .expect("short");
    let long = exec
        .register_client(CpuExecutionOptions::new().with_max_workers(2))
        .expect("long");

    let peak = Arc::new(AtomicUsize::new(0));
    let shorts = Arc::new(AtomicUsize::new(0));
    let longs = Arc::new(AtomicUsize::new(0));

    thread::scope(|scope| {
        let flood = Arc::clone(&exec);
        let peak_short = Arc::clone(&peak);
        let short_hits = Arc::clone(&shorts);
        scope.spawn(move || {
            for _ in 0..24 {
                flood
                    .scoped_with(production(short, 1), |grant| {
                        peak_short.fetch_max(CpuExecutor::process_active(), Ordering::AcqRel);
                        assert!(grant.admitted_workers() <= CpuExecutor::process_capacity());
                        grant.run(|_| {}).expect("short")
                    })
                    .expect("flood");
                short_hits.fetch_add(1, Ordering::AcqRel);
            }
        });

        let heavy = Arc::clone(&exec);
        let peak_long = Arc::clone(&peak);
        let long_hits = Arc::clone(&longs);
        scope.spawn(move || {
            for _ in 0..8 {
                heavy
                    .scoped_with(production(long, 2), |grant| {
                        peak_long.fetch_max(CpuExecutor::process_active(), Ordering::AcqRel);
                        assert!(CpuExecutor::process_active() <= CpuExecutor::process_capacity());
                        grant
                            .run(|_| {
                                for _ in 0..1_000 {
                                    std::hint::spin_loop();
                                }
                            })
                            .expect("long")
                    })
                    .expect("heavy");
                long_hits.fetch_add(1, Ordering::AcqRel);
            }
        });

        let tuner = Arc::clone(&exec);
        scope.spawn(move || {
            tuner
                .scoped_with(
                    AdmissionRequest::new(ClientId::HOME, 1, AdmissionPriority::Tuning),
                    |grant| grant.run(|_| {}).expect("tune"),
                )
                .expect("tuning yield");
        });
    });

    assert_eq!(shorts.load(Ordering::Acquire), 24);
    assert_eq!(longs.load(Ordering::Acquire), 8);
    assert!(peak.load(Ordering::Acquire) <= CpuExecutor::process_capacity());
    assert_eq!(CpuExecutor::process_active(), 0);
}

#[test]
fn third_serial_grant_requires_admission() {
    const PROBE: &str = "admit3";
    const EXACT: &str =
        "runtime::tests::executor_tests::lifecycle::third_serial_grant_requires_admission";
    if !isolated(PROBE) {
        isolate(PROBE, EXACT, Some("0,1"));
        return;
    }
    let exec = Arc::new(
        CpuExecutor::try_new(CpuExecutionOptions::new().with_max_workers(2)).expect("executor"),
    );

    let hold = Arc::new(std::sync::Barrier::new(3));
    let entered = Arc::new(AtomicUsize::new(0));
    let extra = Arc::new(AtomicUsize::new(0));

    thread::scope(|scope| {
        for _ in 0..2 {
            let exec = Arc::clone(&exec);
            let hold = Arc::clone(&hold);
            let entered = Arc::clone(&entered);
            scope.spawn(move || {
                exec.scoped(1, |_| {
                    entered.fetch_add(1, Ordering::AcqRel);
                    hold.wait();
                    hold.wait();
                })
                .expect("hold");
            });
        }

        while entered.load(Ordering::Acquire) < 2 {
            thread::yield_now();
        }

        let exec = Arc::clone(&exec);
        let extra_flag = Arc::clone(&extra);
        let hold = Arc::clone(&hold);

        scope.spawn(move || {
            extra_flag.store(1, Ordering::Release);
            exec.scoped(1, |_| {
                extra_flag.store(2, Ordering::Release);
            })
            .expect("third");
        });

        while extra.load(Ordering::Acquire) == 0 {
            thread::yield_now();
        }

        thread::sleep(std::time::Duration::from_millis(50));
        assert_eq!(extra.load(Ordering::Acquire), 1);

        hold.wait();
        hold.wait();
    });
    assert_eq!(extra.load(Ordering::Acquire), 2);
}
