//! Executor probes for rebinding, shrinking and retiring workers under held grants.

use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::thread;

use super::support::*;
use crate::error::ErrorKind;
#[cfg(feature = "parallel")]
use crate::runtime::HardwareProfile;
use crate::runtime::{CpuExecutionOptions, CpuExecutor};

#[test]
fn retain_sees_generation_between_check_and_acquire() {
    const PROBE: &str = "retaingate";
    const EXACT: &str =
        "runtime::tests::executor_probes::rebind::retain_sees_generation_between_check_and_acquire";
    if !isolated(PROBE) {
        isolate(PROBE, EXACT, None);
        return;
    }

    let executor = Arc::new(CpuExecutor::try_new(CpuExecutionOptions::new()).expect("executor"));
    let client = executor
        .register_client(CpuExecutionOptions::new())
        .expect("client");

    crate::runtime::admission::clients::RETAIN_GATE.store(1, Ordering::Release);
    let ran = Arc::new(AtomicUsize::new(0));

    let worker = {
        let executor = Arc::clone(&executor);
        let ran = Arc::clone(&ran);
        thread::spawn(move || {
            executor.scoped_with(production(client, 1), |_| {
                ran.fetch_add(1, Ordering::Release);
            })
        })
    };

    while crate::runtime::admission::clients::RETAIN_GATE.load(Ordering::Acquire) != 2 {
        thread::yield_now();
    }

    executor.unregister_client(client).expect("release");
    let replacement = executor
        .register_client(CpuExecutionOptions::new())
        .expect("reuse");

    assert_eq!(client.index(), replacement.index());
    assert_ne!(client.generation(), replacement.generation());

    crate::runtime::admission::clients::RETAIN_GATE.store(0, Ordering::Release);
    let error = worker.join().expect("join").expect_err("stale retain");
    assert_eq!(error.kind(), ErrorKind::Catalog);
    assert_eq!(ran.load(Ordering::Acquire), 0);
    executor.unregister_client(replacement).expect("drop");
}

#[test]
#[cfg(feature = "parallel")]
fn held_grant_runs_every_rank_across_shrink() {
    // Needs the whole process capacity: another test's persistent shared worker would
    // shrink it under a four-CPU view, so run in a fresh process.
    #[cfg(feature = "parallel")]
    if crate::runtime::tests::support::isolate_quiet_process(
        "TS_R1002A_REBIND",
        "runtime::tests::executor_probes::rebind::held_grant_runs_every_rank_across_shrink",
    ) {
        return;
    }

    let executor = Arc::new(
        CpuExecutor::try_new(CpuExecutionOptions::new().with_max_workers(2)).expect("executor"),
    );

    executor
        .scoped(2, |grant| {
            assert_eq!(grant.team_size(), 2);
            grant.run(|_| {}).expect("prime");
        })
        .expect("prime");

    let release = Arc::new(std::sync::atomic::AtomicBool::new(false));
    let ranks = Arc::new(AtomicUsize::new(0));

    let running = {
        let executor = Arc::clone(&executor);
        let release = Arc::clone(&release);
        let ranks = Arc::clone(&ranks);
        thread::spawn(move || {
            executor
                .scoped(2, |grant| {
                    assert_eq!(grant.team_size(), 2);
                    grant
                        .run(|_| {
                            ranks.fetch_add(1, Ordering::AcqRel);
                            while !release.load(Ordering::Acquire) {
                                thread::yield_now();
                            }
                        })
                        .expect("held")
                })
                .expect("held scope")
        })
    };

    while ranks.load(Ordering::Acquire) < 2 {
        thread::yield_now();
    }

    executor.hold_close(true);
    let shrinking = {
        let executor = Arc::clone(&executor);
        thread::spawn(move || executor.set_capacity(1).expect("shrink"))
    };

    while executor.worker_life(1) != crate::runtime::executor::workers::LIFE_RETIRING {
        thread::yield_now();
    }

    executor.hold_close(false);
    release.store(true, Ordering::Release);
    running.join().expect("held join");
    shrinking.join().expect("shrink join");
    assert_eq!(ranks.load(Ordering::Acquire), 2);

    executor
        .scoped(2, |grant| {
            assert_eq!(grant.team_size(), 1);
            grant.run(|_| {}).expect("after");
        })
        .expect("after shrink");
}

#[test]
fn lowered_policy_survives_release() {
    const PROBE: &str = "lowcap";
    const EXACT: &str = "runtime::tests::executor_probes::rebind::lowered_policy_survives_release";
    if !isolated(PROBE) {
        isolate(PROBE, EXACT, Some("0,1"));
        return;
    }

    let executor = Arc::new(
        CpuExecutor::try_new(CpuExecutionOptions::new().with_max_workers(2)).expect("executor"),
    );

    executor
        .scoped(2, |grant| grant.run(|_| {}).expect("prime"))
        .expect("prime");

    let live = executor.started_worker_count();
    assert!(CpuExecutor::process_reserved() >= live);

    let release = Arc::new(std::sync::atomic::AtomicBool::new(false));
    let entered = Arc::new(AtomicUsize::new(0));

    let running = {
        let executor = Arc::clone(&executor);
        let release = Arc::clone(&release);
        let entered = Arc::clone(&entered);
        thread::spawn(move || {
            executor
                .scoped(2, |grant| {
                    entered.store(grant.admitted_workers(), Ordering::Release);
                    grant
                        .run(|_| {
                            while !release.load(Ordering::Acquire) {
                                thread::yield_now();
                            }
                        })
                        .expect("held")
                })
                .expect("held scope")
        })
    };

    while entered.load(Ordering::Acquire) == 0 {
        thread::yield_now();
    }

    executor.set_process_policy(1);
    assert_eq!(CpuExecutor::process_capacity(), 1);
    assert!(CpuExecutor::process_reserved() >= executor.started_worker_count());

    release.store(true, Ordering::Release);
    running.join().expect("held join");
    assert_eq!(CpuExecutor::process_capacity(), 1);
    assert!(CpuExecutor::process_reserved() >= executor.started_worker_count());

    executor
        .scoped(2, |grant| {
            assert_eq!(grant.admitted_workers(), 1);
            grant.run(|_| {}).expect("resubmit");
        })
        .expect("resubmit");
}

#[test]
#[cfg(feature = "parallel")]
fn rebind_publishes_pin_only_after_os_call() {
    const PROBE: &str = "rebind";
    const EXACT: &str =
        "runtime::tests::executor_probes::rebind::rebind_publishes_pin_only_after_os_call";
    if !isolated(PROBE) {
        isolate(PROBE, EXACT, Some("0,1"));
        return;
    }

    let executor = Arc::new(
        CpuExecutor::try_new(
            CpuExecutionOptions::new()
                .with_affinity(crate::runtime::AffinityPolicy::Automatic)
                .with_max_workers(2),
        )
        .expect("executor"),
    );

    executor
        .scoped(2, |grant| {
            assert_eq!(grant.team_size(), 2);
            grant.run(|_| {}).expect("prime");
        })
        .expect("prime");

    let (_, verified, pinned, _) = executor.worker_pins(0);
    if !pinned || verified > 1 {
        return;
    }

    let target = if verified == 0 { 1 } else { 0 };
    let release = Arc::new(std::sync::atomic::AtomicBool::new(false));
    let ranks = Arc::new(AtomicUsize::new(0));
    let running = {
        let executor = Arc::clone(&executor);
        let release = Arc::clone(&release);
        let ranks = Arc::clone(&ranks);
        thread::spawn(move || {
            executor
                .scoped(2, |grant| {
                    grant
                        .run(|_| {
                            ranks.fetch_add(1, Ordering::AcqRel);
                            while !release.load(Ordering::Acquire) {
                                thread::yield_now();
                            }
                        })
                        .expect("held")
                })
                .expect("held scope")
        })
    };

    while ranks.load(Ordering::Acquire) < 2 {
        thread::yield_now();
    }

    executor.hold_rebind(true);

    let rebinding = {
        let executor = Arc::clone(&executor);
        thread::spawn(move || executor.rebind_worker(0, target))
    };

    while {
        let (requested, current, _, admit) = executor.worker_pins(0);
        requested != target || current != verified || admit
    } {
        thread::yield_now();
    }

    executor.hold_rebind(false);
    release.store(true, Ordering::Release);
    running.join().expect("held join");
    rebinding.join().expect("rebind join");

    let (_, current, pinned, admit) = executor.worker_pins(0);
    assert!(admit && pinned, "current={current}");
    assert_eq!(current, target);

    let client = executor
        .register_client(
            CpuExecutionOptions::new()
                .with_affinity(crate::runtime::AffinityPolicy::Automatic)
                .with_allowed_cpus(&[target]),
        )
        .expect("client");

    executor
        .scoped_with(production(client, 1), |grant| {
            grant
                .run(|_| {
                    let status =
                        std::fs::read_to_string("/proc/thread-self/status").expect("status");
                    let line = status
                        .lines()
                        .find(|line| line.starts_with("Cpus_allowed_list:"))
                        .expect("list");
                    assert_eq!(
                        line.split(':').nth(1).expect("value").trim(),
                        target.to_string()
                    );
                })
                .expect("placed")
        })
        .expect("scoped");
}

#[cfg(feature = "parallel")]
#[test]
fn retiring_unoccupied_rank_does_not_run() {
    let exec = crate::runtime::executor::state::ExecutorState::dormant(
        crate::runtime::executor::workers::DormantSpec {
            options: CpuExecutionOptions::new().with_max_workers(1),
            profile: HardwareProfile::detect(),
            slots: 1,
            cap: 1,
            persistent: 0,
        },
    )
    .expect("dormant");

    exec.workers[0].life.store(
        crate::runtime::executor::workers::LIFE_RETIRING,
        Ordering::Release,
    );
    exec.workers[0].ready.store(true, Ordering::Release);

    let mut selected = crate::runtime::admission::worker_set::WorkerSet::empty();
    selected.insert(0);
    let calls = AtomicUsize::new(0);

    let error = exec
        .publish(selected, |_| {
            calls.fetch_add(1, Ordering::Relaxed);
        })
        .expect_err("retired rank");

    assert_eq!(error.kind(), ErrorKind::Execution);
    assert_eq!(calls.load(Ordering::Relaxed), 0);
}
