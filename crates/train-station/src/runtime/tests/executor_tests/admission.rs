use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::thread;

use crate::runtime::{CpuExecutionOptions, CpuExecutor};

#[test]
fn concurrent_admission_keeps_reserved_covering_live_workers() {
    let executor = Arc::new(
        CpuExecutor::try_new(CpuExecutionOptions::new().with_max_workers(2)).expect("executor"),
    );

    thread::scope(|scope| {
        for _ in 0..4 {
            let exec = Arc::clone(&executor);
            scope.spawn(move || {
                for _ in 0..32 {
                    exec.scoped(2, |grant| {
                        grant.run(|_| {}).expect("run");
                        let (reserved, held, live) = exec.reservation_coverage();
                        assert!(
                            reserved >= held,
                            "reserved={reserved} held={held} live={live}"
                        );
                        assert!(CpuExecutor::process_reserved() >= held);
                    })
                    .expect("scoped");
                }
            });
        }
    });

    let (reserved, held, live) = executor.reservation_coverage();
    assert!(reserved >= held && held >= live);
    assert!(CpuExecutor::process_reserved() >= held);
}

fn child(flag: &str, exact: &str) -> bool {
    crate::runtime::tests::support::run_in_child(("TS_ADMISSION_CHILD", flag), exact)
}

#[test]
fn idle_shares_yield_to_a_new_client_without_double_spend() {
    const FLAG: &str = "reclaim";
    const EXACT: &str = "runtime::tests::executor_tests::admission::idle_shares_yield_to_a_new_client_without_double_spend";
    if child(FLAG, EXACT) {
        return;
    }

    let exec = Arc::new(
        CpuExecutor::try_new(CpuExecutionOptions::new().with_max_workers(2)).expect("executor"),
    );
    exec.set_process_policy(2);

    let release = Arc::new(AtomicBool::new(false));
    let idle = Arc::new(AtomicUsize::new(0));
    let peak = Arc::new(AtomicUsize::new(0));

    thread::scope(|scope| {
        for _ in 0..2 {
            let exec = Arc::clone(&exec);
            let release = Arc::clone(&release);
            let idle = Arc::clone(&idle);
            let peak = Arc::clone(&peak);

            scope.spawn(move || {
                exec.scoped(1, |_| {}).expect("seed");
                idle.fetch_add(1, Ordering::AcqRel);

                while !release.load(Ordering::Acquire) {
                    thread::yield_now();
                }

                exec.scoped(1, |_| {
                    let used = CpuExecutor::process_callers() + CpuExecutor::process_active();
                    peak.fetch_max(used, Ordering::AcqRel);
                })
                .expect("resume");
            });
        }

        while idle.load(Ordering::Acquire) < 2 {
            thread::yield_now();
        }

        assert_eq!(CpuExecutor::process_callers(), 2);
        exec.scoped(1, |_| {
            let used = CpuExecutor::process_callers() + CpuExecutor::process_active();
            assert!(used <= CpuExecutor::process_capacity());
        })
        .expect("new client");

        release.store(true, Ordering::Release);
    });

    assert!(peak.load(Ordering::Acquire) <= CpuExecutor::process_capacity());
}

#[test]
fn active_share_is_not_reclaimed_while_in_use() {
    const FLAG: &str = "active";
    const EXACT: &str =
        "runtime::tests::executor_tests::admission::active_share_is_not_reclaimed_while_in_use";
    if child(FLAG, EXACT) {
        return;
    }

    let exec = Arc::new(
        CpuExecutor::try_new(CpuExecutionOptions::new().with_max_workers(1)).expect("executor"),
    );
    exec.set_process_policy(1);

    let release = Arc::new(AtomicBool::new(false));
    let inside = Arc::new(AtomicUsize::new(0));

    let holder = {
        let exec = Arc::clone(&exec);
        let release = Arc::clone(&release);
        let inside = Arc::clone(&inside);

        thread::spawn(move || {
            exec.scoped(1, |_| {
                inside.fetch_add(1, Ordering::AcqRel);
                while !release.load(Ordering::Acquire) {
                    thread::yield_now();
                }
            })
            .expect("holder");
        })
    };

    while inside.load(Ordering::Acquire) == 0 {
        thread::yield_now();
    }

    let entered = Arc::new(AtomicUsize::new(0));
    let waiter = {
        let exec = Arc::clone(&exec);
        let entered = Arc::clone(&entered);
        thread::spawn(move || {
            exec.scoped(1, |_| {
                entered.store(1, Ordering::Release);
            })
            .expect("waiter");
        })
    };

    thread::sleep(std::time::Duration::from_millis(50));

    assert_eq!(
        entered.load(Ordering::Acquire),
        0,
        "in-use share was reclaimed"
    );

    release.store(true, Ordering::Release);
    holder.join().expect("holder");
    waiter.join().expect("waiter");
    assert_eq!(entered.load(Ordering::Acquire), 1);
}

#[test]
fn steady_serial_tiny_adds_rmw_no_process_wide_line() {
    const FLAG: &str = "rmw-serial";
    const EXACT: &str = "runtime::tests::executor_tests::admission::steady_serial_tiny_adds_rmw_no_process_wide_line";
    if child(FLAG, EXACT) {
        return;
    }
    use crate::runtime::admission::{process_wide_rmw_count, reset_process_wide_rmw_count};
    use crate::{BuiltinCpuProvider, Runtime, Tensor};

    let runtime = Runtime::builder()
        .cpu_execution(CpuExecutionOptions::new().with_max_workers(1))
        .install(BuiltinCpuProvider)
        .expect("install")
        .build()
        .expect("runtime");

    runtime.enter(|| {
        let left = Tensor::from_slice(&[1.0f32; 8]).expect("left");
        let right = Tensor::from_slice(&[1.0f32; 8]).expect("right");
        let first = left.add(&right).expect("first add");
        first.eval().expect("first eval");

        reset_process_wide_rmw_count();
        let before = process_wide_rmw_count();

        for _ in 0..1_000 {
            let out = left.add(&right).expect("add");
            out.eval().expect("eval");
        }

        assert_eq!(
            process_wide_rmw_count(),
            before,
            "steady serial tiny adds must not RMW admission, share or hardware-snapshot lines"
        );
    });
}

#[test]
fn unregister_inside_own_grant_returns_the_share() {
    const FLAG: &str = "unregister-own";
    const EXACT: &str =
        "runtime::tests::executor_tests::admission::unregister_inside_own_grant_returns_the_share";
    if child(FLAG, EXACT) {
        return;
    }

    let exec =
        CpuExecutor::try_new(CpuExecutionOptions::new().with_max_workers(2)).expect("executor");
    exec.set_process_policy(2);

    for _ in 0..4 {
        let client = exec
            .register_client(CpuExecutionOptions::new())
            .expect("client");

        exec.scoped_with(production(client), |_| {
            exec.unregister_client(client).expect("unregister");
        })
        .expect("scoped");

        assert_eq!(CpuExecutor::process_callers(), 0, "orphaned share leaked");
    }

    exec.scoped(1, |_| {}).expect("capacity after unregister");
}

#[test]
fn table_overflow_waiter_rechecks_before_parking() {
    const FLAG: &str = "table-overflow";
    const EXACT: &str =
        "runtime::tests::executor_tests::admission::table_overflow_waiter_rechecks_before_parking";
    if child(FLAG, EXACT) {
        return;
    }
    use crate::runtime::admission::{TABLE_GATE, published_waiters};
    let exec =
        CpuExecutor::try_new(CpuExecutionOptions::new().with_max_workers(1)).expect("executor");
    exec.set_process_policy(1);
    let (exec, release, inside) = (&exec, &AtomicBool::new(false), &AtomicBool::new(false));
    let done = &AtomicUsize::new(0);

    thread::scope(|scope| {
        scope.spawn(move || {
            exec.scoped(1, |_| {
                inside.store(true, Ordering::Release);
                while !release.load(Ordering::Acquire) {
                    thread::yield_now();
                }
            })
            .expect("holder");
        });

        while !inside.load(Ordering::Acquire) {
            thread::yield_now();
        }

        for _ in 0..32 {
            scope.spawn(move || {
                exec.scoped(1, |_| {}).expect("waiter");
                done.fetch_add(1, Ordering::AcqRel);
            });
        }

        while published_waiters() < 32 {
            thread::yield_now();
        }

        // Hold the 33rd between "table full" and publishing while every row
        // drains; the rows' dequeues see no published table waiter to wake.
        TABLE_GATE.store(1, Ordering::Release);
        let overflow = scope.spawn(move || exec.scoped(1, |_| {}).expect("overflow"));
        while TABLE_GATE.load(Ordering::Acquire) != 2 {
            thread::yield_now();
        }

        release.store(true, Ordering::Release);
        while done.load(Ordering::Acquire) < 32 {
            thread::yield_now();
        }

        TABLE_GATE.store(0, Ordering::Release);
        overflow.join().expect("overflow waiter");
    });
}

#[test]
#[cfg(feature = "parallel")]
fn blocked_restricted_waiter_parks_without_self_wakes() {
    const FLAG: &str = "restricted-park";
    const EXACT: &str = "runtime::tests::executor_tests::admission::blocked_restricted_waiter_parks_without_self_wakes";
    if child(FLAG, EXACT) {
        return;
    }
    use crate::runtime::HardwareProfile;
    use crate::runtime::admission::{
        process_wide_rmw_count, published_waiters, reset_process_wide_rmw_count,
    };

    let profile = HardwareProfile::detect();
    if !profile.cpu_ids_known() || profile.allowed_cpus().is_empty() {
        return;
    }

    let cpu = profile.allowed_cpus()[0];

    let exec = CpuExecutor::try_new(
        CpuExecutionOptions::new()
            .with_affinity(crate::runtime::AffinityPolicy::Automatic)
            .with_max_workers(1)
            .with_allowed_cpus(&[cpu]),
    )
    .expect("executor");

    exec.set_process_policy(4);

    let client = exec
        .register_client(
            CpuExecutionOptions::new()
                .with_affinity(crate::runtime::AffinityPolicy::Automatic)
                .with_allowed_cpus(&[cpu]),
        )
        .expect("client");

    let (exec, release, inside) = (&exec, &AtomicBool::new(false), &AtomicBool::new(false));
    let entered = &AtomicBool::new(false);

    thread::scope(|scope| {
        scope.spawn(move || {
            exec.scoped_with(production(client), |_| {
                inside.store(true, Ordering::Release);
                while !release.load(Ordering::Acquire) {
                    thread::yield_now();
                }
            })
            .expect("holder");
        });

        while !inside.load(Ordering::Acquire) {
            thread::yield_now();
        }

        scope.spawn(move || {
            exec.scoped_with(production(client), |_| {
                entered.store(true, Ordering::Release);
            })
            .expect("waiter");
        });

        while published_waiters() == 0 {
            thread::yield_now();
        }

        // Timing only bounds the observation window; a spinning waiter RMWs
        // `ADMISSION_READERS` on every self-wake.
        thread::sleep(std::time::Duration::from_millis(20));
        reset_process_wide_rmw_count();
        thread::sleep(std::time::Duration::from_millis(50));

        let spins = process_wide_rmw_count();
        let early = entered.load(Ordering::Acquire);
        release.store(true, Ordering::Release);

        assert!(!early, "worker was double-occupied");
        assert!(
            spins < 8,
            "blocked waiter spun: {spins} process-wide RMWs in 50 ms"
        );
    });

    assert!(entered.load(Ordering::Acquire));
    exec.release_client(client);
}

#[test]
fn full_executor_table_fails_construction() {
    const FLAG: &str = "executor-table";
    const EXACT: &str =
        "runtime::tests::executor_tests::admission::full_executor_table_fails_construction";
    if child(FLAG, EXACT) {
        return;
    }
    let options = CpuExecutionOptions::new().with_max_workers(1);
    let mut live = Vec::new();

    let error = loop {
        match CpuExecutor::try_new(options.clone()) {
            Ok(exec) => live.push(exec),
            Err(error) => break error,
        }
        assert!(
            live.len() <= crate::runtime::admission::ADMISSIONS,
            "unpublished executor built"
        );
    };

    assert_eq!(error.kind(), crate::error::ErrorKind::Catalog);
    assert_eq!(live.len(), crate::runtime::admission::ADMISSIONS);
    live.pop();
    CpuExecutor::try_new(options).expect("a dropped executor frees its slot");
}

fn production(client: crate::runtime::ClientId) -> crate::runtime::AdmissionRequest {
    crate::runtime::AdmissionRequest::new(client, 1, crate::runtime::AdmissionPriority::Production)
}
