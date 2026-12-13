#[cfg(feature = "parallel")]
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::thread;
use std::time::Duration;

#[cfg(feature = "parallel")]
use crate::runtime::HardwareProfile;
use crate::runtime::admission::caller_share::SHARE_SLOTS;
use crate::runtime::admission::published_waiters;
use crate::runtime::tests::support::isolate_quiet_process;
use crate::runtime::{CpuExecutionOptions, CpuExecutor};

#[test]
fn second_caller_at_cap_one_parks_until_the_holder_releases() {
    const FLAG: &str = "TS_HANDOFF_CAP1";
    const EXACT: &str = "runtime::tests::executor_tests::handoff::second_caller_at_cap_one_parks_until_the_holder_releases";
    if isolate_quiet_process(FLAG, EXACT) {
        return;
    }

    let exec = Arc::new(
        CpuExecutor::try_new(CpuExecutionOptions::new().with_max_workers(1)).expect("executor"),
    );
    exec.set_process_policy(1);

    let release = Arc::new(AtomicBool::new(false));
    let inside = Arc::new(AtomicBool::new(false));

    let holder = {
        let (exec, release, inside) =
            (Arc::clone(&exec), Arc::clone(&release), Arc::clone(&inside));
        thread::spawn(move || {
            exec.scoped(1, |_| {
                inside.store(true, Ordering::Release);
                while !release.load(Ordering::Acquire) {
                    std::hint::spin_loop();
                }
            })
            .expect("holder");
        })
    };

    while !inside.load(Ordering::Acquire) {
        std::hint::spin_loop();
    }

    let entered = Arc::new(AtomicBool::new(false));
    let waiter = {
        let (exec, entered) = (Arc::clone(&exec), Arc::clone(&entered));
        thread::spawn(move || {
            exec.scoped(1, |_| {
                entered.store(true, Ordering::Release);
            })
            .expect("waiter");
        })
    };

    while published_waiters() == 0 {
        std::hint::spin_loop();
    }

    thread::sleep(Duration::from_millis(20));

    assert!(
        !entered.load(Ordering::Acquire),
        "second caller entered numeric work while the first still held the only unit"
    );
    assert!(CpuExecutor::process_callers() + CpuExecutor::process_active() <= 1);

    release.store(true, Ordering::Release);
    holder.join().expect("holder");
    waiter.join().expect("waiter");
    assert!(entered.load(Ordering::Acquire));
}

#[test]
fn owners_above_the_cap_do_not_reclaim_on_every_op() {
    const FLAG: &str = "TS_HANDOFF_RMW";
    const EXACT: &str =
        "runtime::tests::executor_tests::handoff::owners_above_the_cap_do_not_reclaim_on_every_op";
    if isolate_quiet_process(FLAG, EXACT) {
        return;
    }
    use crate::runtime::admission::{process_wide_rmw_count, reset_process_wide_rmw_count};

    let exec = Arc::new(
        CpuExecutor::try_new(CpuExecutionOptions::new().with_max_workers(1)).expect("executor"),
    );
    exec.set_process_policy(1);

    const OWNERS: usize = 4;
    const OPS: usize = 40;

    thread::scope(|scope| {
        for _ in 0..OWNERS {
            let exec = Arc::clone(&exec);
            scope.spawn(move || {
                exec.scoped(1, |_| {}).expect("warmup");
            });
        }
    });

    reset_process_wide_rmw_count();
    let peak = &AtomicUsize::new(0);

    thread::scope(|scope| {
        for _ in 0..OWNERS {
            let exec = Arc::clone(&exec);
            scope.spawn(move || {
                for _ in 0..OPS {
                    exec.scoped(1, |_| {
                        let used = CpuExecutor::process_callers() + CpuExecutor::process_active();
                        peak.fetch_max(used, Ordering::Relaxed);
                        assert!(used <= 1, "concurrent callers used {used}");
                    })
                    .expect("op");
                }
            });
        }
    });

    let total = OWNERS * OPS;
    let rmws = process_wide_rmw_count();

    assert!(peak.load(Ordering::Relaxed) <= 1);
    assert!(
        rmws < total * 2,
        "handoff still thrashes: {rmws} process-wide RMWs for {total} ops"
    );
}

#[test]
#[cfg(feature = "parallel")]
fn restricted_serial_grant_is_admissible_at_cap_one() {
    const FLAG: &str = "TS_HANDOFF_RESTRICTED";
    const EXACT: &str =
        "runtime::tests::executor_tests::handoff::restricted_serial_grant_is_admissible_at_cap_one";
    if isolate_quiet_process(FLAG, EXACT) {
        return;
    }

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
    .expect("restricted executor");
    exec.set_process_policy(1);

    exec.scoped(1, |_| {}).expect("pinned serial at cap 1");
    assert_eq!(CpuExecutor::process_callers(), 1);

    let panicked = catch_unwind(AssertUnwindSafe(|| {
        let _ = exec.scoped(1, |_| panic!("restricted unwind"));
    }));
    assert!(panicked.is_err());
    assert_eq!(
        CpuExecutor::process_callers(),
        1,
        "unwind released the standing share more than once"
    );
    assert_eq!(CpuExecutor::process_active(), 0);

    exec.scoped(1, |_| {}).expect("after unwind");
    assert_eq!(CpuExecutor::process_callers(), 1);
}

#[test]
fn share_cap_wakes_when_a_holder_releases() {
    const FLAG: &str = "TS_HANDOFF_SLOTS";
    const EXACT: &str =
        "runtime::tests::executor_tests::handoff::share_cap_wakes_when_a_holder_releases";
    if isolate_quiet_process(FLAG, EXACT) {
        return;
    }
    let slots = SHARE_SLOTS;
    // Every holder and wait yields: 256 spinning threads on a few CPUs can starve the rest.

    let exec = Arc::new(
        CpuExecutor::try_new(CpuExecutionOptions::new().with_max_workers(slots as u32))
            .expect("executor"),
    );
    exec.set_process_policy(slots);

    let release = Arc::new(AtomicBool::new(false));
    let entered = Arc::new(AtomicUsize::new(0));

    let mut holders = Vec::with_capacity(slots);
    for _ in 0..slots {
        let (exec, release, entered) = (
            Arc::clone(&exec),
            Arc::clone(&release),
            Arc::clone(&entered),
        );
        holders.push(thread::spawn(move || {
            exec.scoped(1, |_| {
                entered.fetch_add(1, Ordering::Release);
                while !release.load(Ordering::Acquire) {
                    thread::yield_now();
                }
            })
            .expect("holder");
        }));
    }

    while entered.load(Ordering::Acquire) < slots {
        thread::yield_now();
    }

    let started = Arc::new(AtomicBool::new(false));
    let waiter = {
        let (exec, started) = (Arc::clone(&exec), Arc::clone(&started));
        thread::spawn(move || {
            exec.scoped(1, |_| {
                started.store(true, Ordering::Release);
            })
            .expect("waiter");
        })
    };

    while published_waiters() == 0 {
        thread::yield_now();
    }

    thread::sleep(Duration::from_millis(20));
    assert!(!started.load(Ordering::Acquire), "share cap was bypassed");

    release.store(true, Ordering::Release);
    for holder in holders {
        holder.join().expect("holder");
    }
    waiter.join().expect("waiter");

    assert!(started.load(Ordering::Acquire));
}

#[test]
fn later_table_overflow_waiters_park() {
    const FLAG: &str = "TS_HANDOFF_TABLE";
    const EXACT: &str =
        "runtime::tests::executor_tests::handoff::later_table_overflow_waiters_park";
    if isolate_quiet_process(FLAG, EXACT) {
        return;
    }
    use crate::runtime::admission::TABLE_PARKS;

    let exec =
        CpuExecutor::try_new(CpuExecutionOptions::new().with_max_workers(1)).expect("executor");
    exec.set_process_policy(1);
    let release = AtomicBool::new(false);
    let inside = AtomicBool::new(false);
    TABLE_PARKS.store(0, Ordering::Release);

    thread::scope(|scope| {
        scope.spawn(|| {
            exec.scoped(1, |_| {
                inside.store(true, Ordering::Release);
                while !release.load(Ordering::Acquire) {
                    std::hint::spin_loop();
                }
            })
            .expect("holder");
        });

        while !inside.load(Ordering::Acquire) {
            std::hint::spin_loop();
        }

        for _ in 0..32 {
            scope.spawn(|| {
                exec.scoped(1, |_| {}).expect("waiter");
            });
        }

        while published_waiters() < 32 {
            std::hint::spin_loop();
        }

        scope.spawn(|| exec.scoped(1, |_| {}).expect("overflow"));
        scope.spawn(|| exec.scoped(1, |_| {}).expect("later overflow"));

        while TABLE_PARKS.load(Ordering::Acquire) < 2 {
            std::hint::spin_loop();
        }

        release.store(true, Ordering::Release);
    });
}
