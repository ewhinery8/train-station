use std::sync::Arc;
#[cfg(feature = "parallel")]
use std::sync::atomic::{AtomicUsize, Ordering};
use std::thread;

use super::support::*;
use crate::error::ErrorKind;
use crate::runtime::{CpuExecutionOptions, CpuExecutor};

#[cfg(feature = "parallel")]
#[test]
fn missing_selected_worker_cannot_publish_success() {
    let exec = crate::runtime::executor::state::ExecutorState::dormant(
        crate::runtime::executor::workers::DormantSpec {
            options: CpuExecutionOptions::new().with_max_workers(1),
            profile: crate::runtime::HardwareProfile::detect(),
            slots: 1,
            cap: 1,
            persistent: 0,
        },
    )
    .expect("dormant");

    let mut selected = crate::runtime::admission::worker_set::WorkerSet::empty();
    selected.insert(0);
    let calls = AtomicUsize::new(0);

    let error = exec
        .publish(selected, |_| {
            calls.fetch_add(1, Ordering::Relaxed);
        })
        .expect_err("unstarted selected rank must fail");
    assert_eq!(error.kind(), ErrorKind::Execution);
    assert_eq!(calls.load(Ordering::Relaxed), 0);
}

#[test]
#[cfg(feature = "parallel")]
fn spawn_failure_rolls_back() {
    if crate::runtime::tests::support::isolate_quiet_process(
        "TS_STEP75_SPAWN",
        "runtime::tests::executor_tests::pins::spawn_failure_rolls_back",
    ) {
        return;
    }
    let exec =
        CpuExecutor::try_new(CpuExecutionOptions::new().with_max_workers(2)).expect("executor");

    exec.inject_spawn_failure(true);
    let error = exec
        .scoped(2, |grant| grant.run(|_| {}).expect("run"))
        .expect_err("spawn");
    assert_eq!(error.kind(), ErrorKind::Execution);

    exec.inject_spawn_failure(false);
    exec.scoped(1, |grant| grant.run(|_| {}).expect("recovered"))
        .expect("serial recovered");
}

#[test]
#[cfg(feature = "parallel")]
fn required_pin_failure_does_not_admit() {
    if crate::runtime::tests::support::isolate_quiet_process(
        "TS_STEP75_PINFAIL",
        "runtime::tests::executor_tests::pins::required_pin_failure_does_not_admit",
    ) {
        return;
    }
    use crate::runtime::AffinityPolicy;

    let built = CpuExecutor::try_new(
        CpuExecutionOptions::new()
            .with_max_workers(2)
            .with_affinity(AffinityPolicy::Required),
    );
    let Ok(exec) = built else {
        return;
    };

    exec.inject_pin_failure(true);
    let error = exec
        .scoped(2, |grant| grant.run(|_| {}).expect("run"))
        .expect_err("pin");
    assert_eq!(error.kind(), ErrorKind::Catalog);
    exec.inject_pin_failure(false);
}

#[test]
fn private_teardown_joins() {
    let isolated = CpuExecutor::isolated(CpuExecutionOptions::new().with_max_workers(1));
    match isolated {
        Ok(exec) => {
            exec.scoped(1, |grant| grant.run(|_| {}).expect("work"))
                .expect("scoped");
            drop(exec);
        }
        Err(error) => assert_eq!(error.kind(), ErrorKind::Catalog),
    }
}

#[test]
fn sequential_grant_run_is_exclusive() {
    let exec =
        CpuExecutor::try_new(CpuExecutionOptions::new().with_max_workers(2)).expect("executor");
    exec.scoped(2, |grant| {
        grant.run(|_| {}).expect("first");
        grant.run(|_| {}).expect("second")
    })
    .expect("scoped");
}

#[test]
fn concurrent_reduce_and_submit() {
    let exec = Arc::new(
        CpuExecutor::try_new(CpuExecutionOptions::new().with_max_workers(2)).expect("executor"),
    );

    deadline(3_000, {
        let exec = Arc::clone(&exec);
        move || {
            thread::scope(|scope| {
                let reducer = Arc::clone(&exec);
                scope.spawn(move || {
                    reducer.set_capacity(1).expect("reduce");
                    reducer.set_capacity(2).expect("grow");
                });
                for _ in 0..8 {
                    let exec = Arc::clone(&exec);
                    scope.spawn(move || {
                        exec.scoped(1, |grant| grant.run(|_| {}).expect("job"))
                            .expect("submit");
                    });
                }
            });
        }
    });
}

#[test]
#[cfg(feature = "parallel")]
fn scratch_launch_failure_and_worker_panic_drain_before_rollback() {
    // Needs the whole process capacity: another test's persistent shared worker would
    // shrink it under a four-CPU view, so run in a fresh process.
    #[cfg(feature = "parallel")]
    if crate::runtime::tests::support::isolate_quiet_process(
        "TS_R1002A_SCRATCH",
        "runtime::tests::executor_tests::pins::scratch_launch_failure_and_worker_panic_drain_before_rollback",
    ) {
        return;
    }
    use std::panic::{AssertUnwindSafe, catch_unwind};

    use crate::memory::{AllocationRequest, Pool, RipTrack};
    use crate::plan::scratch::{Request, RequestDisposition, ScratchPlan};
    use crate::{DeviceInstance, MemoryPolicy};

    let pool = Pool::from_policy(MemoryPolicy::bounded(4096, 0).unwrap());
    let escaping = pool
        .checkout_unique(&AllocationRequest {
            kind: crate::runtime::MemoryKind::Host,
            bytes: 64,
            alignment: 64,
            device: DeviceInstance::HOST_CPU,
        })
        .unwrap()
        .into_lease();
    let before = pool.memory_stats();

    let plan = ScratchPlan::new(
        &[Request {
            disposition: RequestDisposition::PrivateScratch,
            bytes: 64,
            alignment: 64,
            first: 0,
            last: 1,
        }; 2],
    )
    .unwrap();

    let exec = CpuExecutor::isolated(CpuExecutionOptions::new().with_max_workers(2)).unwrap();

    {
        let _frame = RipTrack::acquire(&plan, &pool, DeviceInstance::HOST_CPU).unwrap();
        exec.inject_spawn_failure(true);
        assert!(exec.scoped(2, |grant| grant.run(|_| {})).is_err());
        exec.inject_spawn_failure(false);
    }

    assert_eq!(pool.memory_stats(), before);

    let completed = AtomicUsize::new(0);
    let frame = RipTrack::acquire(&plan, &pool, DeviceInstance::HOST_CPU).unwrap();

    let panicked = catch_unwind(AssertUnwindSafe(|| {
        exec.scoped(2, |grant| {
            grant.run(|rank| {
                // SAFETY: each rank has its own disjoint 64-byte region; no pointer
                // escapes, and scoped executor drains all accesses on unwind.
                let (ptr, length) = unsafe { frame.region(rank) }.unwrap();
                // SAFETY: exclusive bounded raw writes initialize this rank's span.
                unsafe {
                    ptr.write_bytes(0x5a, length);
                }
                completed.fetch_add(1, Ordering::Relaxed);
                assert_ne!(rank, 0, "forced scratch reader panic");
            })
        })
        .unwrap()
        .unwrap();
    }));

    assert!(panicked.is_err());
    assert_eq!(completed.load(Ordering::Relaxed), 2);

    drop(frame);
    assert_eq!(pool.memory_stats(), before);
    assert_eq!(escaping.capacity(), 64);
}
