use std::cell::UnsafeCell;
use std::ptr;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::thread;

use super::{PARK_GATE, RankJob, rank_trampoline, wait_remaining};
use crate::runtime::tests::support::isolate_quiet_process;

fn noop(_: usize) {}

#[test]
fn ranked_and_serial_callbacks_reuse_worker_slots_with_live_provenance() {
    use crate::runtime::executor::workers::WorkerSet;
    use crate::runtime::{CpuExecutionOptions, CpuExecutor};

    let executor = CpuExecutor::try_new(CpuExecutionOptions::new().with_max_workers(1)).unwrap();
    let state = &executor.inner;
    state.ensure_index(0).expect("helper");
    let owner = thread::current().id();
    let mut workers = WorkerSet::empty();
    workers.insert(0);

    for phase in 0..3 {
        let count = AtomicUsize::new(0);
        state
            .publish(workers, |rank| {
                assert_eq!(rank, 0);
                assert_ne!(thread::current().id(), owner);
                count.fetch_add(phase + 1, Ordering::Relaxed);
            })
            .expect("ranked callback");
        assert_eq!(count.load(Ordering::Relaxed), phase + 1);

        let value = Box::new(phase);
        let (value, worker) = state
            .place_once(workers, move || (value, thread::current().id()))
            .expect("serial callback");
        assert_eq!(*value, phase);
        assert_ne!(worker, owner);
    }

    // Exercise the real owner's join before exclusive state destruction.
    drop(executor);
}

#[test]
fn completion_after_the_recheck_unparks_without_a_timeout() {
    const FLAG: &str = "TS_PARK_OWNER";
    const EXACT: &str = "runtime::executor::worker_loop::tests::completion_after_the_recheck_unparks_without_a_timeout";
    if isolate_quiet_process(FLAG, EXACT) {
        return;
    }

    let job: RankJob<fn(usize)> = RankJob {
        body: noop,
        remaining: AtomicUsize::new(1),
        panicked: AtomicBool::new(false),
        panic_slot: UnsafeCell::new(None),
        owner: thread::current(),
    };
    let job_ptr = ptr::from_ref(&job).cast::<()>() as usize;
    PARK_GATE.store(1, Ordering::Release);

    let helper = thread::spawn(move || {
        while PARK_GATE.load(Ordering::Acquire) != 2 {
            std::hint::spin_loop();
        }
        // SAFETY: `job` stays on the owner stack until `wait_remaining` returns,
        // and this trampoline is the only other access. It runs during the gate,
        // after the owner has rechecked `remaining` and before `park`.
        unsafe { rank_trampoline::<fn(usize)>(job_ptr as *const (), 0) };
        PARK_GATE.store(0, Ordering::Release);
    });

    wait_remaining(&job.remaining, 0);
    helper.join().expect("helper");

    assert_eq!(job.remaining.load(Ordering::Acquire), 0);
}

#[test]
fn optimistic_spinning_is_bounded_and_yields_to_ready_work_or_stop() {
    use super::{SPIN_HINTS, spin_before_park};
    use crate::runtime::executor::state::ExecutorState;
    use crate::runtime::executor::workers::{DormantSpec, SLOT_EMPTY, SLOT_READY};
    use crate::runtime::{CpuExecutionOptions, HardwareProfile};

    const FLAG: &str = "TS_B3G_SPIN_BOUNDS";
    const EXACT: &str = "runtime::executor::worker_loop::tests::optimistic_spinning_is_bounded_and_yields_to_ready_work_or_stop";
    if isolate_quiet_process(FLAG, EXACT) {
        return;
    }

    for budget in [0, 64, 256, 1024] {
        let state = ExecutorState::dormant(DormantSpec {
            options: CpuExecutionOptions::new().with_spin_iterations(budget),
            profile: HardwareProfile::detect(),
            slots: 1,
            cap: 1,
            persistent: 0,
        })
        .unwrap();
        let worker = &state.workers[0];

        SPIN_HINTS.store(0, Ordering::Relaxed);
        assert!(!spin_before_park(&state, worker));
        assert_eq!(SPIN_HINTS.load(Ordering::Relaxed), usize::from(budget));

        if budget == 0 {
            continue;
        }

        SPIN_HINTS.store(0, Ordering::Relaxed);
        worker.slot_state.store(SLOT_READY, Ordering::Release);
        assert!(spin_before_park(&state, worker));
        assert_eq!(SPIN_HINTS.load(Ordering::Relaxed), 0);
        assert_eq!(worker.slot_state.load(Ordering::Acquire), SLOT_READY);

        worker.slot_state.store(SLOT_EMPTY, Ordering::Release);
        worker.retire.store(true, Ordering::Release);
        assert!(spin_before_park(&state, worker));
        assert_eq!(SPIN_HINTS.load(Ordering::Relaxed), 0);
    }
}

#[cfg(feature = "validation")]
#[test]
fn each_spin_budget_completes_fresh_work_after_idle_and_joins_on_shutdown() {
    use crate::runtime::{CpuExecutionOptions, CpuExecutor};

    const FLAG: &str = "TS_B3G_SPIN_PROGRESS";
    const EXACT: &str = "runtime::executor::worker_loop::tests::each_spin_budget_completes_fresh_work_after_idle_and_joins_on_shutdown";
    if isolate_quiet_process(FLAG, EXACT) {
        return;
    }

    for budget in [0, 64, 256, 1024] {
        let executor = CpuExecutor::isolated(
            CpuExecutionOptions::new()
                .with_max_workers(2)
                .with_spin_iterations(budget),
        )
        .unwrap();
        let completed = AtomicUsize::new(0);

        for _ in 0..2 {
            executor
                .scoped(2, |grant| {
                    assert_eq!(grant.team_size(), 2);
                    grant
                        .run(|_| {
                            completed.fetch_add(1, Ordering::Relaxed);
                        })
                        .unwrap();
                })
                .unwrap();
            thread::sleep(std::time::Duration::from_millis(10));
        }

        assert_eq!(completed.load(Ordering::Relaxed), 4);
        drop(executor);
    }
}
