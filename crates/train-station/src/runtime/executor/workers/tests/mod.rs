use super::*;

#[test]
fn caller_panic_drains_worker_slots_before_returning() {
    if crate::runtime::tests::support::isolate_quiet_process(
        "TS_REVIEW_SLOT_DRAIN",
        "runtime::executor::workers::tests::caller_panic_drains_worker_slots_before_returning",
    ) {
        return;
    }

    let state = ExecutorState::dormant(DormantSpec {
        options: CpuExecutionOptions::new(),
        profile: HardwareProfile::detect(),
        slots: 1,
        cap: 1,
        persistent: 0,
    })
    .unwrap();

    let worker = &state.workers[0];
    worker.ready.store(true, Ordering::Release);
    worker.life.store(LIFE_LIVE, Ordering::SeqCst);

    let mut workers = WorkerSet::empty();
    workers.insert(0);

    let (finished, completion) = std::sync::mpsc::channel();
    let (release, retirement) = std::sync::mpsc::channel();
    let (returned, result) = std::sync::mpsc::channel();

    thread::scope(|scope| {
        scope.spawn(move || {
            while worker.slot_state.load(Ordering::Acquire) != SLOT_READY {
                thread::yield_now();
            }

            worker.slot_state.store(SLOT_BUSY, Ordering::Release);
            let pointer = worker.slot_job.load(Ordering::Acquire);
            let run = worker.slot_run.load(Ordering::Acquire);

            // SAFETY: publish_ranked stored this trampoline and live RankJob;
            // its RankWait joins this invocation. No job access follows `run`.
            unsafe {
                let run = std::mem::transmute::<*mut (), RankFn>(run);
                run(pointer, 1);
            }

            finished.send(()).unwrap();
            retirement.recv().unwrap();
            worker.slot_job.store(ptr::null_mut(), Ordering::Release);
            worker.slot_state.store(SLOT_EMPTY, Ordering::Release);
        });

        let state = &state;
        scope.spawn(move || {
            let panic = catch_unwind(AssertUnwindSafe(|| {
                state.publish_ranked(RankPublish {
                    workers,
                    rank_base: 1,
                    caller_rank0: true,
                    body: |rank| {
                        if rank == 0 {
                            panic!("caller failure");
                        }
                    },
                })
            }));
            returned.send(panic.is_err()).unwrap();
        });

        completion.recv().unwrap();
        let premature = result.recv_timeout(std::time::Duration::from_millis(30));
        release.send(()).unwrap();

        assert!(
            matches!(premature, Err(std::sync::mpsc::RecvTimeoutError::Timeout)),
            "caller returned before the worker slot retired"
        );
        assert!(result.recv().unwrap());
    });
}

#[test]
fn caller_runs_every_rank_no_helper_started() {
    let state = ExecutorState::dormant(DormantSpec {
        options: CpuExecutionOptions::new(),
        profile: HardwareProfile::detect(),
        slots: 3,
        cap: 3,
        persistent: 0,
    })
    .unwrap();

    // Live slots with no thread behind them: helpers that never wake.
    let mut workers = WorkerSet::empty();
    for index in 0..3 {
        state.workers[index].ready.store(true, Ordering::Release);
        state.workers[index].life.store(LIFE_LIVE, Ordering::SeqCst);
        workers.insert(index);
    }

    let caller = thread::current().id();
    // One bit per rank; the caller runs them one at a time, in rank order.
    let ranks = AtomicUsize::new(0);
    state
        .publish_ranked(RankPublish {
            workers,
            rank_base: 1,
            caller_rank0: true,
            body: |rank| {
                assert_eq!(thread::current().id(), caller);
                let before = ranks.fetch_or(1usize << rank, Ordering::AcqRel);
                assert_eq!(before, (1usize << rank) - 1);
            },
        })
        .unwrap();

    assert_eq!(ranks.load(Ordering::Acquire), 0b1111);
    for index in 0..3 {
        let slot = state.workers[index].slot_state.load(Ordering::Acquire);
        assert_eq!(slot, SLOT_EMPTY);
    }
}

/// # Safety
/// `job` points at a live `AtomicBool` that outlives this call; the worker is its only writer.
unsafe fn mark_job(job: *const (), _rank: usize) {
    // SAFETY: `publish` stored the flag pointer, and the owner reads it only
    // after this store. The worker is the only writer.
    unsafe { &*job.cast::<AtomicBool>() }.store(true, Ordering::Release);
}

#[test]
fn published_job_and_shutdown_unpark_a_parked_worker() {
    const FLAG: &str = "TS_PARK_WORKER";
    const EXACT: &str =
        "runtime::executor::workers::tests::published_job_and_shutdown_unpark_a_parked_worker";
    if crate::runtime::tests::support::isolate_quiet_process(FLAG, EXACT) {
        return;
    }

    let state = Arc::new(
        ExecutorState::dormant(DormantSpec {
            options: CpuExecutionOptions::new(),
            profile: HardwareProfile::detect(),
            slots: 1,
            cap: 1,
            persistent: 0,
        })
        .unwrap(),
    );
    state.workers[0].life.store(LIFE_LIVE, Ordering::SeqCst);
    let hit = AtomicBool::new(false);
    let state_ptr = StatePtr(Arc::as_ptr(&state));
    let gate = &super::super::worker_loop::PARK_GATE;
    gate.store(1, Ordering::Release);

    let handle = thread::spawn(move || {
        // SAFETY: `state_ptr` is the Arc's address and the Arc stays alive until join.
        let state = unsafe { &*state_ptr.0 };
        // SAFETY: this thread owns the cell until `worker_main`; unpark runs
        // after the gate, which is after this store.
        unsafe { *state.workers[0].thread.get() = Some(thread::current()) };
        super::super::worker_loop::worker_main(state_ptr, 0);
    });

    while gate.load(Ordering::Acquire) != 2 {
        std::hint::spin_loop();
    }

    let worker = &state.workers[0];
    worker.slot_job.store(
        ptr::from_ref(&hit).cast::<()>().cast_mut(),
        Ordering::Relaxed,
    );
    worker
        .slot_run
        .store(mark_job as *mut (), Ordering::Relaxed);
    worker.slot_state.store(SLOT_READY, Ordering::Release);
    worker.wake.fetch_add(1, Ordering::Release);
    state.unpark(0);

    // `1` releases the first hold and arms the post-job park.
    gate.store(1, Ordering::Release);
    while gate.load(Ordering::Acquire) != 2 {
        std::hint::spin_loop();
    }

    assert!(
        hit.load(Ordering::Acquire),
        "job ran without the publish unpark"
    );

    state.shutdown.store(true, Ordering::Release);
    worker.retire.store(true, Ordering::Release);
    worker.wake.fetch_add(1, Ordering::Release);
    state.unpark_owned(0);
    gate.store(0, Ordering::Release);

    handle.join().expect("worker");
}
