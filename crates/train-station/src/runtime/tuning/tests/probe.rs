//! Probe: an outer Tuning-priority grant governs the nested production launches an
//! ordinary dispatch makes, without waiting for its own resources.
//!
//! Dispatch and kernels take hardcoded `Production` sub-grants. Wrapping a whole trial
//! in one Tuning grant is sound only if those sub-grants (1) never wait for the outer
//! grant's resources, (2) leave the outer priority governing admission against other
//! owners, and (3) respect the per-client worker limit.

#![cfg(feature = "parallel")]

use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::thread;
use std::time::Duration;

use crate::Tensor;
use crate::runtime::tests::executor_tests::support::{deadline, isolate, isolated, production};
use crate::runtime::{
    AdmissionPriority, AdmissionRequest, BuiltinCpuProvider, CpuExecutionOptions, CpuExecutor,
    Runtime,
};

const ELEMENTS: usize = 1 << 20;

fn runtime_on(executor: &Arc<CpuExecutor>, workers: Option<u32>) -> Runtime {
    let mut builder = Runtime::builder()
        .install(BuiltinCpuProvider)
        .expect("builtin")
        .cpu_executor(Arc::clone(executor));

    if let Some(workers) = workers {
        builder = builder.cpu_execution(CpuExecutionOptions::new().with_max_workers(workers));
    }

    builder.build().expect("runtime")
}

/// One ordinary add of two large tensors; returns the recorded worker counts.
fn ordinary_add(runtime: &Runtime) -> Vec<u32> {
    runtime.enter(|| {
        let left = Tensor::from_slice(&vec![1.0f32; ELEMENTS]).expect("left");
        let right = Tensor::from_slice(&vec![2.0f32; ELEMENTS]).expect("right");
        let sum = runtime.with_dispatch_trace(8, || {
            let sum = left.add(&right).expect("add");
            sum.to_vec::<f32>().expect("values")
        });

        assert!(sum.iter().all(|value| *value == 3.0));

        let workers = runtime
            .selected_paths()
            .iter()
            .map(|path| path.workers())
            .collect();
        runtime.clear_selected_paths();
        workers
    })
}

#[test]
fn a_tuning_grant_runs_an_ordinary_dispatch_on_its_own_permits() {
    const PROBE: &str = "probe_nested";
    const EXACT: &str = "runtime::tuning::tests::probe::a_tuning_grant_runs_an_ordinary_dispatch_on_its_own_permits";
    if !isolated(PROBE) {
        isolate(PROBE, EXACT, Some("0,1,2,3"));
        return;
    }

    let (team, active_inside, active_during, workers) = deadline(20_000, || {
        let executor = Arc::new(
            CpuExecutor::try_new(CpuExecutionOptions::new().with_max_workers(4)).expect("executor"),
        );
        let runtime = runtime_on(&executor, None);
        let request = AdmissionRequest::new(
            runtime.cpu_client(),
            CpuExecutor::process_capacity(),
            AdmissionPriority::Tuning,
        );

        let (team, active_inside, active_during, workers) = executor
            .scoped_with(request, |grant| {
                let inside = CpuExecutor::process_active();
                let workers = ordinary_add(&runtime);
                (
                    grant.team_size(),
                    inside,
                    CpuExecutor::process_active(),
                    workers,
                )
            })
            .expect("tuning grant");
        assert_eq!(CpuExecutor::process_active(), 0, "outer grant released");
        (team, active_inside, active_during, workers)
    });

    assert!(team >= 1);
    assert_eq!(
        active_inside, active_during,
        "nested launches took no permit of their own"
    );
    assert!(
        workers.iter().all(|count| *count as usize <= team),
        "nested team {workers:?} exceeds the outer team {team}"
    );
    assert!(
        team == 1 || workers.iter().any(|count| *count > 1),
        "the nested launch used the outer team: {workers:?} of {team}"
    );
}

#[test]
fn the_outer_tuning_priority_yields_to_a_production_waiter() {
    const PROBE: &str = "probe_priority";
    const EXACT: &str =
        "runtime::tuning::tests::probe::the_outer_tuning_priority_yields_to_a_production_waiter";
    if !isolated(PROBE) {
        isolate(PROBE, EXACT, Some("0,1"));
        return;
    }

    let executor = Arc::new(
        CpuExecutor::try_new(CpuExecutionOptions::new().with_max_workers(2)).expect("executor"),
    );
    let capacity = CpuExecutor::process_capacity();
    assert_eq!(capacity, 2, "the probe needs a two-permit process");
    let hold = Arc::new(std::sync::Barrier::new(capacity + 1));
    let entered = Arc::new(AtomicUsize::new(0));
    let order = Arc::new(AtomicUsize::new(0));
    let production_rank = Arc::new(AtomicUsize::new(usize::MAX));
    let tuning_rank = Arc::new(AtomicUsize::new(usize::MAX));

    thread::scope(|scope| {
        for _ in 0..capacity {
            let executor = Arc::clone(&executor);
            let hold = Arc::clone(&hold);
            let entered = Arc::clone(&entered);

            scope.spawn(move || {
                executor
                    .scoped(1, |_| {
                        entered.fetch_add(1, Ordering::AcqRel);
                        hold.wait();
                    })
                    .expect("holder");
            });
        }

        while entered.load(Ordering::Acquire) < capacity {
            thread::yield_now();
        }

        // The Tuning request arrives first and must still wait behind the later
        // production request, and its nested sub-grant must not jump the queue.
        let tuner = Arc::clone(&executor);
        let rank = Arc::clone(&order);
        let slot = Arc::clone(&tuning_rank);
        scope.spawn(move || {
            let request =
                AdmissionRequest::new(crate::runtime::ClientId::HOME, 1, AdmissionPriority::Tuning);
            tuner
                .scoped_with(request, |_| {
                    slot.store(rank.fetch_add(1, Ordering::AcqRel), Ordering::Release);
                    tuner
                        .scoped_with(production(crate::runtime::ClientId::HOME, 1), |_| {})
                        .expect("nested production launch");
                })
                .expect("tuning");
        });

        thread::sleep(Duration::from_millis(100));
        let producer = Arc::clone(&executor);
        let rank = Arc::clone(&order);
        let slot = Arc::clone(&production_rank);
        scope.spawn(move || {
            producer
                .scoped_with(production(crate::runtime::ClientId::HOME, 1), |_| {
                    slot.store(rank.fetch_add(1, Ordering::AcqRel), Ordering::Release);
                })
                .expect("production");
        });

        thread::sleep(Duration::from_millis(100));
        assert_eq!(
            order.load(Ordering::Acquire),
            0,
            "both wait for the holders"
        );
        hold.wait();
    });

    assert_eq!(production_rank.load(Ordering::Acquire), 0);
    assert_eq!(tuning_rank.load(Ordering::Acquire), 1);
    assert_eq!(CpuExecutor::process_active(), 0);
}

#[test]
fn a_tuning_grant_respects_the_per_client_worker_limit() {
    const PROBE: &str = "probe_limit";
    const EXACT: &str =
        "runtime::tuning::tests::probe::a_tuning_grant_respects_the_per_client_worker_limit";
    if !isolated(PROBE) {
        isolate(PROBE, EXACT, Some("0,1,2,3"));
        return;
    }

    let (team, workers) = deadline(20_000, || {
        let executor = Arc::new(
            CpuExecutor::try_new(CpuExecutionOptions::new().with_max_workers(4)).expect("executor"),
        );
        let runtime = runtime_on(&executor, Some(1));
        let request = AdmissionRequest::new(runtime.cpu_client(), 4, AdmissionPriority::Tuning);
        executor
            .scoped_with(request, |grant| (grant.team_size(), ordinary_add(&runtime)))
            .expect("limited tuning grant")
    });

    assert_eq!(team, 1, "the client limit caps the tuning request");
    assert!(workers.iter().all(|count| *count == 1), "{workers:?}");
}
