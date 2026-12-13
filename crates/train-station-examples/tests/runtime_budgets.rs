//! Runtime budgets through the public API, the contracts `runtime_configuration` and `threads`
//! rely on: an application sharing one CPU budget with library execution never widens it, forks
//! share one hard memory pool whose idle trim drains it, and threads with their own owners share
//! one CPU budget and each drain. Every figure is a pool account, plan-cache statistic, worker
//! count or exact value; no clock or RSS is read.
mod support;

use std::sync::Arc;
use std::thread;

use train_station::memory::MemoryPolicy;
use train_station::runtime::{CpuExecutionOptions, CpuExecutor, CpuThreading};
use train_station::{BuiltinCpuProvider, ErrorKind, Runtime, RuntimeBuilder, Tensor};

use support::values;

const MIB: usize = 1 << 20;
/// One mebibyte of `f32`.
const ELEMENTS: usize = MIB / 4;

fn build(builder: RuntimeBuilder) -> Runtime {
    builder
        .install(BuiltinCpuProvider)
        .unwrap()
        .build()
        .unwrap()
}

/// `matmul + add + relu` over square inputs: every element is exactly `2n + 1`.
fn chain_is_exact(runtime: &Runtime, edge: usize) -> bool {
    runtime.enter(|| {
        let left = Tensor::full(&[edge, edge], 1.0f32).unwrap();
        let right = Tensor::full(&[edge, edge], 2.0f32).unwrap();
        let out = left
            .matmul(&right)
            .unwrap()
            .add(&left)
            .unwrap()
            .relu()
            .unwrap();
        out.eval().unwrap();

        let expected = (2 * edge + 1) as f32;
        values(&out).iter().all(|value| *value == expected)
    })
}

/// Evaluated tensors of one mebibyte each, all live until the vector drops.
fn burst(runtime: &Runtime, count: usize) -> Vec<Tensor> {
    runtime.enter(|| {
        (0..count)
            .map(|_| {
                let tensor = Tensor::full(&[ELEMENTS], 1.0f32).unwrap();
                tensor.eval().unwrap();
                tensor
            })
            .collect()
    })
}

fn allocation_is_refused(runtime: &Runtime) -> bool {
    let refused = runtime
        .enter(|| Tensor::full(&[ELEMENTS], 1.0f32).and_then(|tensor| tensor.eval().map(|_| ())));

    refused.expect_err("over the hard cap").kind() == ErrorKind::Allocation
}

/// Library execution and an application's own caller-only client on one two-worker budget.
fn shared_budget_client(executor: &Arc<CpuExecutor>, options: CpuExecutionOptions) -> usize {
    let runtime = build(
        Runtime::builder()
            .cpu_executor(Arc::clone(executor))
            .cpu_execution(options),
    );
    let mut exact_rounds = 0;

    for round in 0..12 {
        // Narrowing is live: the next call plans under the new ceiling, no rebuild.
        if round == 6 {
            let narrowed = CpuExecutionOptions::new().with_max_workers(1);
            runtime.reconfigure_cpu_execution(&narrowed).unwrap();
            assert_eq!(executor.client_worker_limit(runtime.cpu_client()), 1);
        }
        exact_rounds += usize::from(chain_is_exact(&runtime, 64 + 8 * (round % 3)));
    }

    exact_rounds
}

#[test]
fn an_application_sharing_its_cpu_budget_never_widens_it_and_leaves_it_reusable() {
    let budget = CpuExecutionOptions::new().with_max_workers(2);
    let executor = Arc::new(CpuExecutor::try_new(budget.clone()).unwrap());

    let (library, application) = thread::scope(|scope| {
        let library = scope.spawn(|| shared_budget_client(&executor, budget.clone()));
        let application = scope.spawn(|| {
            let caller_only = budget.clone().with_threading(CpuThreading::CallerOnly);
            shared_budget_client(&executor, caller_only)
        });

        (library.join().unwrap(), application.join().unwrap())
    });

    assert_eq!((library, application), (12, 12), "every round is exact");
    assert_eq!(executor.worker_capacity(), 2, "the budget never widens");
    assert!(executor.started_worker_count() <= executor.worker_capacity());

    // Both clients are gone; a new client still gets exact work inside the same budget.
    let later = build(
        Runtime::builder()
            .cpu_executor(Arc::clone(&executor))
            .cpu_execution(budget),
    );
    assert!(executor.client_worker_limit(later.cpu_client()) <= 2);
    assert!(chain_is_exact(&later, 64));
    assert_eq!(executor.worker_capacity(), 2);
}

#[test]
fn changing_concurrent_requests_stay_within_the_pool_and_drain_on_trim_and_teardown() {
    let (cap, ready) = (8 * MIB, 2 * MIB);
    let (plan_entries, plan_bytes) = (2, 4 * MIB);
    let parent = build(
        Runtime::builder()
            .cpu_execution(CpuExecutionOptions::new().with_max_workers(1))
            .memory_policy(MemoryPolicy::bounded(cap, ready).unwrap())
            .plan_cache_limit(plan_entries, plan_bytes),
    );
    let edges = [16, 24, 32, 40, 48];

    // Owner churn: three forks per round share one hard pool; sizes change every round.
    for round in 0..6 {
        let forks: Vec<Runtime> = (0..3).map(|_| parent.fork()).collect();
        let live: Vec<Vec<Tensor>> = forks
            .iter()
            .enumerate()
            .map(|(index, fork)| burst(fork, 1 + (round + index) % 2))
            .collect();

        let stats = parent.memory_stats();
        assert!(stats.backing_charge() <= cap, "round {round} live charge");

        for (index, fork) in forks.iter().enumerate() {
            assert!(chain_is_exact(fork, edges[(round + index) % edges.len()]));
            let plans = fork.plan_cache_stats();
            assert!(plans.entries <= plan_entries && plans.retained_bytes <= plan_bytes);
        }
        drop(live);

        // Released blocks are retained within the ready budget, nothing is still live.
        let stats = parent.memory_stats();
        assert_eq!(stats.requested_live_bytes(), 0, "round {round} drained");
        assert!(stats.cached_charge() <= ready && stats.backing_charge() <= cap);
    }

    // The hard cap is shared by every owner: the last reservation is refused, live data intact.
    let (first, second) = (parent.fork(), parent.fork());
    let (held_first, held_second) = (burst(&first, 4), burst(&second, 4));
    assert_eq!(parent.memory_stats().backing_charge(), cap);
    assert!(allocation_is_refused(&first));
    assert!(held_second.iter().all(|tensor| values(tensor)[0] == 1.0));
    drop((held_first, held_second));

    // Idle trim retires every ready block; owners dropping leaves no plan or live bytes behind.
    drop((first, second));
    parent.trim_memory();
    let stats = parent.memory_stats();
    assert_eq!(
        (stats.backing_charge(), stats.cached_charge()),
        (0, 0),
        "idle trim"
    );
    assert_eq!(stats.requested_live_bytes(), 0);
    assert_eq!(parent.plan_cache_stats().entries, 0);
}

#[test]
fn concurrent_threads_with_their_own_owners_share_one_cpu_budget_and_each_drain() {
    let executor =
        Arc::new(CpuExecutor::try_new(CpuExecutionOptions::new().with_max_workers(2)).unwrap());
    let cap = 4 * MIB;

    let drained: Vec<(bool, usize, usize)> = thread::scope(|scope| {
        let handles: Vec<_> = [24usize, 40, 56]
            .into_iter()
            .map(|edge| {
                let executor = Arc::clone(&executor);
                scope.spawn(move || {
                    let runtime = build(
                        Runtime::builder()
                            .cpu_executor(executor)
                            .cpu_execution(CpuExecutionOptions::new().with_max_workers(2))
                            .memory_policy(MemoryPolicy::bounded(cap, MIB).unwrap()),
                    );
                    let exact = (0..8).all(|_| chain_is_exact(&runtime, edge));
                    drop(burst(&runtime, 3));
                    runtime.trim_memory();

                    let stats = runtime.memory_stats();
                    (exact, stats.requested_live_bytes(), stats.backing_charge())
                })
            })
            .collect();

        handles
            .into_iter()
            .map(|handle| handle.join().unwrap())
            .collect()
    });

    assert!(
        drained.iter().all(|state| *state == (true, 0, 0)),
        "{drained:?}"
    );
    assert_eq!(executor.worker_capacity(), 2);
}
