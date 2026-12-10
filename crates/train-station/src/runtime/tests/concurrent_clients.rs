//! Concurrent, nested and shrinking-capacity clients on one shared executor (R06.05).

use std::panic::{AssertUnwindSafe, catch_unwind};
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::thread;

use super::super::{BuiltinCpuProvider, CpuExecutionOptions, CpuExecutor, CpuThreading, Runtime};
use crate::tensor::Tensor;

const EXTENT: usize = 192;
const ROUNDS: usize = 6;

fn runtime(executor: &Arc<CpuExecutor>, options: CpuExecutionOptions) -> Runtime {
    Runtime::builder()
        .cpu_executor(Arc::clone(executor))
        .cpu_execution(options)
        .dispatch_trace_limit(64)
        .install(BuiltinCpuProvider)
        .expect("builtin")
        .build()
        .expect("runtime")
}

fn ceiling(workers: u32) -> CpuExecutionOptions {
    CpuExecutionOptions::new().with_max_workers(workers)
}

fn serial(workers: u32) -> CpuExecutionOptions {
    ceiling(workers).with_threading(CpuThreading::CallerOnly)
}

/// Fractional operands so a changed reduction order would change the bits.
fn operands() -> (Tensor, Tensor) {
    let left = Tensor::from_iter(
        (0..EXTENT * EXTENT).map(|index| (index % 13) as f32 * 0.37 - 1.1),
        &[EXTENT, EXTENT],
    )
    .unwrap();
    let right = Tensor::from_iter(
        (0..EXTENT * EXTENT).map(|index| (index % 11) as f32 * 0.29 + 0.3),
        &[EXTENT, EXTENT],
    )
    .unwrap();

    (left, right)
}

/// Product bits followed by the total's bits, from the current runtime.
fn product_and_total() -> Vec<u32> {
    let (left, right) = operands();
    let product = left.matmul(&right).unwrap();
    let mut bits: Vec<u32> = product
        .to_vec::<f32>()
        .unwrap()
        .iter()
        .map(|value| value.to_bits())
        .collect();
    bits.push(product.sum().unwrap().to_vec::<f32>().unwrap()[0].to_bits());

    bits
}

fn widest(runtime: &Runtime) -> u32 {
    runtime
        .selected_paths()
        .iter()
        .map(|path| path.workers())
        .max()
        .expect("recorded paths")
}

#[test]
fn concurrent_clients_stay_exact_and_bounded_while_capacity_shrinks_and_grows() {
    const FLAG: &str = "TS_CONCURRENT_SHRINK";
    const EXACT: &str = "runtime::tests::concurrent_clients::concurrent_clients_stay_exact_and_bounded_while_capacity_shrinks_and_grows";
    if crate::runtime::tests::support::isolate_quiet_process(FLAG, EXACT) {
        return;
    }

    let executor = Arc::new(CpuExecutor::try_new(ceiling(4)).expect("executor"));
    let oracle = runtime(&executor, serial(1)).enter(product_and_total);
    let limits: [(u32, CpuExecutionOptions); 3] =
        [(4, ceiling(4)), (2, ceiling(2)), (1, serial(8))];
    let finished = AtomicUsize::new(0);

    let widths = thread::scope(|threads| {
        let callers: Vec<_> = limits
            .iter()
            .map(|(limit, options)| {
                let (executor, oracle, finished) = (&executor, &oracle, &finished);
                threads.spawn(move || {
                    let runtime = runtime(executor, options.clone());
                    for _ in 0..ROUNDS {
                        assert_eq!(&runtime.enter(product_and_total), oracle, "limit {limit}");
                    }
                    finished.fetch_add(1, Ordering::AcqRel);
                    widest(&runtime)
                })
            })
            .collect();

        // Capacity changes race the callers' admissions; outstanding grants drain.
        for capacity in [1, 3, 2, 4].into_iter().cycle() {
            if finished.load(Ordering::Acquire) == limits.len() {
                break;
            }
            executor.set_capacity(capacity).expect("capacity");
            thread::yield_now();
        }

        callers
            .into_iter()
            .map(|caller| caller.join().expect("caller"))
            .collect::<Vec<_>>()
    });

    for ((limit, _), width) in limits.iter().zip(&widths) {
        assert!(*width <= *limit, "limit {limit} ran {width} workers");
    }
    assert_eq!(widths[2], 1, "caller-only stays on the caller");
    assert_eq!(CpuExecutor::process_callers(), 0, "admission released");
    executor.set_capacity(4).expect("restore");
}

#[test]
fn nested_tensor_work_inside_a_held_grant_honors_the_inner_client() {
    const FLAG: &str = "TS_CONCURRENT_NESTED";
    const EXACT: &str = "runtime::tests::concurrent_clients::nested_tensor_work_inside_a_held_grant_honors_the_inner_client";
    if crate::runtime::tests::support::isolate_quiet_process(FLAG, EXACT) {
        return;
    }

    let executor = Arc::new(CpuExecutor::try_new(ceiling(4)).expect("executor"));
    let oracle = runtime(&executor, serial(1)).enter(product_and_total);
    let narrow = runtime(&executor, ceiling(2));
    let caller = runtime(&executor, serial(4));

    executor
        .scoped(4, |outer| {
            // The outer team of four is held; inner tensor work takes a sub-grant
            // bounded by its own client and finishes without waiting on the outer.
            assert_eq!(narrow.enter(product_and_total), oracle);
            assert_eq!(caller.enter(product_and_total), oracle);

            // Reconfiguration inside a scope is refused rather than waiting on it.
            assert!(executor.set_capacity(1).is_err());
            outer.run(|_| {}).expect("outer still runs its team");
        })
        .expect("outer scope");

    assert!(widest(&narrow) <= 2);
    assert_eq!(widest(&caller), 1);
    executor.set_capacity(1).expect("outside the scope");

    narrow.clear_selected_paths();
    assert_eq!(narrow.enter(product_and_total), oracle, "after shrinking");
    assert_eq!(widest(&narrow), 1, "grant follows the new capacity");
    drop((narrow, caller));
    assert_eq!(CpuExecutor::process_callers(), 0);
}

#[test]
fn a_failing_team_does_not_disturb_another_client_or_the_admission_budget() {
    const FLAG: &str = "TS_CONCURRENT_FAILURE";
    const EXACT: &str = "runtime::tests::concurrent_clients::a_failing_team_does_not_disturb_another_client_or_the_admission_budget";
    if crate::runtime::tests::support::isolate_quiet_process(FLAG, EXACT) {
        return;
    }

    let executor = Arc::new(CpuExecutor::try_new(ceiling(4)).expect("executor"));
    let failing = executor.register_client(ceiling(2)).expect("failing");
    let oracle = runtime(&executor, serial(1)).enter(product_and_total);
    let finished = AtomicUsize::new(0);

    thread::scope(|threads| {
        let steady = threads.spawn(|| {
            let runtime = runtime(&executor, ceiling(4));
            for _ in 0..ROUNDS {
                assert_eq!(runtime.enter(product_and_total), oracle);
            }
            finished.fetch_add(1, Ordering::AcqRel);
        });

        let failures = threads.spawn(|| {
            let request = super::super::AdmissionRequest::new(
                failing,
                2,
                super::super::AdmissionPriority::Production,
            );
            let mut failed = 0;

            while finished.load(Ordering::Acquire) == 0 {
                executor
                    .scoped_with(request, |grant| {
                        let outcome = catch_unwind(AssertUnwindSafe(|| {
                            grant.run(|rank| assert!(rank != 0, "injected rank failure"))
                        }));
                        failed += usize::from(outcome.is_err());

                        // The team is reusable after the failure.
                        grant.run(|_| {}).expect("reuse after failure");
                    })
                    .expect("scope");
            }

            failed
        });

        steady.join().expect("steady client");
        let failed = failures.join().expect("failing client");
        assert!(failed > 0, "the failing client ran at least once");
    });

    assert_eq!(CpuExecutor::process_callers(), 0);
    executor.unregister_client(failing).expect("release");
    assert_eq!(
        runtime(&executor, ceiling(4)).enter(product_and_total),
        oracle
    );
}
