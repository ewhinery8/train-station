//! Allocation failure and recovery, the serial schedule under forced one, two and four worker
//! teams, and output properties (detached rank-1 I64).
use train_station::kernel::DispatchMode;
use train_station::memory::MemoryPolicy;
use train_station::runtime::CpuExecutionOptions;
use train_station::{BuiltinCpuProvider, ErrorKind, I64_DTYPE, Runtime, Tensor};

use super::{KEY, definition, shuffle, values};

#[test]
fn zero_budget_runtime_fails_every_eval_and_a_fresh_runtime_recovers_the_exact_values() {
    let failing = Runtime::builder()
        .memory_policy(MemoryPolicy::bounded(0, 0).unwrap())
        .install(BuiltinCpuProvider)
        .unwrap()
        .build()
        .unwrap();

    for count in [4usize, 15, 100] {
        let delayed = failing.enter(|| Tensor::randperm(count, KEY)).unwrap();
        for _ in 0..3 {
            let error = delayed.eval().expect_err("allocation failure");
            assert_eq!(error.kind(), ErrorKind::Allocation);
        }

        assert_eq!(
            delayed.to_vec::<i64>().err().unwrap().kind(),
            ErrorKind::Allocation
        );

        // The same key on a runtime with room yields the definition's permutation.
        let recovered = Runtime::builder()
            .install(BuiltinCpuProvider)
            .unwrap()
            .build()
            .unwrap();
        let tensor = recovered.enter(|| Tensor::randperm(count, KEY)).unwrap();
        assert_eq!(tensor.to_vec::<i64>().unwrap(), definition(KEY, count));
    }
}

fn forced(workers: u32) -> Runtime {
    let schedule = match workers {
        1 => "serial-scalar-cleanup",
        2 => "team2-scalar-cleanup",
        _ => "team4-scalar-cleanup",
    };
    Runtime::builder()
        .cpu_execution(CpuExecutionOptions::new().with_max_workers(workers))
        .dispatch_trace_limit(4)
        .dispatch_mode(DispatchMode::force_schedule(
            ("randperm_cpu".to_string(), "splitmix-substreams-v1"),
            (schedule, workers),
        ))
        .install(BuiltinCpuProvider)
        .unwrap()
        .build()
        .unwrap()
}

#[test]
fn a_serial_schedule_never_partitions_and_forced_teams_are_declined() {
    // 66,049 elements exceed the partition threshold at which randint splits across teams.
    // Randperm declares one worker: the forced serial schedule runs one rank and the team
    // schedules are declined.
    let count = 66_049;
    let expected = definition(KEY, count);
    for workers in [1, 2, 4] {
        if !cfg!(feature = "parallel") && workers > 1 {
            continue;
        }
        let runtime = forced(workers);
        let outcome = runtime.enter(|| Tensor::randperm(count, KEY)).unwrap();

        if workers == 1 {
            assert_eq!(outcome.to_vec::<i64>().unwrap(), expected);
            let paths = runtime.selected_paths();
            assert!(!paths.is_empty());
            assert!(paths.iter().all(|path| path.workers() == 1));
        } else {
            // A forced team schedule lies outside the one-worker limit: it is declined as an
            // ineligible configuration and never runs partitioned.
            let error = outcome.to_vec::<i64>().err().unwrap();
            assert_eq!(error.kind(), ErrorKind::Catalog, "x{workers}");
            assert!(runtime.selected_paths().is_empty(), "x{workers}");
        }
    }
}

#[test]
fn worker_budgets_do_not_change_a_shifted_permutation() {
    let shifted = super::key(KEY.seed(), KEY.counter() + 12_345);
    let count = 20_011;
    let expected = values(count, shifted);
    assert_eq!(expected, definition(shifted, count));
    for workers in [1, 2, 4] {
        let runtime = Runtime::builder()
            .cpu_execution(CpuExecutionOptions::new().with_max_workers(workers))
            .install(BuiltinCpuProvider)
            .unwrap()
            .build()
            .unwrap();
        assert_eq!(
            runtime.enter(|| values(count, shifted)),
            expected,
            "x{workers}"
        );

        assert!(
            runtime
                .selected_paths()
                .iter()
                .all(|path| path.workers() == 1),
            "x{workers} partitioned"
        );
    }

    // The shuffle really is serial in the definition: one pass of backward decisions.
    assert_eq!(
        expected,
        shuffle(count, |decision, bound| super::pick(
            shifted.seed(),
            shifted.counter() + decision,
            bound
        )
        .0)
    );
}

#[test]
fn output_is_a_detached_contiguous_rank_one_i64_tensor() {
    for count in [0usize, 1, 2, 7, 1_000] {
        let tensor = Tensor::randperm(count, KEY).unwrap();
        assert_eq!(tensor.shape(), &[count]);
        assert_eq!(tensor.dtype(), &I64_DTYPE);
        assert!(tensor.layout().is_contiguous());
        assert!(tensor.grad().is_none());
        assert!(tensor.retain_grad().is_err());
    }
}
