//! Allocation failure and recovery, forced one, two and four worker teams, and output
//! properties (detached rank-N I64).
use train_station::kernel::DispatchMode;
use train_station::memory::MemoryPolicy;
use train_station::runtime::{CpuExecutionOptions, CpuFeatures};
use train_station::{BuiltinCpuProvider, ErrorKind, I64_DTYPE, IntegerRange, Runtime, Tensor};

use super::{KEY, SYMMETRIC, definition, range, values};

#[test]
fn zero_budget_runtime_fails_every_eval_and_a_fresh_runtime_recovers_the_exact_values() {
    let failing = Runtime::builder()
        .memory_policy(MemoryPolicy::bounded(0, 0).unwrap())
        .install(BuiltinCpuProvider)
        .unwrap()
        .build()
        .unwrap();

    for (shape, bounds) in [
        (&[4][..], SYMMETRIC),
        (&[3, 5][..], range(i64::MIN, i64::MAX)),
    ] {
        let delayed = failing
            .enter(|| Tensor::randint(shape, KEY, bounds))
            .unwrap();
        for _ in 0..3 {
            let error = delayed.eval().expect_err("allocation failure");
            assert_eq!(error.kind(), ErrorKind::Allocation);
        }

        assert_eq!(
            delayed.to_vec::<i64>().err().unwrap().kind(),
            ErrorKind::Allocation
        );

        // The same key on a runtime with room yields the definition's values.
        let count = shape.iter().product::<usize>();
        let recovered = Runtime::builder()
            .install(BuiltinCpuProvider)
            .unwrap()
            .build()
            .unwrap();
        let tensor = recovered
            .enter(|| Tensor::randint(shape, KEY, bounds))
            .unwrap();
        assert_eq!(
            tensor.to_vec::<i64>().unwrap(),
            definition(KEY, bounds, count)
        );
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
            ("randint_cpu".to_string(), "splitmix-substreams-v1"),
            (schedule, workers),
        ))
        .install(BuiltinCpuProvider)
        .unwrap()
        .build()
        .unwrap()
}

/// The widest team this host grants: four, or three on a three-core macOS ARM64 runner.
fn granted() -> u32 {
    let probe = Runtime::builder()
        .cpu_execution(CpuExecutionOptions::new().with_max_workers(4))
        .install(BuiltinCpuProvider)
        .unwrap()
        .build()
        .unwrap();
    probe.cpu_executor().client_worker_limit(probe.cpu_client()) as u32
}

#[test]
fn forced_one_two_and_four_teams_equal_the_definition_for_wide_and_narrow_widths() {
    let limit = granted();
    // 66,049 samples exceed the partition threshold. The wide widths retry often (`2^63 + 1`
    // rejects half of the words), the narrow ones almost never, and a team split must change
    // neither.
    let count = 66_049;
    for bounds in [
        SYMMETRIC,
        range(0, 1),
        range(0, 16),
        range(i64::MIN, 1),
        range(i64::MIN, i64::MAX),
        range(i64::MAX - 3, i64::MAX),
    ] {
        let expected = definition(KEY, bounds, count);
        for workers in [1, 2, 4] {
            if workers > 1 && (!cfg!(feature = "parallel") || workers > limit) {
                continue;
            }
            let runtime = forced(workers);
            let tensor = runtime
                .enter(|| Tensor::randint(&[count], KEY, bounds))
                .unwrap();

            assert_eq!(
                tensor.to_vec::<i64>().unwrap(),
                expected,
                "{bounds:?} x{workers}"
            );
            assert!(
                runtime
                    .selected_paths()
                    .iter()
                    .any(|path| path.workers() == workers),
                "{bounds:?} x{workers}"
            );
        }
    }
}

#[test]
fn worker_budgets_do_not_change_a_shifted_multidimensional_stream() {
    let shifted = super::key(KEY.seed(), KEY.counter() + 12_345);
    let bounds = range(-1_000_000_007, 4_000_000_009);
    let expected = values(&[17, 3_881], shifted, bounds);
    assert_eq!(expected, definition(shifted, bounds, 17 * 3_881));

    for workers in [1, 2, 4] {
        let runtime = Runtime::builder()
            .cpu_execution(CpuExecutionOptions::new().with_max_workers(workers))
            .install(BuiltinCpuProvider)
            .unwrap()
            .build()
            .unwrap();

        assert_eq!(
            runtime.enter(|| values(&[17, 3_881], shifted, bounds)),
            expected,
            "x{workers}"
        );
    }
}

#[test]
fn output_is_a_detached_contiguous_i64_tensor_of_the_requested_rank() {
    let bounds = IntegerRange::new(-1, 2);
    for shape in [&[][..], &[0], &[7], &[2, 3, 4], &[2; 10]] {
        let tensor = Tensor::randint(shape, KEY, bounds).unwrap();
        assert_eq!(tensor.shape(), shape);
        assert_eq!(tensor.dtype(), &I64_DTYPE);
        assert!(tensor.layout().is_contiguous());
        assert!(tensor.grad().is_none());
        assert!(tensor.retain_grad().is_err());
    }
}

#[test]
fn retired_sse_randint_identity_is_rejected() {
    let runtime = Runtime::builder()
        .install(BuiltinCpuProvider)
        .unwrap()
        .dispatch_mode(DispatchMode::force(
            "randint_cpu_sse",
            "splitmix-substreams-v1",
        ))
        .build()
        .unwrap();

    let error = runtime.enter(|| {
        Tensor::randint(&[7], KEY, SYMMETRIC)
            .and_then(|tensor| tensor.to_vec::<i64>())
            .unwrap_err()
    });
    assert_eq!(error.kind(), ErrorKind::Catalog);
}

#[test]
fn retained_randint_identities_follow_the_definition_through_retries_and_tails() {
    let host = CpuFeatures::detect();
    for bounds in [SYMMETRIC, range(i64::MIN, 1)] {
        for count in [1, 3, 4, 5, 33] {
            let expected = definition(KEY, bounds, count);
            for name in ["randint_cpu", "randint_cpu_avx2"] {
                if name == "randint_cpu_avx2" && !(host.avx2() && host.fma()) {
                    continue;
                }
                let runtime = Runtime::builder()
                    .dispatch_trace_limit(4)
                    .install(BuiltinCpuProvider)
                    .unwrap()
                    .dispatch_mode(DispatchMode::force(name, "splitmix-substreams-v1"))
                    .build()
                    .unwrap();

                let actual = runtime.enter(|| values(&[count], KEY, bounds));
                assert_eq!(actual, expected, "{name} length {count} {bounds:?}");
                assert_eq!(runtime.selected_paths().last().unwrap().name, name);
            }
        }
    }
}
