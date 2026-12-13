//! Failure publication and recovery, forced one, two and four worker teams, and output
//! properties (detached rank-N F32).
use train_station::kernel::DispatchMode;
use train_station::memory::MemoryPolicy;
use train_station::runtime::CpuExecutionOptions;
use train_station::{BuiltinCpuProvider, ErrorKind, F32_DTYPE, Runtime, Tensor};

use super::{KEY, UNIT, bits, definition, key, of, pair};

#[test]
fn zero_budget_runtime_fails_every_eval_and_a_fresh_runtime_recovers_the_exact_values() {
    let failing = Runtime::builder()
        .memory_policy(MemoryPolicy::bounded(0, 0).unwrap())
        .install(BuiltinCpuProvider)
        .unwrap()
        .build()
        .unwrap();

    for (shape, dist) in [(&[4][..], UNIT), (&[3, 5][..], pair(-2.0, 7.5))] {
        let delayed = failing.enter(|| Tensor::normal(shape, KEY, dist)).unwrap();
        for _ in 0..3 {
            let error = delayed.eval().expect_err("allocation failure");
            assert_eq!(error.kind(), ErrorKind::Allocation);
        }

        assert_eq!(
            delayed.to_vec::<f32>().err().unwrap().kind(),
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
            .enter(|| Tensor::normal(shape, KEY, dist))
            .unwrap();
        assert_eq!(
            of(&tensor.to_vec::<f32>().unwrap()),
            of(&definition(KEY, dist, count))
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
            ("normal_cpu".to_string(), "splitmix-substreams-v1"),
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
fn forced_one_two_and_four_teams_equal_the_definition_on_nonunit_pairs() {
    let limit = granted();
    // 66,049 samples exceed the partition threshold. The last pair overflows to infinity and the
    // first has a sign-carrying zero scale, so the team split cannot change either.
    let count = 66_049;
    for dist in [
        pair(-3.0, 6.0),
        pair(1.0e-20, 1.0e-20),
        pair(f32::MAX, f32::MAX),
        pair(-0.0, 0.0),
    ] {
        let expected = of(&definition(KEY, dist, count));
        for workers in [1, 2, 4] {
            if workers > 1 && (!cfg!(feature = "parallel") || workers > limit) {
                continue;
            }

            let runtime = forced(workers);
            let tensor = runtime
                .enter(|| Tensor::normal(&[count], KEY, dist))
                .unwrap();

            assert_eq!(
                of(&tensor.to_vec::<f32>().unwrap()),
                expected,
                "{dist:?} x{workers}"
            );
            assert!(
                runtime
                    .selected_paths()
                    .iter()
                    .any(|path| path.workers() == workers),
                "{dist:?} x{workers}"
            );
        }
    }
}

#[test]
fn worker_budgets_do_not_change_a_shifted_multidimensional_stream() {
    let shifted = key(KEY.seed(), KEY.counter() + 12_345);
    let dist = pair(0.25, 0.5);
    let expected = bits(&[17, 3_881], shifted, dist);
    assert_eq!(expected, of(&definition(shifted, dist, 17 * 3_881)));

    for workers in [1, 2, 4] {
        let runtime = Runtime::builder()
            .cpu_execution(CpuExecutionOptions::new().with_max_workers(workers))
            .install(BuiltinCpuProvider)
            .unwrap()
            .build()
            .unwrap();

        assert_eq!(
            runtime.enter(|| bits(&[17, 3_881], shifted, dist)),
            expected,
            "x{workers}"
        );
    }
}

#[test]
fn output_is_a_detached_contiguous_f32_tensor_of_the_requested_rank() {
    for shape in [&[][..], &[0], &[7], &[2, 3, 4], &[2; 10]] {
        let tensor = Tensor::normal(shape, KEY, pair(-1.0, 2.0)).unwrap();
        assert_eq!(tensor.shape(), shape);
        assert_eq!(tensor.dtype(), &F32_DTYPE);
        assert!(tensor.layout().is_contiguous());
        assert!(tensor.grad().is_none());
        assert!(tensor.retain_grad().is_err());
    }
}
