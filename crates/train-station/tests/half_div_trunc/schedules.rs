//! Kernel tiers and worker caps of half `div_trunc`: the same bits as the staged F32 oracle.
use train_station::kernel::DispatchMode;
use train_station::runtime::{CpuExecutionOptions, CpuFeatures};
use train_station::{BuiltinCpuProvider, Runtime, Tensor};

use super::common::{INFINITY, canonical, general, half, single, widen};

/// Runs `body` on a runtime whose caller policy grants at most `workers`, building its operands
/// inside the runtime so that it executes them. Returns the canonical bits and the workers of
/// every recorded schedule.
fn capped(workers: u32, body: impl Fn() -> Tensor) -> (Vec<u32>, Vec<u32>) {
    let runtime = Runtime::builder()
        .install(BuiltinCpuProvider)
        .unwrap()
        .cpu_execution(CpuExecutionOptions::new().with_max_workers(workers))
        .dispatch_trace_limit(8)
        .build()
        .unwrap();

    let bits = runtime.enter(|| canonical(&body()));
    let granted: Vec<u32> = runtime
        .selected_paths()
        .iter()
        .map(|path| path.workers())
        .collect();
    assert!(!granted.is_empty(), "no schedule was recorded");

    (bits, granted)
}

/// A worker cap of one and of four give the same bits as each other and as the staged oracle, in
/// both classes, on a length every worker count splits with a vector tail. The recorded schedule
/// of half `div_trunc` is the serial `strided-direct-serial` one whatever the cap (the F32 kernels
/// of the same operation take teams), so the equality is checked against the policy that could
/// have granted four workers and the grant is asserted not to exceed the cap.
#[test]
fn one_worker_and_four_workers_are_bitwise_equal() {
    const LONG: usize = (1 << 20) + 17;
    for brain in [false, true] {
        let dividends: Vec<f32> = (0..LONG)
            .map(|index| match index % 13 {
                0 => f32::NAN,
                1 => -0.0,
                2 => INFINITY,
                _ => ((index * 37) % 401) as f32 * 0.37 - 60.0,
            })
            .collect();
        let divisors: Vec<f32> = (0..LONG)
            .map(|index| match index % 17 {
                0 => 0.0,
                1 => -0.0,
                2 => f32::NAN,
                fmod => [1.7f32, 3.0, -0.7, 5.5, 0.3, -9.1][fmod % 6],
            })
            .collect();

        let (left, vector) = (
            half(&dividends, &[LONG], brain),
            half(&divisors, &[LONG], brain),
        );
        let one = half(&[0.7], &[1], brain);

        let wanted = [
            canonical(&general(&left, &vector, brain)),
            canonical(&single(&left, &one, brain)),
        ];

        for workers in [1, 4] {
            // The operands are rebuilt from their bits inside the runtime that runs the call.
            let rebuilt = |tensor: &Tensor| {
                half(
                    &widen(tensor).to_vec::<f32>().unwrap(),
                    tensor.shape(),
                    brain,
                )
            };

            for (divisor, expected) in [(&vector, &wanted[0]), (&one, &wanted[1])] {
                let (bits, granted) = capped(workers, || {
                    rebuilt(&left).div_trunc(&rebuilt(divisor)).unwrap()
                });
                assert_eq!(
                    &bits,
                    expected,
                    "{workers} workers, divisor {:?}",
                    divisor.shape()
                );
                assert!(granted.iter().all(|grant| *grant <= workers), "{granted:?}");
            }
        }
    }
}

/// The operand rebuilt from its values inside the runtime that runs the call: an operand created
/// outside `Runtime::enter` belongs to the runtime that created it and ignores a forced kernel.
fn rebuilt(tensor: &Tensor, brain: bool) -> Tensor {
    half(
        &widen(tensor).to_vec::<f32>().unwrap(),
        tensor.shape(),
        brain,
    )
}

/// Every kernel tier the host has, forced in turn: the result is the staged F32 oracle bit for
/// bit in both classes at lengths with vector tails, and the recorded path is the forced kernel
/// (a forced kernel that is not registered is an error, so the force is observed, not assumed).
#[test]
fn every_forced_tier_matches_the_staged_oracle_in_both_classes() {
    let features = CpuFeatures::detect();
    let mut tiers = vec!["scalar"];

    for (tier, available) in [
        ("sse", features.sse2()),
        ("avx2", features.avx2() && features.fma()),
        ("avx512", features.avx512f() && features.fma()),
    ] {
        if available {
            tiers.push(tier);
        }
    }

    for brain in [false, true] {
        for length in [1, 7, 8, 9, 17, 67, 1000] {
            let dividends: Vec<f32> = (0..length)
                .map(|index| match index % 11 {
                    0 => f32::NAN,
                    1 => -0.0,
                    2 => INFINITY,
                    _ => ((index * 37) % 401) as f32 * 0.37 - 60.0,
                })
                .collect();
            let divisors: Vec<f32> = (0..length)
                .map(|index| match index % 7 {
                    0 => 0.0,
                    1 => f32::NAN,
                    _ => [1.7f32, 3.0, -0.7, 5.5, 0.3][index % 5],
                })
                .collect();

            let (left, vector) = (
                half(&dividends, &[length], brain),
                half(&divisors, &[length], brain),
            );
            let one = half(&[0.7], &[1], brain);

            for tier in &tiers {
                let name = format!("div_trunc_cpu_{tier}");
                let runtime = Runtime::builder()
                    .cpu_features(train_station::runtime::CpuFeatures::ALL)
                    .install(BuiltinCpuProvider)
                    .unwrap()
                    .dispatch_trace_limit(8)
                    .dispatch_mode(DispatchMode::force(&name, "1.0.0"))
                    .build()
                    .unwrap();

                let (by_vector, by_one) = runtime.enter(|| {
                    let left = rebuilt(&left, brain);
                    (
                        canonical(&left.div_trunc(&rebuilt(&vector, brain)).unwrap()),
                        canonical(&left.div_trunc(&rebuilt(&one, brain)).unwrap()),
                    )
                });

                assert_eq!(
                    by_vector,
                    canonical(&general(&left, &vector, brain)),
                    "{name}/{length}"
                );
                assert_eq!(
                    by_one,
                    canonical(&single(&left, &one, brain)),
                    "{name}/{length}"
                );

                // The two quotients are the only `div_trunc` calls; the casts that rebuild the
                // operands record their own paths.
                let paths: Vec<_> = runtime
                    .selected_paths()
                    .into_iter()
                    .filter(|path| path.name.starts_with("div_trunc"))
                    .collect();
                assert!(
                    paths.len() == 2 && paths.iter().all(|path| path.name == name),
                    "{name}"
                );
            }
        }
    }
}
