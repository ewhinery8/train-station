//! Kernel tiers and worker caps of half `div_floor`: the same bits as the independent models.
use train_station::kernel::DispatchMode;
use train_station::runtime::{CpuExecutionOptions, CpuFeatures};
use train_station::{BuiltinCpuProvider, Runtime, Tensor};

use super::common::{
    INFINITY, canonical, canonical_values, general_values, half, narrow, single_values,
};

/// Dividends and divisors of one length: NaN, signed zeros and infinities, negative and
/// fractional quotients, rounded to the half so the model sees the operand values.
fn operands(length: usize, brain: bool) -> (Vec<f32>, Vec<f32>) {
    let dividends = (0..length)
        .map(|index| match index % 11 {
            0 => f32::NAN,
            1 => -0.0,
            2 => INFINITY,
            _ => ((index * 37) % 401) as f32 * 0.37 - 60.0,
        })
        .map(|value| narrow(value, brain))
        .collect();
    let divisors = (0..length)
        .map(|index| match index % 7 {
            0 => 0.0,
            1 => f32::NAN,
            2 => -0.0,
            _ => [1.7f32, 3.0, -0.7, 5.5, 0.3][index % 5],
        })
        .map(|value| narrow(value, brain))
        .collect();

    (dividends, divisors)
}

/// Every kernel tier the host has, forced in turn on operands built inside the forcing runtime (an
/// operand created outside `Runtime::enter` belongs to another runtime and ignores the force):
/// the result is the model bit for bit in both classes at lengths with vector tails, and the
/// recorded path is the forced kernel (a forced kernel that is not registered is an error, so the
/// force is observed, not assumed).
#[test]
fn every_forced_tier_matches_the_models_in_both_classes() {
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
            let (dividends, divisors) = operands(length, brain);
            let one = narrow(0.7, brain);

            let wanted = [
                canonical_values(&general_values(&dividends, &divisors, brain)),
                canonical_values(&single_values(&dividends, one, brain)),
            ];

            for tier in &tiers {
                let name = format!("div_floor_cpu_{tier}");
                let runtime = Runtime::builder()
                    .cpu_features(train_station::runtime::CpuFeatures::ALL)
                    .install(BuiltinCpuProvider)
                    .unwrap()
                    .dispatch_trace_limit(8)
                    .dispatch_mode(DispatchMode::force(&name, "1.0.0"))
                    .build()
                    .unwrap();

                let (by_vector, by_one) = runtime.enter(|| {
                    let left = half(&dividends, &[length], brain);
                    let vector = half(&divisors, &[length], brain);
                    let scalar = half(&[one], &[], brain);
                    (
                        canonical(&left.div_floor(&vector).unwrap()),
                        canonical(&left.div_floor(&scalar).unwrap()),
                    )
                });

                assert_eq!(by_vector, wanted[0], "{name}/{length}/brain={brain}");
                assert_eq!(by_one, wanted[1], "{name}/{length}/brain={brain}");

                let paths: Vec<_> = runtime
                    .selected_paths()
                    .into_iter()
                    .filter(|path| path.name.starts_with("div_floor"))
                    .collect();

                assert!(
                    paths.len() == 2 && paths.iter().all(|path| path.name == name),
                    "{name}"
                );
            }
        }
    }
}

/// Runs `body` on a runtime whose caller policy grants at most `workers`, building its operands
/// inside the runtime. Returns the canonical bits and the workers of every recorded schedule.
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

/// A worker cap of one and of four give the same bits as each other and as the models, in both
/// classes, on a length every worker count splits with a vector tail; the grant never exceeds the
/// cap.
#[test]
fn one_worker_and_four_workers_are_bitwise_equal() {
    const LONG: usize = (1 << 20) + 17;
    for brain in [false, true] {
        let (dividends, divisors) = operands(LONG, brain);
        let one = narrow(0.7, brain);
        let wanted = [
            canonical_values(&general_values(&dividends, &divisors, brain)),
            canonical_values(&single_values(&dividends, one, brain)),
        ];

        for workers in [1, 4] {
            let (bits, granted) = capped(workers, || {
                half(&dividends, &[LONG], brain)
                    .div_floor(&half(&divisors, &[LONG], brain))
                    .unwrap()
            });
            assert_eq!(bits, wanted[0], "{workers} workers, vector divisor");
            assert!(granted.iter().all(|grant| *grant <= workers), "{granted:?}");

            let (bits, granted) = capped(workers, || {
                half(&dividends, &[LONG], brain)
                    .div_floor(&half(&[one], &[], brain))
                    .unwrap()
            });
            assert_eq!(bits, wanted[1], "{workers} workers, single divisor");
            assert!(granted.iter().all(|grant| *grant <= workers), "{granted:?}");
        }
    }
}
