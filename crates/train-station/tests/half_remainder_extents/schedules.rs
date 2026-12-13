//! Kernel tiers and worker caps of half `remainder`: the same bits as the staged F32 oracle, with
//! the operands built inside the runtime that runs the call.
use train_station::kernel::DispatchMode;
use train_station::runtime::{CpuExecutionOptions, CpuFeatures};
use train_station::{BuiltinCpuProvider, Runtime, Tensor};

use super::common::{INFINITY, NAN, canonical, half, staged, widen};

/// The operand rebuilt from its values inside the runtime that runs the call: an operand created
/// outside `Runtime::enter` belongs to the runtime that created it and ignores a forced kernel.
fn rebuilt(tensor: &Tensor, brain: bool) -> Tensor {
    half(
        &widen(tensor).to_vec::<f32>().unwrap(),
        tensor.shape(),
        brain,
    )
}

fn operands(length: usize, brain: bool) -> (Tensor, Tensor) {
    let dividends: Vec<f32> = (0..length)
        .map(|index| match index % 13 {
            0 => NAN,
            1 => -0.0,
            2 => INFINITY,
            3 => -INFINITY,
            _ => ((index * 37) % 401) as f32 * 0.37 - 60.0,
        })
        .collect();
    let divisors: Vec<f32> = (0..length)
        .map(|index| match index % 17 {
            0 => 0.0,
            1 => -0.0,
            2 => INFINITY,
            3 => NAN,
            other => [1.7f32, 3.0, -0.7, 5.5, 0.3, -9.1][other % 6],
        })
        .collect();

    (
        half(&dividends, &[length], brain),
        half(&divisors, &[length], brain),
    )
}

/// Every kernel tier the host has, forced in turn with the operands built inside the forcing
/// runtime: the result is the staged F32 oracle bit for bit at lengths with vector tails, and the
/// recorded path is the forced kernel, so the force is observed rather than assumed.
#[test]
fn every_forced_tier_matches_the_staged_oracle_and_is_recorded() {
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
            let (left, right) = operands(length, brain);
            let wanted = canonical(&staged(&left, &right, brain));

            for tier in &tiers {
                let name = format!("remainder_cpu_{tier}");
                let runtime = Runtime::builder()
                    .cpu_features(train_station::runtime::CpuFeatures::ALL)
                    .install(BuiltinCpuProvider)
                    .unwrap()
                    .dispatch_trace_limit(8)
                    .dispatch_mode(DispatchMode::force(&name, "1.0.0"))
                    .build()
                    .unwrap();

                let bits = runtime.enter(|| {
                    canonical(
                        &rebuilt(&left, brain)
                            .remainder(&rebuilt(&right, brain))
                            .unwrap(),
                    )
                });
                assert_eq!(bits, wanted, "{name}/{length}");

                // The remainder is the only `remainder` call; the casts that rebuild the operands
                // record their own paths.
                let paths: Vec<_> = runtime
                    .selected_paths()
                    .into_iter()
                    .filter(|path| path.name.starts_with("remainder"))
                    .collect();
                assert!(
                    paths.len() == 1 && paths.iter().all(|path| path.name == name),
                    "{name}/{length}: {:?}",
                    paths.iter().map(|path| path.name).collect::<Vec<_>>()
                );
            }
        }
    }
}

/// A worker cap of one and of four give the same bits as each other and as the staged oracle on a
/// length every worker count splits with a vector tail, and no recorded schedule is granted more
/// than the cap.
#[test]
fn one_worker_and_four_workers_are_bitwise_equal() {
    const LONG: usize = (1 << 20) + 17;
    for brain in [false, true] {
        let (left, right) = operands(LONG, brain);
        let wanted = canonical(&staged(&left, &right, brain));

        for workers in [1u32, 4] {
            let runtime = Runtime::builder()
                .install(BuiltinCpuProvider)
                .unwrap()
                .cpu_execution(CpuExecutionOptions::new().with_max_workers(workers))
                .dispatch_trace_limit(8)
                .build()
                .unwrap();

            let bits = runtime.enter(|| {
                canonical(
                    &rebuilt(&left, brain)
                        .remainder(&rebuilt(&right, brain))
                        .unwrap(),
                )
            });
            assert_eq!(bits, wanted, "{workers} workers");

            let granted: Vec<u32> = runtime
                .selected_paths()
                .iter()
                .filter(|path| path.name.starts_with("remainder"))
                .map(|path| path.workers())
                .collect();

            assert!(!granted.is_empty(), "no remainder schedule was recorded");
            assert!(granted.iter().all(|grant| *grant <= workers), "{granted:?}");
        }
    }
}
