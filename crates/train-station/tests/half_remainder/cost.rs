//! Focused cold and warm cost of the half remainder (ignored; run alone in release).
use super::*;

/// First-call (cold) and median-of-101 (warm) nanoseconds of `call` on a fresh runtime, each
/// including the evaluation of the result.
fn cost(runtime: &Runtime, call: impl Fn() -> Tensor) -> (u128, u128) {
    runtime.enter(|| {
        let start = std::time::Instant::now();
        let first = call();
        first.eval().unwrap();
        let cold = start.elapsed().as_nanos();
        drop(first);

        let mut samples: Vec<u128> = (0..101)
            .map(|_| {
                let start = std::time::Instant::now();
                let result = call();
                result.eval().unwrap();
                let elapsed = start.elapsed().as_nanos();
                drop(result);
                elapsed
            })
            .collect();

        samples.sort_unstable();
        (cold, samples[50])
    })
}

/// One forward and seeded backward over leaves, returning the divisor gradient.
fn forward_backward(left: &Tensor, right: &Tensor, seed: &Tensor) -> Tensor {
    left.zero_grad().unwrap();
    right.zero_grad().unwrap();
    left.remainder(right)
        .unwrap()
        .backward_with(BackwardOptions::new().with_seed(seed.clone()))
        .unwrap();

    right.grad().unwrap()
}

/// Focused cold and warm cost of the half remainder, forward and with its seeded backward, beside
/// its own forced scalar entry and the F32 remainder of the same elements. Measured on this host
/// in the release profile; it reports and claims no acceptance (d06o owns paired timing).
#[test]
#[ignore = "release-profile focused cost; run alone"]
#[allow(clippy::print_stdout)]
fn half_floor_remainder_cold_and_warm_cost_against_its_scalar_reference() {
    let count = 65_537;
    let values: Vec<f32> = (0..count)
        .map(|index| ((index * 37) % 401) as f32 * 0.37 - 60.0)
        .collect();
    let divisors: Vec<f32> = (0..count)
        .map(|index| [1.7f32, 3.0, -0.7, 5.5, 0.3, -9.1][index % 6])
        .collect();

    let fresh = |kernel: Option<&str>| match kernel {
        Some(kernel) => forced(kernel, 1),
        None => Runtime::builder()
            .cpu_execution(CpuExecutionOptions::new().with_max_workers(1))
            .install(BuiltinCpuProvider)
            .unwrap()
            .build()
            .unwrap(),
    };

    for dtype in [&F16_DTYPE, &BF16_DTYPE, &F32_DTYPE] {
        let left = half(&values, &[count], dtype);
        let right = half(&divisors, &[count], dtype);
        let tracked_left = left.clone().requires_grad(true).unwrap();
        let tracked_right = right.clone().requires_grad(true).unwrap();
        let seed = half(&vec![1.0; count], &[count], dtype);
        let name = dtype.identity().name;

        let forward = cost(&fresh(None), || left.remainder(&right).unwrap());
        let scalar = cost(&fresh(Some("remainder_cpu_scalar")), || {
            left.remainder(&right).unwrap()
        });
        let backward = cost(&fresh(None), || {
            forward_backward(&tracked_left, &tracked_right, &seed)
        });
        let backward_scalar = cost(&fresh(Some("remainder_cpu_scalar")), || {
            forward_backward(&tracked_left, &tracked_right, &seed)
        });
        println!(
            "half_remainder_cost\tdtype={name}\tn={count}\tforward(cold,warm)={forward:?}\tforward_scalar={scalar:?}\tbackward={backward:?}\tbackward_scalar={backward_scalar:?}"
        );
    }
}
