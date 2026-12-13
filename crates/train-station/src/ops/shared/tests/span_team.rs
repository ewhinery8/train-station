use crate::kernel::IsaLane;
use crate::ops::shared::simd::CpuFeatures;
use crate::ops::shared::tests::span_tests::{assert_live_div_path, runtime_forced, splat_div};
use crate::tensor::Tensor;

/// `1 / divisors` as the kernel must give it: `+inf` where the divisor is `+0`, the plain
/// quotient elsewhere.
fn reciprocals(divisors: &[f32]) -> Vec<f32> {
    divisors.iter().map(|divisor| 1.0 / divisor).collect()
}

#[test]
fn div_by_zero_in_a_later_worker_is_the_ieee_quotient() {
    if !CpuFeatures::detect().avx2() {
        return;
    }

    let runtime = runtime_forced("div_cpu_avx2", "team2-scalar-cleanup", 2);
    runtime.enter(|| {
        let count = 16_384;
        let mut right = vec![1.0f32; count];
        right[12_000] = 0.0;

        let quotient = Tensor::from_slice(&vec![1.0f32; count])
            .unwrap()
            .div(&Tensor::from_slice(&right).unwrap())
            .unwrap()
            .to_vec::<f32>()
            .unwrap();

        assert_eq!(quotient, reciprocals(&right));
        assert_eq!(quotient[12_000], f32::INFINITY);

        right[10] = 0.0;
        let quotient = Tensor::from_slice(&vec![1.0f32; count])
            .unwrap()
            .div(&Tensor::from_slice(&right).unwrap())
            .unwrap()
            .to_vec::<f32>()
            .unwrap();

        assert_eq!(quotient, reciprocals(&right));
        assert_eq!(quotient[10], f32::INFINITY);
    });

    let path = runtime.selected_paths()[0];
    assert_eq!(path.workers(), 2);
    assert_eq!(path.isa(), IsaLane::Avx2);
}

#[test]
fn live_splat_div_by_zero_is_infinite_in_an_earlier_worker_too() {
    let features = CpuFeatures::detect();
    let (kernel, width, isa) = if features.avx2() {
        ("div_cpu_avx2", 8usize, IsaLane::Avx2)
    } else if features.sse2() {
        ("div_cpu_sse", 4usize, IsaLane::Sse)
    } else {
        return;
    };

    let lane = width / 2;
    let count = 16_384;
    let mut divisors = vec![1.0f32; count];
    divisors[12_000] = 0.0;
    let runtime = runtime_forced(kernel, "team2-splat-scalar-cleanup", 2);
    let quotient = splat_div(&runtime, &divisors);

    assert_eq!(quotient, reciprocals(&divisors));
    assert_eq!(quotient[12_000], f32::INFINITY);

    divisors[lane] = 0.0;
    let quotient = splat_div(&runtime, &divisors);

    assert_eq!(quotient, reciprocals(&divisors));
    assert_eq!(quotient[lane], f32::INFINITY);
    assert_live_div_path(&runtime, (isa, "team2-splat-scalar-cleanup", 2));
}
