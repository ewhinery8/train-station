pub(super) mod packed_tests;
pub(super) mod totality;

use super::Div;
use crate::operation::{FailureBehavior, FusionBarrier, Operation};
use crate::tensor::Tensor;

#[test]
fn div_broadcasts_trailing_dim() {
    let left = Tensor::from_iter([2.0f32, 4.0, 6.0, 8.0, 10.0, 12.0], &[2, 3]).unwrap();
    let right = Tensor::from_slice(&[2.0f32, 4.0, 3.0]).unwrap();
    let out = left.div(&right).unwrap();
    assert_eq!(out.shape(), &[2, 3]);
    assert_eq!(
        out.to_vec::<f32>().unwrap(),
        vec![1.0, 1.0, 2.0, 4.0, 2.5, 4.0]
    );
}

#[test]
fn div_empty_axis_broadcasts_to_zero_without_inspecting_divisors() {
    let left = Tensor::zeros(&[0, 3]).unwrap();
    let right = Tensor::zeros(&[1, 3]).unwrap();
    let out = left.div(&right).unwrap();
    assert_eq!(out.shape(), &[0, 3]);
    assert_eq!(out.numel(), 0);
    assert!(out.to_vec::<f32>().unwrap().is_empty());
}

#[test]
fn div_zero_divisor_is_the_ieee_quotient() {
    let left = Tensor::from_slice(&[1.0f32, 2.0, -3.0, 0.0, -0.0]).unwrap();
    let right = Tensor::from_slice(&[1.0f32, 0.0, 0.0, 0.0, -0.0]).unwrap();
    let out = left.div(&right).unwrap().to_vec::<f32>().unwrap();
    assert_eq!(out[..3], [1.0, f32::INFINITY, f32::NEG_INFINITY]);
    assert!(out[3].is_nan() && out[4].is_nan());

    let neg_zero = Tensor::from_slice(&[-0.0f32]).unwrap();
    let out = Tensor::from_slice(&[1.0f32])
        .unwrap()
        .div(&neg_zero)
        .unwrap()
        .to_vec::<f32>()
        .unwrap();
    assert_eq!(out[0], f32::NEG_INFINITY);
}

#[test]
fn div_inplace_by_zero_publishes_the_ieee_quotient() {
    let mut target = Tensor::from_iter([1.0f32, 2.0, 3.0], &[3]).unwrap();
    let other = Tensor::from_iter([1.0f32, 0.0, 1.0], &[3]).unwrap();
    target.div_(&other).unwrap();
    assert_eq!(
        target.to_vec::<f32>().unwrap(),
        vec![1.0, f32::INFINITY, 3.0]
    );
}

#[test]
fn div_vjp_preserves_nonzero_divisors_across_magnitudes() {
    let values = [1.0e-30f32, 1.0e30, -1.0e-30];
    let left = Tensor::from_slice(&values)
        .unwrap()
        .requires_grad(true)
        .unwrap();
    let right = Tensor::from_slice(&values)
        .unwrap()
        .requires_grad(true)
        .unwrap();

    left.div(&right).unwrap().sum().unwrap().backward().unwrap();

    let actual = right.grad().unwrap().to_vec::<f32>().unwrap();
    for (actual, divisor) in actual.into_iter().zip(values) {
        let expected = -1.0 / divisor;
        assert!(actual.is_finite());
        assert!((actual - expected).abs() <= expected.abs() * 1.0e-6);
    }
}

#[test]
fn same_shape_right_gradient_keeps_negative_zero() {
    let left = Tensor::from_slice(&[0.0f32])
        .unwrap()
        .requires_grad(true)
        .unwrap();
    let right = Tensor::from_slice(&[1.0f32])
        .unwrap()
        .requires_grad(true)
        .unwrap();

    left.div(&right)
        .unwrap()
        .backward_with(crate::gradtrack::BackwardOptions {
            seed: Some(Tensor::from_slice(&[1.0f32]).unwrap()),
            retain: false,
        })
        .unwrap();

    let grad = right.grad().unwrap().to_vec::<f32>().unwrap();
    assert_eq!(grad[0].to_bits(), (-0.0f32).to_bits());
}

#[test]
fn div_is_eligible_but_unknown_content_fallible_operations_stay_barriers() {
    assert_eq!(Div::FAILURE, FailureBehavior::ContentTotal);
    assert_eq!(
        FusionBarrier::from_contracts(crate::operation::EffectSet::PURE, Div::FAILURE),
        FusionBarrier::Eligible
    );
    assert_eq!(
        FusionBarrier::from_contracts(
            crate::operation::EffectSet::PURE,
            FailureBehavior::ContentFallible
        ),
        FusionBarrier::ContentFailure
    );
}

/// Left `1`, right `1` with zeros planted: the quotient of every element, `inf` at a plant.
fn quotients(count: usize, zeros: &[usize]) -> (Vec<f32>, Vec<f32>, Vec<f32>) {
    let left = vec![1.0f32; count];
    let mut right = vec![1.0f32; count];
    let mut expected = vec![1.0f32; count];
    for &at in zeros {
        right[at] = 0.0;
        expected[at] = f32::INFINITY;
    }
    (left, right, expected)
}

#[test]
fn a_zero_divisor_in_the_last_active_lane_is_infinity() {
    use crate::kernel::DispatchMode;
    use crate::ops::shared::simd::Isa;
    use crate::runtime::{BuiltinCpuProvider, Runtime};

    // The forced AVX2 kernel is ineligible on a host without AVX2 and FMA (ARM64 included).
    if !Isa::Avx2.host_available() {
        return;
    }

    let runtime = Runtime::builder()
        .dispatch_mode(DispatchMode::force("div_cpu_avx2", "1.0.0"))
        .install(BuiltinCpuProvider)
        .unwrap()
        .build()
        .unwrap();

    runtime.enter(|| {
        let left = Tensor::from_slice(&[1.0f32, 2.0, 3.0, 4.0, 5.0]).unwrap();
        let right = Tensor::from_slice(&[1.0f32, 1.0, 1.0, 1.0, 0.0]).unwrap();
        let out = left.div(&right).unwrap().to_vec::<f32>().unwrap();
        assert_eq!(out, vec![1.0, 2.0, 3.0, 4.0, f32::INFINITY]);
    });
}

#[test]
fn zero_divisors_across_tiles_are_infinity() {
    use crate::kernel::DispatchMode;
    use crate::ops::{
        shared::drivers::{packed_binary_tile, tile_elements},
        shared::lanes::F32x1,
        shared::simd::Isa,
    };
    use crate::runtime::{BuiltinCpuProvider, Runtime};

    let tile = tile_elements::<f32>();
    let n = tile + tile / 2;
    let (left, right, expected) = quotients(n, &[tile + 10, 100]);
    let mut out = vec![0.0f32; n];

    // SAFETY: exclusive buffers; F32x1 needs no ISA.
    unsafe {
        packed_binary_tile::<crate::ops::div::kernels::cpu::DivBody, F32x1>(
            crate::ops::div::kernels::cpu::DivBody,
            left.as_ptr(),
            right.as_ptr(),
            out.as_mut_ptr(),
            0,
            n,
            false,
        )
    };

    assert_eq!(out, expected);

    // The forced AVX2 kernel is ineligible on a host without AVX2 and FMA (ARM64 included).
    if !Isa::Avx2.host_available() {
        return;
    }

    let runtime = Runtime::builder()
        .dispatch_mode(DispatchMode::force("div_cpu_avx2", "1.0.0"))
        .install(BuiltinCpuProvider)
        .unwrap()
        .build()
        .unwrap();

    runtime.enter(|| {
        let out = Tensor::from_slice(&left)
            .unwrap()
            .div(&Tensor::from_slice(&right).unwrap())
            .unwrap()
            .to_vec::<f32>()
            .unwrap();
        assert_eq!(out, expected);
    });
}

#[test]
#[cfg(feature = "parallel")]
fn a_zero_divisor_in_a_later_worker_partition_is_infinity() {
    use crate::kernel::{DispatchMode, ELEMENTWISE_GRAIN};
    use crate::ops::shared::simd::Isa;
    use crate::runtime::{BuiltinCpuProvider, Runtime};

    // The forced AVX2 kernel is ineligible on a host without AVX2 and FMA (ARM64 included).
    if !Isa::Avx2.host_available() {
        return;
    }

    // team2 requires about 128 KiB of issued traffic.
    let n = ELEMENTWISE_GRAIN * 4;
    let (left, right, expected) = quotients(n, &[ELEMENTWISE_GRAIN + 50, n - 1]);

    let runtime = Runtime::builder()
        .dispatch_mode(
            DispatchMode::force_schedule(("div_cpu_avx2", "1.0.0"), ("team2-scalar-cleanup", 2))
                .require_configuration_version("1.0.0"),
        )
        .install(BuiltinCpuProvider)
        .unwrap()
        .build()
        .unwrap();

    runtime.enter(|| {
        let out = Tensor::from_slice(&left)
            .unwrap()
            .div(&Tensor::from_slice(&right).unwrap())
            .unwrap()
            .to_vec::<f32>()
            .unwrap();
        assert_eq!(out, expected);
    });
}

#[test]
fn same_shape_right_gradient_matches_the_two_pass_formula() {
    use crate::gradtrack::BackwardOptions;

    let left_bits = [0.0f32, -0.0, 1.0, -2.0, 1.0e-30, 1.0e30, 3.0, -4.0, 8.0];
    let right_bits = [1.0f32, 2.0, -1.0, 0.5, 1.0e-30, 1.0e30, 2.0, -8.0, 4.0];
    let seed_bits = [1.0f32, -1.0, -0.0, 0.5, 2.0, -3.0, 4.0, -0.0, 1.0];
    assert_ne!(left_bits.len() % 8, 0);

    let left = Tensor::from_slice(&left_bits)
        .unwrap()
        .requires_grad(true)
        .unwrap();
    let right = Tensor::from_slice(&right_bits)
        .unwrap()
        .requires_grad(true)
        .unwrap();

    left.div(&right)
        .unwrap()
        .backward_with(BackwardOptions {
            seed: Some(Tensor::from_slice(&seed_bits).unwrap()),
            retain: false,
        })
        .unwrap();

    let actual = right.grad().unwrap().to_vec::<f32>().unwrap();

    for index in 0..left_bits.len() {
        let scale = (left_bits[index] / right_bits[index]) / right_bits[index];
        let expected = (-seed_bits[index]) * scale;
        assert_eq!(actual[index].to_bits(), expected.to_bits(), "{index}");
    }

    assert_eq!(actual[0].to_bits(), (-0.0f32).to_bits());
}
