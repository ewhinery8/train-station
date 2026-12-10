pub(super) mod complex_tests;

use crate::dtype::{Bf16, F16};
use crate::{BackwardOptions, F64_DTYPE, Tensor};

#[test]
fn default_epsilon_uses_the_arithmetic_precision() {
    let input = Tensor::from_slice(&[1e-12f64]).unwrap();
    let actual = input.rms_norm(&[1], None).unwrap();
    assert_eq!(actual.dtype().identity(), F64_DTYPE.identity());
    assert_eq!(
        actual.to_vec::<f64>().unwrap(),
        input
            .rms_norm_eps(&[1], None, f64::EPSILON)
            .unwrap()
            .to_vec::<f64>()
            .unwrap()
    );
    assert_ne!(
        actual.to_vec::<f64>().unwrap(),
        input
            .rms_norm_eps(&[1], None, f64::from(f32::EPSILON))
            .unwrap()
            .to_vec::<f64>()
            .unwrap()
    );

    let input = Tensor::from_slice(&[F16::from_f32(0.0001)]).unwrap();
    assert_eq!(
        input.rms_norm(&[1], None).unwrap().to_vec::<F16>().unwrap(),
        input
            .rms_norm_eps(&[1], None, f64::from(f32::EPSILON))
            .unwrap()
            .to_vec::<F16>()
            .unwrap()
    );

    let input = Tensor::from_slice(&[Bf16::from_f32(0.0001)]).unwrap();
    assert_eq!(
        input
            .rms_norm(&[1], None)
            .unwrap()
            .to_vec::<Bf16>()
            .unwrap(),
        input
            .rms_norm_eps(&[1], None, f64::from(f32::EPSILON))
            .unwrap()
            .to_vec::<Bf16>()
            .unwrap()
    );
}

#[test]
fn multi_axis_normalization_matches_flattened_rows() {
    let input = Tensor::from_slice(&[-3.0f64, -1.0, 1.0, 3.0, 2.0, -2.0])
        .unwrap()
        .reshape(&[1, 2, 3])
        .unwrap();

    let actual = input.rms_norm_eps(&[2, 3], None, 0.125).unwrap();
    let expected = input
        .reshape(&[6])
        .unwrap()
        .rms_norm_eps(&[6], None, 0.125)
        .unwrap();

    assert_eq!(actual.shape(), [1, 2, 3]);
    assert_eq!(
        actual.to_vec::<f64>().unwrap(),
        expected.to_vec::<f64>().unwrap()
    );
}

#[test]
fn half_singleton_seeded_vjp_keeps_native_reverse_chain_residual() {
    let input = Tensor::from_slice(&[F16::from_f32(-0.75), F16::from_f32(-0.625)])
        .unwrap()
        .reshape(&[2, 1])
        .unwrap()
        .requires_grad(true)
        .unwrap();
    let weight = Tensor::from_slice(&[F16::from_f32(0.5)]).unwrap();

    input
        .rms_norm(&[1], Some(&weight))
        .unwrap()
        .backward_with(BackwardOptions {
            seed: Some(
                Tensor::from_slice(&[F16::from_f32(-1.0), F16::from_f32(0.25)])
                    .unwrap()
                    .reshape(&[2, 1])
                    .unwrap(),
            ),
            retain: false,
        })
        .unwrap();

    assert_eq!(
        input.grad().unwrap().to_vec::<F16>().unwrap(),
        [F16::from_bits(0x8002), F16::from_bits(0x0002)]
    );

    let input = Tensor::from_slice(&[Bf16::from_f32(-0.75), Bf16::from_f32(-0.625)])
        .unwrap()
        .reshape(&[2, 1])
        .unwrap()
        .requires_grad(true)
        .unwrap();
    let weight = Tensor::from_slice(&[Bf16::from_f32(0.5)]).unwrap();
    input
        .rms_norm(&[1], Some(&weight))
        .unwrap()
        .backward_with(BackwardOptions {
            seed: Some(
                Tensor::from_slice(&[Bf16::from_f32(-1.0), Bf16::from_f32(0.25)])
                    .unwrap()
                    .reshape(&[2, 1])
                    .unwrap(),
            ),
            retain: false,
        })
        .unwrap();
    assert_eq!(
        input.grad().unwrap().to_vec::<Bf16>().unwrap(),
        [Bf16::from_bits(0xb400), Bf16::from_bits(0x33c0)]
    );
}
