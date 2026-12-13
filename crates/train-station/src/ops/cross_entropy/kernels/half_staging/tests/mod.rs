use std::fmt::Debug;

use crate::dtype::{Bf16, F16};
use crate::ops::cross_entropy::kernels::typed_float::{Float, Storage};
use crate::ops::cross_entropy::{CrossEntropyOptions, LossReduction};
use crate::{BackwardOptions, Tensor};

fn index_encodings<S: Storage + Debug + PartialEq>() {
    for reduction in [LossReduction::None, LossReduction::Sum, LossReduction::Mean] {
        for smoothing in [0.0, 0.125] {
            let options = CrossEntropyOptions::new()
                .with_reduction(reduction)
                .with_label_smoothing(smoothing);
            let mut results = Vec::new();

            for target in [
                Tensor::from_slice(&[0i64, 2]).unwrap(),
                Tensor::from_slice(&[0u8, 2]).unwrap(),
            ] {
                let source = Tensor::from_iter(
                    [-0.75, 0.5, 0.25, -0.5, 0.75, -0.25]
                        .into_iter()
                        .map(|value| S::narrow(S::Float::from_f64(value))),
                    &[2, 3],
                )
                .unwrap()
                .requires_grad(true)
                .unwrap();
                let output = source.cross_entropy_with(&target, options).unwrap();

                let seed = Tensor::from_iter(
                    (0..output.numel()).map(|index| {
                        S::narrow(S::Float::from_f64(if index == 0 { -0.75 } else { 1.5 }))
                    }),
                    output.shape(),
                )
                .unwrap();

                output
                    .backward_with(BackwardOptions {
                        seed: Some(seed),
                        retain: false,
                    })
                    .unwrap();

                results.push((
                    output.to_vec::<S>().unwrap(),
                    source.grad().unwrap().to_vec::<S>().unwrap(),
                ));
            }

            assert_eq!(results[0], results[1]);
        }
    }
}

#[test]
fn half_i64_and_byte_targets_share_loss_and_seeded_vjp_bits() {
    index_encodings::<F16>();
    index_encodings::<Bf16>();
}

fn mean_count_boundary<S: Storage + Debug + PartialEq>(
    rows: usize,
    seed: f64,
    expected: (S, [S; 2]),
) {
    let source = Tensor::from_iter(
        (0..rows * 2).map(|_| S::narrow(S::Float::from_f64(0.0))),
        &[rows, 2],
    )
    .unwrap()
    .requires_grad(true)
    .unwrap();
    let targets = Tensor::from_iter((0..rows).map(|_| 0i64), &[rows]).unwrap();

    let output = source
        .cross_entropy_with(
            &targets,
            CrossEntropyOptions::new().with_label_smoothing(0.125),
        )
        .unwrap();

    assert_eq!(output.to_vec::<S>().unwrap(), [expected.0]);

    let seed = Tensor::from_iter([S::narrow(S::Float::from_f64(seed))], &[]).unwrap();
    output
        .backward_with(BackwardOptions {
            seed: Some(seed),
            retain: false,
        })
        .unwrap();

    let gradient = source.grad().unwrap().to_vec::<S>().unwrap();
    assert!(
        gradient
            .as_chunks::<2>()
            .0
            .iter()
            .all(|row| *row == expected.1)
    );
}

#[test]
fn smoothing_mean_keeps_i64_count_in_f32_instead_of_nll_half_total_weight() {
    mean_count_boundary::<Bf16>(
        257,
        -0.5,
        (
            Bf16::from_bits(0x3f32),
            [Bf16::from_bits(0x3a60), Bf16::from_bits(0xba61)],
        ),
    );
    mean_count_boundary::<F16>(
        2049,
        -2.0078125,
        (
            F16::from_bits(0x3990),
            [F16::from_bits(0x0f07), F16::from_bits(0x8f06)],
        ),
    );
}
