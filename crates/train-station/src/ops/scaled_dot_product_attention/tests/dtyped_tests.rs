//! Independent forward/Jacobian checks for the composed dtype cells.

use std::fmt::Debug;

use super::super::AttentionOptions;
use crate::dtype::Element;
use crate::{BackwardOptions, Bf16, ErrorKind, F16, Tensor};

pub(in super::super) trait Sample: Element + Debug {
    const TOLERANCE: f64;
    const SUBNORMAL: f64;
    fn encode(value: f64) -> Self;
    fn number(self) -> f64;
    fn bits(self) -> u64;
}

impl Sample for f64 {
    const TOLERANCE: f64 = 2e-13;
    const SUBNORMAL: f64 = f64::from_bits(1);
    fn encode(value: f64) -> Self {
        value
    }
    fn number(self) -> f64 {
        self
    }
    fn bits(self) -> u64 {
        self.to_bits()
    }
}

macro_rules! half_sample {
    ($sample:ty, $tolerance:expr, $subnormal:expr) => {
        impl Sample for $sample {
            const TOLERANCE: f64 = $tolerance;
            const SUBNORMAL: f64 = $subnormal;
            fn encode(value: f64) -> Self {
                Self::from_f64(value)
            }
            fn number(self) -> f64 {
                f64::from(self.to_f32())
            }
            fn bits(self) -> u64 {
                u64::from(self.to_bits())
            }
        }
    };
}
half_sample!(F16, 5e-4, 1.0 / 16_777_216.0);
half_sample!(Bf16, 4e-3, f32::from_bits(0x0001_0000) as f64);

pub(in super::super) fn tensor<S: Sample>(values: &[f64], shape: &[usize]) -> Tensor {
    Tensor::from_iter(values.iter().copied().map(S::encode), shape).unwrap()
}

fn close<S: Sample>(actual: f64, expected: f64) -> bool {
    actual.is_finite()
        && expected.is_finite()
        && (actual - expected).abs() <= S::TOLERANCE * (1.0 + expected.abs())
}

fn check<S: Sample>(actual: &Tensor, expected: &[f64]) {
    let actual = actual.to_vec::<S>().unwrap();
    assert_eq!(actual.len(), expected.len());

    for (actual, &expected) in actual.into_iter().zip(expected) {
        assert!(
            close::<S>(actual.number(), expected),
            "{actual:?} vs {expected}"
        );
    }
}

// Scalar binary64 libm probabilities and an analytic seeded Jacobian; neither
// the implementation's canonical sum tree nor its saved softmax is reused.
fn oracle(
    inputs: (&[f64], &[f64], &[f64]),
    (mask, seed): (&[f64], &[f64]),
    scale: f64,
) -> [Vec<f64>; 5] {
    let (query, key, value) = inputs;
    let keys = mask.len();
    let mut output = vec![0.0; 4];
    let mut query_gradient = vec![0.0; 4];
    let mut key_gradient = vec![0.0; keys * 2];
    let mut value_gradient = vec![0.0; keys * 2];
    let mut mask_gradient = vec![0.0; keys];

    for row in 0..2 {
        let scores: Vec<_> = (0..keys)
            .map(|column| {
                (query[row * 2] * key[column * 2] + query[row * 2 + 1] * key[column * 2 + 1])
                    * scale
                    + mask[column]
            })
            .collect();
        let maximum = scores.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        let denominator: f64 = scores.iter().map(|score| (score - maximum).exp()).sum();
        let probabilities: Vec<_> = scores
            .iter()
            .map(|score| (score - maximum).exp() / denominator)
            .collect();

        let probability_gradient: Vec<_> = (0..keys)
            .map(|column| {
                seed[row * 2] * value[column * 2] + seed[row * 2 + 1] * value[column * 2 + 1]
            })
            .collect();

        let dot: f64 = probabilities
            .iter()
            .zip(&probability_gradient)
            .map(|(probability, gradient)| probability * gradient)
            .sum();

        for column in 0..keys {
            let score_gradient = probabilities[column] * (probability_gradient[column] - dot);
            mask_gradient[column] += score_gradient;
            for dimension in 0..2 {
                output[row * 2 + dimension] +=
                    probabilities[column] * value[column * 2 + dimension];
                query_gradient[row * 2 + dimension] +=
                    score_gradient * key[column * 2 + dimension] * scale;
                key_gradient[column * 2 + dimension] +=
                    score_gradient * query[row * 2 + dimension] * scale;
                value_gradient[column * 2 + dimension] +=
                    probabilities[column] * seed[row * 2 + dimension];
            }
        }
    }

    [
        output,
        query_gradient,
        key_gradient,
        value_gradient,
        mask_gradient,
    ]
}

fn seeded<S: Sample>() {
    let query_values = [0.25, -0.5, 1.0, 0.75];
    let seed_values = [0.5, -0.75, 1.25, 0.125];

    for keys in [1, 3, 17] {
        let key_values: Vec<_> = (0..keys * 2)
            .map(|index| (index % 7) as f64 * 0.25 - 0.75)
            .collect();
        let value_values: Vec<_> = (0..keys * 2)
            .map(|index| (index % 11) as f64 * 0.25 - 1.0)
            .collect();
        let mask_values: Vec<_> = (0..keys)
            .map(|index| (index % 5) as f64 * 0.125 - 0.25)
            .collect();

        for scale in [0.5, -0.5] {
            let query = tensor::<S>(&query_values, &[2, 2])
                .requires_grad(true)
                .unwrap();
            let key = tensor::<S>(&key_values, &[keys, 2])
                .requires_grad(true)
                .unwrap();
            let value = tensor::<S>(&value_values, &[keys, 2])
                .requires_grad(true)
                .unwrap();
            let mask = tensor::<S>(&mask_values, &[keys])
                .requires_grad(true)
                .unwrap();

            let expected = oracle(
                (&query_values, &key_values, &value_values),
                (&mask_values, &seed_values),
                scale,
            );

            let output = query
                .scaled_dot_product_attention_with(
                    &key,
                    &value,
                    Some(&mask),
                    AttentionOptions::new().with_scale(Some(scale)),
                )
                .unwrap();
            assert_eq!(output.dtype(), query.dtype());
            check::<S>(&output, &expected[0]);

            let seed = tensor::<S>(&seed_values, &[2, 2]);
            output
                .backward_with(BackwardOptions {
                    seed: Some(seed.clone()),
                    retain: true,
                })
                .unwrap();

            for (operand, expected) in [&query, &key, &value, &mask]
                .into_iter()
                .zip(&expected[1..])
            {
                let gradient = operand.grad().unwrap();
                assert_eq!(gradient.dtype(), operand.dtype());
                check::<S>(&gradient, expected);
            }

            output
                .backward_with(BackwardOptions {
                    seed: Some(seed),
                    retain: false,
                })
                .unwrap();
            check::<S>(
                &query.grad().unwrap(),
                &expected[1]
                    .iter()
                    .map(|value| value * 2.0)
                    .collect::<Vec<_>>(),
            );
        }
    }
}

#[test]
fn f64_and_half_nonuniform_vjps_match_independent_jacobian_and_retained_accumulation() {
    seeded::<f64>();
    seeded::<F16>();
    seeded::<Bf16>();
}

fn boundaries<S: Sample>() {
    let query = tensor::<S>(&[0.0, 0.0], &[2, 1])
        .requires_grad(true)
        .unwrap();
    let key = tensor::<S>(&[0.0], &[1, 1]).requires_grad(true).unwrap();
    let value = tensor::<S>(&[S::SUBNORMAL, -0.0], &[1, 2])
        .requires_grad(true)
        .unwrap();
    let output = query.scaled_dot_product_attention(&key, &value).unwrap();

    assert_eq!(
        output.to_vec::<S>().unwrap()[0].bits(),
        S::encode(S::SUBNORMAL).bits()
    );

    let mask = Tensor::from_slice(&[crate::Bool::from_bool(false)]).unwrap();
    let masked = query
        .scaled_dot_product_attention_with(&key, &value, Some(&mask), AttentionOptions::new())
        .unwrap();
    check::<S>(&masked, &[0.0; 4]);
    masked
        .backward_with(BackwardOptions {
            seed: Some(tensor::<S>(&[0.5, -0.75, 1.25, 0.125], &[2, 2])),
            retain: false,
        })
        .unwrap();
    for operand in [&query, &key, &value] {
        assert!(
            operand
                .grad()
                .unwrap()
                .to_vec::<S>()
                .unwrap()
                .into_iter()
                .all(|value| value.number() == 0.0)
        );
    }

    for exceptional in [f64::INFINITY, f64::NAN] {
        let output = tensor::<S>(&[exceptional], &[1, 1])
            .scaled_dot_product_attention(
                &tensor::<S>(&[1.0], &[1, 1]),
                &tensor::<S>(&[2.0], &[1, 1]),
            )
            .unwrap();
        assert!(output.to_vec::<S>().unwrap()[0].number().is_nan());
    }

    let query = query.detach().requires_grad(true).unwrap();
    let empty_key = tensor::<S>(&[], &[0, 1]).requires_grad(true).unwrap();
    let empty_value = tensor::<S>(&[], &[0, 2]).requires_grad(true).unwrap();
    let empty_mask = tensor::<S>(&[], &[2, 0]).requires_grad(true).unwrap();

    let empty = query
        .scaled_dot_product_attention_with(
            &empty_key,
            &empty_value,
            Some(&empty_mask),
            AttentionOptions::new(),
        )
        .unwrap();

    check::<S>(&empty, &[0.0; 4]);

    empty
        .backward_with(BackwardOptions {
            seed: Some(tensor::<S>(&[-1.0; 4], &[2, 2])),
            retain: false,
        })
        .unwrap();

    assert!(empty_mask.grad().is_none());
    assert!(
        query
            .grad()
            .unwrap()
            .to_vec::<S>()
            .unwrap()
            .into_iter()
            .all(|value| value.bits() == S::encode(-0.0).bits())
    );
    assert!(empty_key.grad().unwrap().to_vec::<S>().unwrap().is_empty());
    assert!(
        empty_value
            .grad()
            .unwrap()
            .to_vec::<S>()
            .unwrap()
            .is_empty()
    );

    let zero_depth = tensor::<S>(&[], &[2, 0]);
    let output = zero_depth
        .scaled_dot_product_attention_with(
            &tensor::<S>(&[], &[3, 0]),
            &tensor::<S>(&[1.0, 4.0, 7.0], &[3, 1]),
            None,
            AttentionOptions::new().with_scale(Some(f64::NAN)),
        )
        .unwrap();
    check::<S>(&output, &[4.0, 4.0]);
}

#[test]
fn new_cells_cover_singleton_subnormal_all_masked_nonfinite_empty_and_zero_depth() {
    boundaries::<f64>();
    boundaries::<F16>();
    boundaries::<Bf16>();
}

fn broadcast<S: Sample>() {
    let query = tensor::<S>(&[0.25, -0.5, 1.0, 0.75], &[1, 2, 2])
        .requires_grad(true)
        .unwrap();
    let key = tensor::<S>(&[0.5, -1.0, 0.0, 0.25, 1.5, 0.5], &[2, 3])
        .transpose(-1, -2)
        .unwrap()
        .unsqueeze(0)
        .unwrap()
        .expand(&[2, 3, 2])
        .unwrap()
        .requires_grad(true)
        .unwrap();
    let value = tensor::<S>(&[1.0, -2.0, 0.5, 3.0, -1.0, 0.25], &[1, 3, 2])
        .requires_grad(true)
        .unwrap();
    let mask = Tensor::from_slice(&[0.125f32, -0.25, 0.5])
        .unwrap()
        .requires_grad(true)
        .unwrap();

    let output = query
        .scaled_dot_product_attention_with(&key, &value, Some(&mask), AttentionOptions::new())
        .unwrap();

    assert_eq!(output.shape(), [2, 2, 2]);
    let expected = oracle(
        (
            &[0.25, -0.5, 1.0, 0.75],
            &[0.5, 0.25, -1.0, 1.5, 0.0, 0.5],
            &[1.0, -2.0, 0.5, 3.0, -1.0, 0.25],
        ),
        (&[0.125, -0.25, 0.5], &[0.5, -0.75, 1.25, 0.125]),
        1.0 / 2.0f64.sqrt(),
    );
    check::<S>(&output, &expected[0].repeat(2));

    output
        .backward_with(BackwardOptions {
            seed: Some(tensor::<S>(
                &[0.5, -0.75, 1.25, 0.125].repeat(2),
                &[2, 2, 2],
            )),
            retain: false,
        })
        .unwrap();

    check::<S>(
        &query.grad().unwrap(),
        &expected[1]
            .iter()
            .map(|value| value * 2.0)
            .collect::<Vec<_>>(),
    );
    check::<S>(&key.grad().unwrap(), &expected[2].repeat(2));
    check::<S>(
        &value.grad().unwrap(),
        &expected[3]
            .iter()
            .map(|value| value * 2.0)
            .collect::<Vec<_>>(),
    );

    for (actual, expected) in mask
        .grad()
        .unwrap()
        .to_vec::<f32>()
        .unwrap()
        .iter()
        .zip(&expected[4])
    {
        assert!((f64::from(*actual) - expected * 2.0).abs() < 2e-6);
    }
}

#[test]
fn broadcast_strided_primal_and_f32_mask_gradients_accumulate_before_narrowing() {
    broadcast::<f64>();
    broadcast::<F16>();
    broadcast::<Bf16>();
}

#[test]
fn causal_upper_left_mask_and_invalid_dtype_or_mask_shape_are_checked() {
    let query = tensor::<f64>(&[0.0, 0.0], &[2, 1]);
    let key = tensor::<f64>(&[0.0; 3], &[3, 1]);
    let value = tensor::<f64>(&[1.0, 4.0, 7.0], &[3, 1]);

    for dtype in [&crate::F64_DTYPE, &crate::F16_DTYPE, &crate::BF16_DTYPE] {
        check::<f64>(
            &query
                .cast(dtype)
                .unwrap()
                .scaled_dot_product_attention_with(
                    &key.cast(dtype).unwrap(),
                    &value.cast(dtype).unwrap(),
                    None,
                    AttentionOptions::new().with_causal(true),
                )
                .unwrap()
                .cast(&crate::F64_DTYPE)
                .unwrap(),
            &[1.0, 2.5],
        );
    }

    let incompatible = tensor::<F16>(&[0.0; 3], &[3, 1]);
    assert_eq!(
        query
            .scaled_dot_product_attention(&incompatible, &value)
            .err()
            .unwrap()
            .kind(),
        ErrorKind::Dtype
    );

    let mask = tensor::<f64>(&[0.0; 8], &[2, 4]);
    assert_eq!(
        query
            .scaled_dot_product_attention_with(&key, &value, Some(&mask), AttentionOptions::new())
            .err()
            .unwrap()
            .kind(),
        ErrorKind::Shape
    );
}

#[test]
fn f64_split_scaling_avoids_an_overflowing_unscaled_contraction() {
    let query = tensor::<f64>(&[1e300], &[1, 1]);
    let key = tensor::<f64>(&[1e300], &[1, 1]);
    let value = tensor::<f64>(&[2.0], &[1, 1]);

    let output = query
        .scaled_dot_product_attention_with(
            &key,
            &value,
            None,
            AttentionOptions::new().with_scale(Some(1e-300)),
        )
        .unwrap();

    check::<f64>(&output, &[2.0]);
}

#[test]
fn independent_checker_rejects_injected_forward_and_seeded_gradient_faults() {
    for (actual, expected) in [(0.75, 0.5), (-0.25, 0.25), (f64::NAN, 0.0)] {
        assert!(!close::<f64>(actual, expected));
        assert!(!close::<F16>(actual, expected));
        assert!(!close::<Bf16>(actual, expected));
    }
}
