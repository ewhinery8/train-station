//! Scalar Jacobian oracle with independently decoded random coordinates.

use crate::ops::scaled_dot_product_attention::AttentionOptions;
use crate::ops::scaled_dot_product_attention::tests::dtyped_tests::{Sample, tensor};
use crate::{BackwardOptions, Bf16, F16, GeneratorState, Tensor};

impl Sample for f32 {
    const TOLERANCE: f64 = 2e-5;
    const SUBNORMAL: f64 = f32::from_bits(1) as f64;
    fn encode(value: f64) -> Self {
        value as f32
    }
    fn number(self) -> f64 {
        f64::from(self)
    }
    fn bits(self) -> u64 {
        u64::from(self.to_bits())
    }
}

const KEY: GeneratorState = GeneratorState {
    seed: 51,
    counter: 7,
};

pub(in super::super) fn multiplier(index: usize, probability: f64) -> f64 {
    fn mix(mut word: u64) -> u64 {
        word = (word ^ (word >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
        word = (word ^ (word >> 27)).wrapping_mul(0x94d049bb133111eb);
        word ^ (word >> 31)
    }

    if probability == 0.0 {
        return 1.0;
    }
    if probability == 1.0 {
        return 0.0;
    }

    let word =
        mix(mix(KEY.seed)
            .wrapping_add((KEY.counter + index as u64).wrapping_mul(0x9e3779b97f4a7c15)));
    let draw = (word >> 40) as f64 / 16_777_216.0;

    if draw >= probability {
        1.0 / (1.0 - probability)
    } else {
        0.0
    }
}

fn close<S: Sample>(actual: f64, expected: f64) -> bool {
    actual.is_finite() && (actual - expected).abs() <= S::TOLERANCE * (1.0 + expected.abs())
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

fn seeded<S: Sample>((heads, key_heads, value_heads): (usize, usize, usize), columns: usize) {
    let query_values: Vec<_> = (0..heads * 2)
        .map(|index| (index % 7) as f64 * 0.25 - 0.5)
        .collect();
    let key_values: Vec<_> = (0..key_heads * columns)
        .map(|index| (index % 5) as f64 * 0.25 - 0.5)
        .collect();
    let value_values: Vec<_> = (0..value_heads * columns)
        .map(|index| (index % 11) as f64 * 0.25 - 1.0)
        .collect();
    let mask_values: Vec<_> = (0..columns)
        .map(|index| (index % 3) as f64 * 0.125)
        .collect();
    let seeds: Vec<_> = (0..heads * 2)
        .map(|index| (index % 5) as f64 * 0.25 - 0.375)
        .collect();

    for probability in [0.0, 0.5, 1.0] {
        let query = tensor::<S>(&query_values, &[heads, 2, 1])
            .requires_grad(true)
            .unwrap();
        let key = tensor::<S>(&key_values, &[key_heads, columns, 1])
            .requires_grad(true)
            .unwrap();
        let value = tensor::<S>(&value_values, &[value_heads, columns, 1])
            .requires_grad(true)
            .unwrap();
        let mask = tensor::<S>(&mask_values, &[columns])
            .requires_grad(true)
            .unwrap();

        let expected = oracle(
            (&query_values, &key_values, &value_values),
            (&mask_values, &seeds),
            (heads, key_heads, value_heads, probability),
        );

        let output = query
            .scaled_dot_product_attention_with(
                &key,
                &value,
                Some(&mask),
                AttentionOptions::new()
                    .with_enable_gqa(true)
                    .with_scale(Some(-0.5))
                    .with_dropout_p(probability)
                    .with_generator(KEY),
            )
            .unwrap();

        assert_eq!(output.dtype(), query.dtype());
        assert_eq!(output.shape(), [heads, 2, 1]);
        check::<S>(&output, &expected[0]);
        for retain in [true, false] {
            output
                .backward_with(BackwardOptions {
                    seed: Some(tensor::<S>(&seeds, &[heads, 2, 1])),
                    retain,
                })
                .unwrap();
            for (operand, expected) in [&query, &key, &value, &mask]
                .into_iter()
                .zip(&expected[1..])
            {
                let expected: Vec<_> = expected
                    .iter()
                    .map(|value| value * if retain { 1.0 } else { 2.0 })
                    .collect();
                assert_eq!(operand.grad().unwrap().dtype(), operand.dtype());
                check::<S>(&operand.grad().unwrap(), &expected);
            }
        }

        assert!(!close::<S>(expected[0][0] + 1.0, expected[0][0]));
    }
}

fn oracle(
    (query, key, value): (&[f64], &[f64], &[f64]),
    (mask, seeds): (&[f64], &[f64]),
    (heads, key_heads, value_heads, probability): (usize, usize, usize, f64),
) -> [Vec<f64>; 5] {
    let columns = mask.len();
    let mut output = vec![0.0; query.len()];
    let mut query_gradient = vec![0.0; query.len()];
    let mut key_gradient = vec![0.0; key.len()];
    let mut value_gradient = vec![0.0; value.len()];
    let mut mask_gradient = vec![0.0; mask.len()];

    for row in 0..query.len() {
        let head = row / 2;
        let key_head = head / (heads / key_heads);
        let value_head = head / (heads / value_heads);

        let scores: Vec<_> = (0..columns)
            .map(|column| query[row] * key[key_head * columns + column] * -0.5 + mask[column])
            .collect();
        let maximum = scores.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        let total: f64 = scores.iter().map(|score| (score - maximum).exp()).sum();
        let probabilities: Vec<_> = scores
            .iter()
            .map(|score| (score - maximum).exp() / total)
            .collect();

        let gradients: Vec<_> = (0..columns)
            .map(|column| {
                seeds[row]
                    * value[value_head * columns + column]
                    * multiplier(row * columns + column, probability)
            })
            .collect();

        let delta: f64 = probabilities
            .iter()
            .zip(&gradients)
            .map(|(probability, upstream)| probability * upstream)
            .sum();

        for column in 0..columns {
            let scale = multiplier(row * columns + column, probability);
            output[row] += probabilities[column] * scale * value[value_head * columns + column];
            let score_gradient = probabilities[column] * (gradients[column] - delta);
            query_gradient[row] += score_gradient * key[key_head * columns + column] * -0.5;
            key_gradient[key_head * columns + column] += score_gradient * query[row] * -0.5;
            value_gradient[value_head * columns + column] +=
                seeds[row] * probabilities[column] * scale;
            mask_gradient[column] += score_gradient;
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

fn cases<S: Sample>() {
    for columns in [1, 3, 17] {
        for heads in [(1, 1, 1), (4, 1, 1), (4, 2, 2), (4, 1, 2)] {
            seeded::<S>(heads, columns);
        }
    }
}

#[test]
fn grouped_dropout_forward_seeded_retained_vjps_and_faults_match_scalar_oracle() {
    cases::<f32>();
    cases::<f64>();
    cases::<F16>();
    cases::<Bf16>();
}
