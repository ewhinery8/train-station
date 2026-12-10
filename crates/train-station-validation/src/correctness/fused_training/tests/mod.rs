//! Dropout statistics and grouped-query ratios for scaled dot-product attention.
//!
//! Positive dropout is checked against this repository's uniform recipe and a
//! Bernoulli count. It is not compared bitwise with LibTorch, whose generator
//! is a different stream. The ratio-2 oracle is independent scalar softmax;
//! singleton and equal-head ratios stay in the shared broadcast cases.

use train_station::{
    AttentionOptions, BackwardOptions, Distribution, ErrorKind, GeneratorState, Tensor,
};

use crate::contract::AttentionWords;

const KEY: GeneratorState = GeneratorState::new(51).with_counter(7);

fn close(actual: f64, expected: f64) -> bool {
    actual.is_finite() && (actual - expected).abs() <= 2e-12 * (1.0 + expected.abs())
}

fn check(actual: &Tensor, expected: &[f64]) {
    let actual = actual.to_vec::<f64>().unwrap();
    assert_eq!(actual.len(), expected.len());
    for (actual, &expected) in actual.iter().zip(expected) {
        assert!(close(*actual, expected), "{actual} vs {expected}");
    }
}

#[test]
fn dropout_p0_matches_the_default_call_and_words_keep_the_historical_payload() {
    let query = Tensor::from_slice(&[0.25f32, -0.5, 1.0, 0.75])
        .unwrap()
        .reshape(&[2, 2])
        .unwrap();
    let key = Tensor::from_slice(&[0.5f32, -1.0, 0.0, 0.25, 1.5, 0.5])
        .unwrap()
        .reshape(&[3, 2])
        .unwrap();
    let value = Tensor::from_slice(&[1.0f32, -2.0, 0.5])
        .unwrap()
        .reshape(&[3, 1])
        .unwrap();
    let expected = query
        .scaled_dot_product_attention(&key, &value)
        .unwrap()
        .to_vec::<f32>()
        .unwrap();
    let actual = query
        .scaled_dot_product_attention_with(
            &key,
            &value,
            None,
            AttentionOptions::new().with_dropout_p(0.0),
        )
        .unwrap()
        .to_vec::<f32>()
        .unwrap();

    assert_eq!(
        expected
            .iter()
            .map(|value| value.to_bits())
            .collect::<Vec<_>>(),
        actual
            .iter()
            .map(|value| value.to_bits())
            .collect::<Vec<_>>()
    );

    let historical = AttentionWords([3, 2, 0.5f64.to_bits()]);
    assert_eq!(historical.encode().len(), 24);
    let options = historical.options().unwrap();
    assert!(options.causal());
    assert!(!options.enable_gqa());
    assert_eq!(options.dropout_p().to_bits(), 0);
    assert_eq!(options.scale().unwrap().to_bits(), 0.5f64.to_bits());
    let grouped = historical.with_enable_gqa(true).with_dropout_p(0.25);
    let options = grouped.options().unwrap();
    assert!(options.enable_gqa());
    assert_eq!(options.dropout_p().to_bits(), 0.25f64.to_bits());
    assert!(AttentionWords([8, 0, 0]).options().is_err());
    assert_eq!(
        query
            .scaled_dot_product_attention_with(
                &key,
                &value,
                None,
                AttentionOptions::new().with_dropout_p(1.5),
            )
            .map(|_| ())
            .unwrap_err()
            .kind(),
        ErrorKind::Shape
    );
}

#[test]
fn positive_dropout_replays_the_uniform_recipe_and_keeps_a_bernoulli_share() {
    let count = 4096;
    let query = Tensor::zeros(&[count, 1]).unwrap();
    let key = Tensor::zeros(&[1, 1]).unwrap();
    let value = Tensor::from_slice(&[1.0f32])
        .unwrap()
        .reshape(&[1, 1])
        .unwrap();
    let options = AttentionOptions::new()
        .with_dropout_p(0.5)
        .with_generator(KEY);

    let actual = query
        .scaled_dot_product_attention_with(&key, &value, None, options)
        .unwrap()
        .to_vec::<f32>()
        .unwrap();
    let recipe = Tensor::uniform(&[count, 1], KEY, Distribution::new(0.0, 1.0))
        .unwrap()
        .ge(&Tensor::scalar(0.5f32).unwrap())
        .unwrap()
        .cast(&train_station::F32_DTYPE)
        .unwrap()
        .div(&Tensor::scalar(0.5f32).unwrap())
        .unwrap()
        .to_vec::<f32>()
        .unwrap();

    assert_eq!(actual, recipe);
    let kept = actual.iter().filter(|value| **value != 0.0).count();
    assert!((1800..2300).contains(&kept), "kept {kept} of {count}");

    let repeated = query
        .scaled_dot_product_attention_with(&key, &value, None, options)
        .unwrap()
        .to_vec::<f32>()
        .unwrap();
    assert_eq!(actual, repeated);
    let zeros = query
        .scaled_dot_product_attention_with(&key, &value, None, options.with_dropout_p(1.0))
        .unwrap()
        .to_vec::<f32>()
        .unwrap();

    assert!(zeros.iter().all(|value| value.to_bits() == 0));
}

fn oracle(
    (query, key, value): (&[f64], &[f64], &[f64]),
    seed: &[f64],
    (query_heads, key_heads, columns, scale): (usize, usize, usize, f64),
) -> [Vec<f64>; 4] {
    let mut output = vec![0.0; query_heads];
    let mut query_gradient = vec![0.0; query_heads];
    let mut key_gradient = vec![0.0; key_heads * columns];
    let mut value_gradient = vec![0.0; key_heads * columns];

    for head in 0..query_heads {
        let key_head = head / (query_heads / key_heads);
        let scores: Vec<_> = (0..columns)
            .map(|column| query[head] * key[key_head * columns + column] * scale)
            .collect();
        let maximum = scores.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        let total: f64 = scores.iter().map(|score| (score - maximum).exp()).sum();
        let probabilities: Vec<_> = scores
            .iter()
            .map(|score| (score - maximum).exp() / total)
            .collect();
        let upstream: Vec<_> = (0..columns)
            .map(|column| seed[head] * value[key_head * columns + column])
            .collect();
        let delta: f64 = probabilities
            .iter()
            .zip(&upstream)
            .map(|(probability, upstream)| probability * upstream)
            .sum();

        for column in 0..columns {
            output[head] += probabilities[column] * value[key_head * columns + column];
            let score_gradient = probabilities[column] * (upstream[column] - delta);
            query_gradient[head] += score_gradient * key[key_head * columns + column] * scale;
            key_gradient[key_head * columns + column] += score_gradient * query[head] * scale;
            value_gradient[key_head * columns + column] += seed[head] * probabilities[column];
        }
    }

    [output, query_gradient, key_gradient, value_gradient]
}

#[test]
fn grouped_query_ratios_match_the_scalar_oracle_and_reject_a_planted_fault() {
    let query_values = [0.25, -0.5, 0.75, -0.25];
    let key_values = [0.5, -0.25, 1.0, 0.0];
    let value_values = [1.0, -1.0, 0.5, 2.0];
    let seed = [0.5, -0.25, 0.75, -0.125];

    for (query_heads, key_heads) in [(4, 1), (4, 2), (2, 2)] {
        let columns = 2;
        let query = Tensor::from_iter(
            query_values.into_iter().take(query_heads),
            &[query_heads, 1, 1],
        )
        .unwrap()
        .requires_grad(true)
        .unwrap();
        let key = Tensor::from_iter(
            key_values.into_iter().take(key_heads * columns),
            &[key_heads, columns, 1],
        )
        .unwrap()
        .requires_grad(true)
        .unwrap();
        let value = Tensor::from_iter(
            value_values.into_iter().take(key_heads * columns),
            &[key_heads, columns, 1],
        )
        .unwrap()
        .requires_grad(true)
        .unwrap();

        let expected = oracle(
            (
                &query_values[..query_heads],
                &key_values[..key_heads * columns],
                &value_values[..key_heads * columns],
            ),
            &seed[..query_heads],
            (query_heads, key_heads, columns, 0.5),
        );

        let output = query
            .scaled_dot_product_attention_with(
                &key,
                &value,
                None,
                AttentionOptions::new()
                    .with_enable_gqa(true)
                    .with_scale(Some(0.5)),
            )
            .unwrap();

        assert_eq!(output.shape(), [query_heads, 1, 1]);
        check(&output, &expected[0]);
        output
            .backward_with(
                BackwardOptions::new()
                    .with_seed(
                        Tensor::from_iter(seed.into_iter().take(query_heads), &[query_heads, 1, 1])
                            .unwrap(),
                    )
                    .with_retain(false),
            )
            .unwrap();

        check(&query.grad().unwrap(), &expected[1]);
        check(&key.grad().unwrap(), &expected[2]);
        check(&value.grad().unwrap(), &expected[3]);

        assert!(!close(expected[0][0] + 1.0, expected[0][0]));
    }
}
