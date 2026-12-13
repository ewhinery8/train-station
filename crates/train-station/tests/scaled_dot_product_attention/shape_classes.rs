//! Typed high-rank, grouped-head and transposed layouts against a scalar seeded definition.
use train_station::{
    AttentionOptions, BF16_DTYPE, BackwardOptions, Dtype, F16_DTYPE, F32_DTYPE, F64_DTYPE, Tensor,
};

fn tensor(values: &[f64], shape: &[usize], dtype: &Dtype) -> Tensor {
    Tensor::from_iter(values.iter().copied(), shape)
        .unwrap()
        .cast(dtype)
        .unwrap()
}

fn numbers(tensor: &Tensor) -> Vec<f64> {
    tensor.cast(&F64_DTYPE).unwrap().to_vec::<f64>().unwrap()
}

fn compare(actual: &Tensor, expected: &[f64]) {
    let tolerance = match actual.dtype().name() {
        "f64" => 2e-12,
        "f16" => 5e-4,
        "bf16" => 4e-3,
        _ => 2e-6,
    };

    let actual = numbers(actual);
    assert_eq!(actual.len(), expected.len());

    for (actual, expected) in actual.iter().zip(expected) {
        assert!(
            (actual - expected).abs() <= tolerance * (1.0 + expected.abs()),
            "{actual} != {expected}"
        );
    }
}

fn data(count: usize, salt: usize) -> Vec<f64> {
    (0..count)
        .map(|index| ((index * 5 + salt) % 13) as f64 * 0.125 - 0.75)
        .collect()
}

// Two batches, four query heads, two queries, three keys and width two.
fn definition(inputs: [&[f64]; 3], seed: &[f64], key_heads: usize) -> [Vec<f64>; 4] {
    let [query, key, value] = inputs;
    let mut output = vec![0.0; query.len()];
    let mut query_gradient = vec![0.0; query.len()];
    let mut key_gradient = vec![0.0; key.len()];
    let mut value_gradient = vec![0.0; value.len()];

    for batch in 0..2 {
        for head in 0..4 {
            let key_head = head / (4 / key_heads);
            for row in 0..2 {
                let query_base = ((batch * 4 + head) * 2 + row) * 2;
                let key_base = (batch * key_heads + key_head) * 3 * 2;
                let mut scores = [0.0f64; 3];

                for column in 0..3 {
                    scores[column] = (0..2)
                        .map(|depth| query[query_base + depth] * key[key_base + column * 2 + depth])
                        .sum::<f64>()
                        * 0.5;
                }

                let maximum = scores.iter().copied().fold(f64::NEG_INFINITY, f64::max);
                let weights = scores.map(|score| (score - maximum).exp());
                let denominator = weights.iter().sum::<f64>();
                let probabilities = weights.map(|weight| weight / denominator);

                let mut weight_gradient = [0.0; 3];
                for column in 0..3 {
                    for depth in 0..2 {
                        output[query_base + depth] +=
                            probabilities[column] * value[key_base + column * 2 + depth];
                        value_gradient[key_base + column * 2 + depth] +=
                            probabilities[column] * seed[query_base + depth];
                        weight_gradient[column] +=
                            seed[query_base + depth] * value[key_base + column * 2 + depth];
                    }
                }

                let centered = (0..3)
                    .map(|column| probabilities[column] * weight_gradient[column])
                    .sum::<f64>();

                for column in 0..3 {
                    let score_gradient =
                        probabilities[column] * (weight_gradient[column] - centered) * 0.5;
                    for depth in 0..2 {
                        query_gradient[query_base + depth] +=
                            score_gradient * key[key_base + column * 2 + depth];
                        key_gradient[key_base + column * 2 + depth] +=
                            score_gradient * query[query_base + depth];
                    }
                }
            }
        }
    }

    [output, query_gradient, key_gradient, value_gradient]
}

fn operand((values, shape): (&[f64], &[usize]), dtype: &Dtype, transposed: bool) -> Tensor {
    if !transposed {
        return tensor(values, shape, dtype).requires_grad(true).unwrap();
    }

    let (heads, length, depth) = (shape[1], shape[2], shape[3]);
    let mut storage = Vec::with_capacity(values.len());

    for batch in 0..shape[0] {
        for row in 0..length {
            for head in 0..heads {
                for lane in 0..depth {
                    storage.push(values[((batch * heads + head) * length + row) * depth + lane]);
                }
            }
        }
    }

    // Make the strided operand itself the tracked leaf, so its logical cotangent is observable.
    tensor(&storage, &[shape[0], length, heads, depth], dtype)
        .transpose(1, 2)
        .unwrap()
        .requires_grad(true)
        .unwrap()
}

fn check(dtype: &Dtype, prefix: &[usize], grouped: bool) {
    let key_heads = if grouped { 2 } else { 4 };
    let query_shape = [prefix, &[4, 2, 2]].concat();
    let key_shape = [prefix, &[key_heads, 3, 2]].concat();

    let values = [
        data(32, 1),
        data(2 * key_heads * 6, 3),
        data(2 * key_heads * 6, 7),
    ];
    let seed = data(32, 9);
    let expected = definition([&values[0], &values[1], &values[2]], &seed, key_heads);

    let transposed = prefix.len() == 1;
    let query = operand((&values[0], &query_shape), dtype, transposed);
    let key = operand((&values[1], &key_shape), dtype, transposed);
    let value = operand((&values[2], &key_shape), dtype, transposed);

    let output = query
        .scaled_dot_product_attention_with(
            &key,
            &value,
            None,
            AttentionOptions::new()
                .with_scale(Some(0.5))
                .with_enable_gqa(grouped),
        )
        .unwrap();

    assert_eq!(output.shape(), query_shape);
    assert_eq!(output.dtype(), dtype);
    compare(&output, &expected[0]);

    output
        .backward_with(
            BackwardOptions::new()
                .with_seed(tensor(&seed, &query_shape, dtype))
                .with_retain(false),
        )
        .unwrap();

    for (operand, expected) in [&query, &key, &value].into_iter().zip(&expected[1..]) {
        let gradient = operand.grad().unwrap();
        assert_eq!(gradient.shape(), operand.shape());
        assert_eq!(gradient.dtype(), dtype);
        compare(&gradient, expected);
    }
}

#[test]
fn typed_rank_five_heap_rank_and_blhe_transposes_match_the_grouped_seeded_definition() {
    for dtype in [&F32_DTYPE, &F64_DTYPE, &F16_DTYPE, &BF16_DTYPE] {
        for prefix in [&[2][..], &[1, 2], &[1, 1, 1, 1, 1, 2]] {
            for grouped in [false, true] {
                check(dtype, prefix, grouped);
            }
        }
    }
}

#[test]
#[cfg(target_pointer_width = "64")]
fn huge_empty_attention_keeps_forward_and_seeded_gradients_empty() {
    let huge = 1usize << 32;
    let shape = [huge, huge, 0];

    for dtype in [&F32_DTYPE, &F64_DTYPE, &F16_DTYPE, &BF16_DTYPE] {
        for grouped in [false, true] {
            let query = tensor(&[], &shape, dtype).requires_grad(true).unwrap();
            let key = tensor(&[], &[huge, 0, 0], dtype)
                .requires_grad(true)
                .unwrap();
            let value = tensor(&[], &[huge, 0, 0], dtype)
                .requires_grad(true)
                .unwrap();

            let output = query
                .scaled_dot_product_attention_with(
                    &key,
                    &value,
                    None,
                    AttentionOptions::new().with_enable_gqa(grouped),
                )
                .unwrap();

            assert_eq!(output.shape(), shape);
            assert_eq!(output.dtype(), dtype);
            assert!(numbers(&output).is_empty());

            output
                .backward_with(
                    BackwardOptions::new()
                        .with_seed(tensor(&[], &shape, dtype))
                        .with_retain(false),
                )
                .unwrap();

            for primal in [&query, &key, &value] {
                let gradient = primal.grad().unwrap();
                assert_eq!(gradient.shape(), primal.shape());
                assert_eq!(gradient.dtype(), dtype);
                assert!(numbers(&gradient).is_empty());
            }
        }
    }
}
