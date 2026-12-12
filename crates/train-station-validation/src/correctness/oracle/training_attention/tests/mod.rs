use super::evaluate;
use crate::contract::AttentionWords;

#[test]
fn grouped_heads_repeat_values_and_sum_nonuniform_cotangents_at_the_original_heads() {
    let shapes = vec![vec![1, 4, 1, 1], vec![1, 2, 1, 1], vec![1, 2, 1, 1]];
    let inputs = vec![vec![0.0; 4], vec![0.0; 2], vec![2.0, 3.0]];
    let attributes = AttentionWords([2, 0, 0.5f64.to_bits()])
        .with_enable_gqa(true)
        .encode();
    let seed = [1.0, -0.5, 2.0, 0.25];

    let (output, gradients) = evaluate((&inputs, &shapes), &attributes, Some(&seed)).unwrap();

    assert_eq!(output, [2.0, 2.0, 3.0, 3.0]);
    assert_eq!(gradients, [vec![0.0; 4], vec![0.0; 2], vec![0.5, 2.25]]);

    let narrow: Vec<_> = inputs
        .iter()
        .map(|input| input.iter().map(|&value| value as f32).collect())
        .collect();
    let narrow_seed: Vec<_> = seed.iter().map(|&value| value as f32).collect();

    let bounds = crate::correctness::oracle::training_attention_bounds::evaluate(
        (
            "scaled_dot_product_attention",
            &narrow,
            &shapes,
            &attributes,
        ),
        Some(&narrow_seed),
    )
    .unwrap();

    for (bounded, expected) in bounds.gradients[2].iter().zip([0.5, 2.25]) {
        assert!(bounded.lo <= expected && expected <= bounded.hi);
        assert!(bounded.hi < expected + 1.0);
    }
}

fn narrow(values: &[Vec<f64>]) -> Vec<Vec<f32>> {
    values
        .iter()
        .map(|input| input.iter().map(|&value| value as f32).collect())
        .collect()
}

#[test]
fn excluded_pairs_ignore_nonfinite_values_and_a_row_without_pairs_is_zero() {
    let shapes = vec![vec![2, 1], vec![2, 1], vec![2, 1], vec![2, 2]];
    let inputs = vec![
        vec![0.5, -0.5],
        vec![1.0, 2.0],
        vec![3.0, f64::INFINITY],
        vec![1.0, 0.0, 0.0, 0.0],
    ];
    let attributes = AttentionWords([0, 1, 0]).encode();
    let seed = [1.0, 1.0];

    let (output, gradients) = evaluate((&inputs, &shapes), &attributes, Some(&seed)).unwrap();

    assert_eq!(output, [3.0, 0.0]);
    assert_eq!(gradients[..3], [vec![0.0; 2], vec![0.0; 2], vec![1.0, 0.0]]);

    let bounds = crate::correctness::oracle::training_attention_bounds::evaluate(
        (
            "scaled_dot_product_attention",
            &narrow(&inputs),
            &shapes,
            &attributes,
        ),
        Some(&[1.0, 1.0]),
    )
    .unwrap();

    for (bounded, expected) in bounds.output.iter().zip([3.0, 0.0]) {
        assert!(bounded.lo <= expected && expected <= bounded.hi);
    }
    for (bounded, expected) in bounds.gradients[2].iter().zip([1.0, 0.0]) {
        assert!(bounded.lo <= expected && expected <= bounded.hi);
    }
    for bounded in bounds.gradients[..2].iter().flatten() {
        assert!(bounded.lo == 0.0 && bounded.hi == 0.0);
    }

    let (output, zeros) = super::exclusion_zeros((&narrow(&inputs), &shapes), &attributes).unwrap();

    assert_eq!(output, [false, true]);
    assert_eq!(
        zeros[..3],
        [vec![false, true], vec![false, true], vec![false, true]]
    );
}

#[test]
fn the_score_scale_multiplies_the_query_once_as_one_f32() {
    let shapes = vec![vec![1, 1], vec![2, 1], vec![2, 1]];
    let inputs = vec![vec![0.3], vec![0.5, -0.25], vec![1.0, 2.0]];
    let attributes = AttentionWords([2, 0, 1e-40f64.to_bits()]).encode();

    let bounds = crate::correctness::oracle::training_attention_bounds::evaluate(
        (
            "scaled_dot_product_attention",
            &narrow(&inputs),
            &shapes,
            &attributes,
        ),
        Some(&[1.0]),
    )
    .unwrap();

    // Both probabilities round to one half, so the score gradients are -1/4 and +1/4; the
    // key gradient multiplies them by the subnormal scaled query.
    let scaled = 0.3f32 * 1e-40f64 as f32;
    for (bounded, gradient) in bounds.gradients[1].iter().zip([-0.25f32, 0.25]) {
        let expected = f64::from(gradient * scaled);
        assert!(bounded.lo <= expected && expected <= bounded.hi);
    }
}
