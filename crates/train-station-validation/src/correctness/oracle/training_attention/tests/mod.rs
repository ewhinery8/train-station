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
