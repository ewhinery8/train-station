use crate::{BackwardOptions, Tensor};

#[test]
fn max_gradient_matches_the_real_reciprocal() {
    let input = Tensor::scalar(f32::MAX)
        .unwrap()
        .requires_grad(true)
        .unwrap();

    input
        .log10()
        .unwrap()
        .backward_with(BackwardOptions {
            seed: Some(Tensor::scalar(1.0f32).unwrap()),
            ..Default::default()
        })
        .unwrap();

    let actual = input.grad().unwrap().to_vec::<f32>().unwrap()[0];
    let truth = 1.0 / (f64::from(f32::MAX) * std::f64::consts::LN_10);
    assert_eq!(actual.to_bits(), (truth as f32).to_bits());
    assert!(actual.is_subnormal());
}
