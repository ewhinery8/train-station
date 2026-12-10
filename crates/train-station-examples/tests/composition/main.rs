//! Shared and frozen parameters, a four-update feed-forward agreement against an independent f64
//! trajectory, duplicate parameter names and the residual block, against independent f64
//! references.
mod dense_sequence;
#[path = "../support/mod.rs"]
mod support;

use train_station::Tensor;
use train_station_examples::layers::Activation;
use train_station_examples::layers::feedforward::ResidualFeedforward;
use train_station_examples::store::{Builder, Initializer, Parameters};

use support::{assert_close, bits, gradient_values, tensor, values, wide};

#[test]
fn duplicate_names_are_rejected() {
    let mut store = Parameters::new();
    store.add("w", Tensor::zeros(&[1]).unwrap()).unwrap();
    assert!(store.add("w", Tensor::zeros(&[1]).unwrap()).is_err());
    assert!(store.add_buffer("w", Tensor::zeros(&[1]).unwrap()).is_err());
    assert!(store.add("", Tensor::zeros(&[1]).unwrap()).is_err());
}

#[test]
fn residual_block_adds_the_identity_path_and_matches_f64() {
    let mut builder = Builder::new(Initializer::random(6));
    let block = ResidualFeedforward::new(&mut builder, "r", (4, 6, Activation::Tanh)).unwrap();
    let mut store = builder.finish();

    let input = tensor(&[3, 4], 51).detach().requires_grad(true).unwrap();
    let output = block.forward(&store, &input).unwrap();

    let update = block
        .inner
        .forward(&store, &block.norm.forward(&store, &input).unwrap())
        .unwrap();

    let sum: Vec<f64> = wide(&input)
        .iter()
        .zip(wide(&update))
        .map(|(left, right)| left + right)
        .collect();
    assert_close(&values(&output), &sum, "residual sum");

    // d(sum(x + f(x)))/dx = 1 + df/dx: for a zero-update block the gradient is exactly one.
    // Zeroing every parameter (the gain included) makes the update exactly zero.
    let zeros = store
        .parameters()
        .iter()
        .map(|parameter| Tensor::zeros(parameter.shape()).unwrap())
        .collect();
    store.assign(zeros).unwrap();

    let identity = block.forward(&store, &input).unwrap();
    assert_eq!(bits(&identity), bits(&input.detach()));
    identity.sum().unwrap().backward().unwrap();
    assert_eq!(gradient_values(&input), vec![1.0; 12]);
}
