//! `backward` and `backward_with`: seeds, retained graphs and failure state.
use crate::common::*;

#[test]
fn the_implicit_seed_requires_a_rank_zero_real_output() {
    let x = leaf(&[1.0, 2.0, 3.0]);

    // PyTorch accepts any single-element output; this library requires rank 0.
    let one_element = x.narrow(0, 0, 1).unwrap();
    assert_eq!(kind(one_element.backward()), ErrorKind::Gradient);
    assert_eq!(kind(x.square().unwrap().backward()), ErrorKind::Gradient);
    assert!(x.grad().is_none());

    // The same output with an explicit seed of its own shape is accepted.
    one_element.backward_with(seeded(plain(&[1.0]))).unwrap();
    assert_eq!(gradient(&x), [1.0, 0.0, 0.0]);
}

#[test]
fn a_seed_scales_the_gradient_and_must_match_shape_and_dtype() {
    let x = leaf(&[1.0, 2.0, 3.0]);
    let weights = plain(&[0.5, -2.0, 4.0]);
    x.square()
        .unwrap()
        .backward_with(seeded(weights.clone()))
        .unwrap();
    assert_eq!(gradient(&x), [1.0, -8.0, 24.0]);

    let y = leaf(&[1.0, 2.0]);
    let output = y.square().unwrap();
    assert_eq!(
        kind(output.backward_with(seeded(plain(&[1.0, 1.0, 1.0])))),
        ErrorKind::Shape
    );
    assert_eq!(
        kind(output.backward_with(seeded(Tensor::scalar(1.0f32).unwrap()))),
        ErrorKind::Shape
    );
    let wide = plain(&[1.0, 1.0]).cast(&F64_DTYPE).unwrap();
    assert_eq!(kind(output.backward_with(seeded(wide))), ErrorKind::Dtype);
    let half = plain(&[1.0, 1.0]).cast(&F16_DTYPE).unwrap();
    assert_eq!(kind(output.backward_with(seeded(half))), ErrorKind::Dtype);
}

#[test]
fn a_refused_seed_publishes_nothing_and_leaves_the_graph_usable() {
    let x = leaf(&[1.0, 2.0]);
    let output = x.square().unwrap();

    for bad in [plain(&[1.0]), plain(&[1.0, 1.0, 1.0])] {
        assert_eq!(kind(output.backward_with(seeded(bad))), ErrorKind::Shape);
        assert!(x.grad().is_none());
    }

    // The refusals came before consumption: a valid pass still works, once.
    output.backward_with(seeded(plain(&[1.0, 1.0]))).unwrap();
    assert_eq!(gradient(&x), [2.0, 4.0]);
    assert_eq!(
        kind(output.backward_with(seeded(plain(&[1.0, 1.0])))),
        ErrorKind::Gradient
    );
    assert_eq!(gradient(&x), [2.0, 4.0]);
}

#[test]
fn a_pass_consumes_the_graph_unless_it_retains_it() {
    let x = leaf(&[2.0]);
    let loss = x.square().unwrap().sum().unwrap();

    loss.backward_with(retain()).unwrap();
    loss.backward_with(retain()).unwrap();
    assert_eq!(gradient(&x), [8.0]);

    loss.backward().unwrap();
    assert_eq!(gradient(&x), [12.0]);
    assert_eq!(kind(loss.backward()), ErrorKind::Gradient);
    assert_eq!(kind(loss.backward_with(retain())), ErrorKind::Gradient);
    assert_eq!(gradient(&x), [12.0]);

    // A new forward pass from the same leaf is independent of the consumed one.
    x.square().unwrap().sum().unwrap().backward().unwrap();
    assert_eq!(gradient(&x), [16.0]);
}

#[test]
fn backward_needs_recorded_history_and_a_float_or_seeded_complex_output() {
    let untracked = plain(&[1.0]).sum().unwrap();
    assert_eq!(kind(untracked.backward()), ErrorKind::Gradient);

    let x = leaf(&[1.0, 2.0]);
    let scalar = x.sum().unwrap();

    for dtype in [&I32_DTYPE, &BOOL_DTYPE, &U8_DTYPE] {
        let output = scalar.cast(dtype).unwrap();
        assert_eq!(
            kind(output.backward()),
            ErrorKind::Gradient,
            "{:?}",
            dtype.identity()
        );
    }

    // A complex output refuses the implicit seed and accepts an explicit one.
    let z = Tensor::from_slice(&[1.0f32, 2.0])
        .unwrap()
        .cast(&C64_DTYPE)
        .unwrap()
        .requires_grad(true)
        .unwrap();
    assert_eq!(kind(z.backward()), ErrorKind::Gradient);
    let seed = Tensor::from_slice(&[1.0f32, 1.0])
        .unwrap()
        .cast(&C64_DTYPE)
        .unwrap();
    z.backward_with(seeded(seed)).unwrap();
    assert!(z.grad().is_some());
}

#[test]
fn a_leaf_is_its_own_output_and_receives_the_seed() {
    let x = Tensor::scalar(5.0f32).unwrap().requires_grad(true).unwrap();
    x.backward().unwrap();
    assert_eq!(gradient(&x), [1.0]);
    x.backward_with(seeded(Tensor::scalar(-2.0f32).unwrap()))
        .unwrap();
    assert_eq!(gradient(&x), [-1.0]);
}

#[test]
fn recording_mode_does_not_change_what_a_pass_publishes() {
    let x = leaf(&[3.0]);
    let loss = x.square().unwrap().sum().unwrap();
    {
        let _guard = no_grad();
        loss.backward().unwrap();
    }
    assert_eq!(gradient(&x), [6.0]);

    // The published gradient is a detached value: nothing was recorded for it.
    let published = x.grad().unwrap();
    assert_eq!(
        kind(published.sum().unwrap().backward()),
        ErrorKind::Gradient
    );
}

#[test]
fn nonfinite_and_signed_zero_seeds_propagate_without_refusal() {
    let x = leaf(&[1.0, 2.0, 3.0]);
    x.mul(&plain(&[2.0, 2.0, 2.0]))
        .unwrap()
        .backward_with(seeded(plain(&[f32::NAN, f32::INFINITY, -0.0])))
        .unwrap();

    let gradient = gradient(&x);
    assert!(gradient[0].is_nan());
    assert_eq!(gradient[1], f32::INFINITY);
    assert_eq!(gradient[2].to_bits(), (-0.0f32).to_bits());
}
