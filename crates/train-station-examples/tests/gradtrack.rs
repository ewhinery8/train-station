//! GradTrack contracts the tutorials teach: consumed history, accumulation, recording modes,
//! leaf updates, clones and snapshots, seeded backward and functional higher-order gradients.
mod support;

use train_station::{
    BackwardOptions, ErrorKind, GradientOptions, Tensor, TensorError, enable_grad, no_grad,
};

use support::{assert_close, bits, values};

fn leaf(values: &[f32]) -> Tensor {
    Tensor::from_slice(values)
        .unwrap()
        .requires_grad(true)
        .unwrap()
}

fn grad_values(tensor: &Tensor) -> Vec<f32> {
    values(&tensor.grad().expect("a published gradient"))
}

fn failure(result: Result<(), TensorError>) -> (ErrorKind, String) {
    let error = result.expect_err("the operation must fail");
    (error.kind(), error.to_string())
}

#[test]
fn consumed_history_is_a_gradient_error_and_retain_allows_reuse() {
    let x = leaf(&[1.0, 2.0, 3.0]);
    let loss = x.square().unwrap().sum().unwrap();
    loss.backward().unwrap();

    let (kind, message) = failure(loss.backward());
    assert_eq!(kind, ErrorKind::Gradient);
    assert!(message.contains("already been consumed"), "{message}");
    assert_eq!(
        grad_values(&x),
        [2.0, 4.0, 6.0],
        "the failed pass publishes nothing"
    );

    x.zero_grad().unwrap();
    let retained = x.square().unwrap().sum().unwrap();
    for _ in 0..2 {
        retained
            .backward_with(BackwardOptions::new().with_retain(true))
            .unwrap();
    }
    assert_eq!(grad_values(&x), [4.0, 8.0, 12.0]);
}

#[test]
fn gradients_accumulate_until_zero_grad_and_seeds_scale_them() {
    let x = leaf(&[1.0, 2.0, 3.0]);

    for expected in [[2.0, 4.0, 6.0], [4.0, 8.0, 12.0]] {
        x.square().unwrap().sum().unwrap().backward().unwrap();
        assert_eq!(grad_values(&x), expected);
    }

    x.zero_grad().unwrap();
    assert!(x.grad().is_none());

    let seed = Tensor::from_slice(&[1.0f32, 0.5, 0.25]).unwrap();
    x.square()
        .unwrap()
        .backward_with(BackwardOptions::new().with_seed(seed).with_retain(false))
        .unwrap();

    assert_eq!(grad_values(&x), [2.0, 2.0, 1.5]);

    let nonscalar = x.square().unwrap().backward();
    assert_eq!(
        failure(nonscalar).0,
        ErrorKind::Gradient,
        "a non-scalar output needs a seed"
    );
}

#[test]
fn retain_grad_detach_and_untracked_outputs() {
    let x = leaf(&[1.0, 2.0, 3.0]);
    let middle = x.mul(&Tensor::scalar(2.0f32).unwrap()).unwrap();
    middle.retain_grad().unwrap();
    middle.square().unwrap().sum().unwrap().backward().unwrap();

    assert_eq!(grad_values(&middle), [4.0, 8.0, 12.0]);
    assert_eq!(grad_values(&x), [8.0, 16.0, 24.0]);

    x.zero_grad().unwrap();
    x.mul(&x.detach())
        .unwrap()
        .sum()
        .unwrap()
        .backward()
        .unwrap();
    assert_eq!(grad_values(&x), [1.0, 2.0, 3.0], "detach is a constant");

    let untracked = {
        let _guard = no_grad();
        x.mul(&x).unwrap()
    };
    let (kind, _) = failure(untracked.sum().unwrap().backward());
    assert_eq!(kind, ErrorKind::Gradient);

    let (kind, _) = failure(Tensor::scalar(1.0f32).unwrap().retain_grad());
    assert_eq!(
        kind,
        ErrorKind::Gradient,
        "retain_grad needs a tracked tensor"
    );
}

#[test]
fn enable_grad_nests_inside_no_grad() {
    let x = leaf(&[1.0, 2.0]);
    let _outer = no_grad();
    {
        let _inner = enable_grad();
        x.square().unwrap().sum().unwrap().backward().unwrap();
    }
    assert_eq!(grad_values(&x), [2.0, 4.0]);
    let (kind, _) = failure(x.square().unwrap().sum().unwrap().backward());
    assert_eq!(kind, ErrorKind::Gradient, "the outer mode is restored");
}

#[test]
fn a_leaf_updates_only_under_no_grad_and_old_clones_go_stale() {
    let mut weight = leaf(&[1.0, -2.0]);
    let stale = weight.clone();
    let snapshot = weight.detach();
    weight.square().unwrap().sum().unwrap().backward().unwrap();

    let step = weight
        .grad()
        .unwrap()
        .mul(&Tensor::scalar(0.1f32).unwrap())
        .unwrap();

    let (kind, message) = failure(weight.sub_(&step));
    assert_eq!(kind, ErrorKind::Gradient);
    assert!(
        message.contains("in-place update on a requires-grad leaf"),
        "{message}"
    );

    assert_eq!(
        values(&weight),
        [1.0, -2.0],
        "the failed update changed nothing"
    );

    {
        let _guard = no_grad();
        weight.sub_(&step).unwrap();
    }

    assert_close(&values(&weight), &[0.8, -1.6], "updated");
    assert_eq!(
        grad_values(&weight),
        [2.0, -4.0],
        "the update preserves the gradient"
    );
    assert!(
        stale.grad().is_none(),
        "old generation cannot observe the gradient"
    );
    assert_eq!(
        values(&snapshot),
        [1.0, -2.0],
        "a detached snapshot never changes"
    );

    let (kind, message) = failure(stale.zero_grad());
    assert_eq!(kind, ErrorKind::Gradient);
    assert!(message.contains("stale"), "{message}");

    // The updated handle is still a leaf and records the next pass.
    weight.square().unwrap().sum().unwrap().backward().unwrap();
    assert_close(
        &grad_values(&weight),
        &[3.6, -7.2],
        "post-update accumulation",
    );

    weight.zero_grad().unwrap();
    assert!(
        weight.grad().is_none(),
        "explicit reset clears the gradient"
    );
}

#[test]
fn a_clone_shares_the_leaf_and_detach_makes_a_new_one() {
    let weight = leaf(&[1.0, 2.0, 3.0]);
    let copy = weight.clone();

    copy.square().unwrap().sum().unwrap().backward().unwrap();

    assert_eq!(grad_values(&weight), [2.0, 4.0, 6.0]);
    weight.zero_grad().unwrap();

    let fresh = weight.detach().requires_grad(true).unwrap();
    fresh.square().unwrap().sum().unwrap().backward().unwrap();

    assert!(
        weight.grad().is_none(),
        "a new leaf does not feed the old one"
    );
    assert_eq!(grad_values(&fresh), [2.0, 4.0, 6.0]);
    assert_eq!(bits(&weight), bits(&fresh));
}

fn options() -> GradientOptions {
    GradientOptions::new().with_create_graph(true)
}

#[test]
fn functional_derivatives_match_the_analytic_values_and_leave_slots_empty() {
    // f(x) = x^3 + 2 x^2: f' = 3 x^2 + 4 x, f'' = 6 x + 4, f''' = 6.
    for point in [1.5f32, -2.0] {
        let x = Tensor::scalar(point).unwrap().requires_grad(true).unwrap();
        let two = Tensor::scalar(2.0f32).unwrap();
        let square = x.mul(&x).unwrap();
        let cubic_plus_square = square
            .mul(&x)
            .unwrap()
            .add(&square.mul(&two).unwrap())
            .unwrap();

        let first = Tensor::gradients(&[&cubic_plus_square], &[&x], options()).unwrap();
        let first = first[0].clone().unwrap();

        let second = Tensor::gradients(&[&first], &[&x], options()).unwrap();
        let second = second[0].clone().unwrap();

        let third = Tensor::gradients(&[&second], &[&x], options()).unwrap();

        let x64 = f64::from(point);
        assert_close(&values(&first), &[3.0 * x64 * x64 + 4.0 * x64], "f'");
        assert_close(&values(&second), &[6.0 * x64 + 4.0], "f''");
        assert_close(&values(third[0].as_ref().unwrap()), &[6.0], "f'''");
        assert!(x.grad().is_none(), "implicit slots are untouched");
    }
}

#[test]
fn unused_inputs_report_none_and_a_seeded_vector_output_is_supported() {
    let x = leaf(&[1.0, 2.0]);
    let unused = leaf(&[5.0]);
    let y = x.square().unwrap();
    let seed = Tensor::from_slice(&[1.0f32, 3.0]).unwrap();

    let found = Tensor::gradients(
        &[&y],
        &[&x, &unused],
        GradientOptions::new()
            .with_seeds(vec![seed])
            .with_create_graph(false),
    )
    .unwrap();

    assert_eq!(values(found[0].as_ref().unwrap()), [2.0, 12.0]);
    assert!(found[1].is_none());
}
