//! Loss stability: the cosine losses at zero, tiny, sub-epsilon and extreme vectors against
//! PyTorch slopes, the BCE-with-logits stability cases, and the planted faults both must detect.
mod support;

use train_station::{ReduceOptions, Tensor};
use train_station_examples::losses::{
    bce_with_logits_elements, bce_with_logits_loss, cosine_distance, cosine_loss, cosine_similarity,
};

use support::cosine_reference::{cosine_pytorch_slopes, cosine_reference};
use support::loss_inputs::{leaf, mean_all, sigmoid, softplus};
use support::{
    assert_close, assert_detected, assert_gradient, gradient_values, numeric_gradient, values, wide,
};

#[test]
fn cosine_values_and_gradients_match_the_definition_with_leading_axes() {
    let epsilon = 1e-8f32;
    let (left_values, right_values) = (
        [
            1.0f32, 2.0, -1.0, 0.5, -0.25, 2.0, 3.0, 1.0, 0.5, -1.0, 0.0, 2.0,
        ],
        [
            0.5f32, -1.0, 2.0, 1.0, 1.0, 0.5, -2.0, 0.25, 1.5, 0.0, 1.0, -0.5,
        ],
    );

    let make = |data: &[f32]| {
        leaf(data)
            .reshape(&[2, 2, 3])
            .unwrap()
            .detach()
            .requires_grad(true)
            .unwrap()
    };
    let (left, right) = (make(&left_values), make(&right_values));

    let similarity = cosine_similarity(&left, &right, epsilon).unwrap();
    assert_eq!(similarity.shape(), [2, 2]);
    let (left_wide, right_wide) = (wide(&left), wide(&right));
    let rows = |data: &[f64]| -> Vec<Vec<f64>> { data.chunks(3).map(<[f64]>::to_vec).collect() };

    let want: Vec<f64> = rows(&left_wide)
        .iter()
        .zip(rows(&right_wide))
        .map(|(first, second)| cosine_reference(first, &second, f64::from(epsilon)))
        .collect();

    assert_close(&values(&similarity), &want, "cosine similarity");

    let distance = cosine_distance(&left, &right, epsilon).unwrap();
    let want_distance: Vec<f64> = want.iter().map(|value| 1.0 - value).collect();
    assert_close(&values(&distance), &want_distance, "cosine distance none");

    let loss = cosine_loss(&left, &right, epsilon).unwrap();
    assert_close(
        &values(&loss),
        &[want_distance.iter().sum::<f64>() / 4.0],
        "cosine mean",
    );

    loss.backward().unwrap();

    let function = |point: &[f64]| -> f64 {
        let (first, second) = point.split_at(12);
        rows(first)
            .iter()
            .zip(rows(second))
            .map(|(x, y)| 1.0 - cosine_reference(x, &y, f64::from(epsilon)))
            .sum::<f64>()
            / 4.0
    };

    let point: Vec<f64> = left_wide.iter().chain(&right_wide).copied().collect();
    let numeric = numeric_gradient(&function, &point);

    assert_gradient(
        &gradient_values(&left),
        &numeric[..12],
        "cosine gradient left",
    );
    assert_gradient(
        &gradient_values(&right),
        &numeric[12..],
        "cosine gradient right",
    );

    // Broadcasting a single reference row over the batch matches the explicit per-row values.
    let row = Tensor::from_slice(&right_values[..3]).unwrap();
    let broadcast = cosine_similarity(&left, &row, epsilon).unwrap();
    let want: Vec<f64> = rows(&left_wide)
        .iter()
        .map(|first| cosine_reference(first, &wide(&row), f64::from(epsilon)))
        .collect();
    assert_close(&values(&broadcast), &want, "cosine with a broadcast row");
}

#[test]
fn cosine_zero_and_tiny_vectors_are_finite_and_documented() {
    let epsilon = 0.01f32;
    let eps = f64::from(epsilon);
    let other = [1.0f32, 2.0, 2.0];

    // Zero vector: similarity exactly 0, loss 1; d/dx = y / (|y| eps), d/dy = 0.
    let zero = leaf(&[0.0f32, 0.0, 0.0]);
    let partner = leaf(&other);
    let loss = cosine_loss(&zero, &partner, epsilon).unwrap();

    assert_eq!(
        values(&cosine_similarity(&zero, &partner, epsilon).unwrap()),
        [0.0]
    );
    assert_close(&values(&loss), &[1.0], "zero vector loss");

    loss.backward().unwrap();

    let toward = [1.0 / 3.0 / eps, 2.0 / 3.0 / eps, 2.0 / 3.0 / eps];
    let expected: Vec<f64> = toward.iter().map(|value| -value).collect();
    assert_close(
        &gradient_values(&zero),
        &expected,
        "zero vector gradient (loss = 1 - cos)",
    );

    assert_eq!(
        gradient_values(&partner),
        [0.0; 3],
        "partner gradient is exactly 0"
    );

    // Both zero: 0 and no NaN anywhere.
    let (first, second) = (leaf(&[0.0f32; 3]), leaf(&[0.0f32; 3]));
    let loss = cosine_loss(&first, &second, epsilon).unwrap();
    loss.backward().unwrap();
    assert_eq!(values(&loss), [1.0]);
    assert_eq!(gradient_values(&first), [0.0; 3]);
    assert_eq!(gradient_values(&second), [0.0; 3]);

    // A nonzero vector below eps: its norm is the constant eps, so cos = x.y / (eps |y|).
    let tiny = leaf(&[0.001f32, 0.0, 0.0]);
    let similarity = cosine_similarity(&tiny, &leaf(&other), epsilon).unwrap();
    assert_close(
        &values(&similarity),
        &[0.001 * 1.0 / (eps * 3.0)],
        "below-eps vector",
    );

    // Opposite and identical directions at ordinary scale.
    let line = leaf(&[2.0f32, -1.0, 0.5]);
    let negated = Tensor::from_slice(&[-4.0f32, 2.0, -1.0]).unwrap();
    assert_close(
        &values(&cosine_similarity(&line, &negated, 1e-8).unwrap()),
        &[-1.0],
        "antiparallel",
    );
    assert_close(
        &values(&cosine_similarity(&line, &line.detach(), 1e-8).unwrap()),
        &[1.0],
        "parallel",
    );

    for bad in [-1e-3f32, f32::NAN, f32::NEG_INFINITY] {
        assert!(
            cosine_similarity(&line, &negated, bad).is_err(),
            "epsilon {bad}"
        );
    }

    for accepted in [0.0f32, -0.0, 1e-30, f32::INFINITY] {
        assert!(
            cosine_similarity(&line, &negated, accepted).is_ok(),
            "epsilon {accepted}"
        );
    }

    let short = Tensor::from_slice(&[1.0f32, 2.0]).unwrap();
    assert!(
        cosine_similarity(&line, &short, 1e-8).is_err(),
        "last axes differ"
    );
    assert!(
        cosine_similarity(
            &Tensor::scalar(1.0f32).unwrap(),
            &Tensor::scalar(1.0f32).unwrap(),
            1e-8
        )
        .is_err()
    );
}

#[test]
fn cosine_subepsilon_derivative_follows_pytorch_with_signed_seeds_and_broadcast() {
    let epsilon = 0.01f32;

    // Rows: nonzero below eps, the zero vector, and an ordinary vector; one partner broadcast.
    let rows = [[0.003f32, 0.004, 0.0], [0.0, 0.0, 0.0], [2.0, 0.0, 1.0]];
    let partner_values = [1.0f32, 2.0, 2.0];
    let flat: Vec<f32> = rows.iter().flatten().copied().collect();

    let left = leaf(&flat)
        .reshape(&[3, 3])
        .unwrap()
        .detach()
        .requires_grad(true)
        .unwrap();

    let partner = leaf(&partner_values);
    let similarity = cosine_similarity(&left, &partner, epsilon).unwrap();
    assert_eq!(similarity.shape(), [3]);

    // Literal hand-computed check of the sub-eps row: grad = y_hat / eps - (x . y_hat / eps^2)
    // x / |x| = (34/3, 112/3, 200/3); the constant-branch value would be (100/3, 200/3, 200/3).
    let seed = -2.0f32;
    let weighted = similarity
        .mul(&Tensor::scalar(seed).unwrap())
        .unwrap()
        .sum()
        .unwrap();
    weighted.backward().unwrap();

    let left_gradient = gradient_values(&left);
    let seed = f64::from(seed);
    let literal = [34.0 / 3.0, 112.0 / 3.0, 200.0 / 3.0];
    let expected_literal: Vec<f64> = literal.iter().map(|value| seed * value).collect();

    assert_gradient(
        &left_gradient[..3],
        &expected_literal,
        "sub-eps row literal",
    );

    let eps = f64::from(epsilon);
    let wide_rows: Vec<Vec<f64>> = rows
        .iter()
        .map(|row| row.iter().map(|&value| f64::from(value)).collect())
        .collect();
    let wide_partner: Vec<f64> = partner_values
        .iter()
        .map(|&value| f64::from(value))
        .collect();

    let mut partner_expected = vec![0.0f64; 3];
    for (index, row) in wide_rows.iter().enumerate() {
        let (toward_row, toward_partner) = cosine_pytorch_slopes(row, &wide_partner, eps);
        let want: Vec<f64> = toward_row.iter().map(|value| seed * value).collect();
        assert_gradient(
            &left_gradient[3 * index..3 * index + 3],
            &want,
            &format!("row {index} gradient"),
        );
        for (total, part) in partner_expected.iter_mut().zip(toward_partner) {
            *total += seed * part;
        }
    }

    assert_gradient(
        &gradient_values(&partner),
        &partner_expected,
        "broadcast partner gradient accumulates every row",
    );

    // The zero row differentiates as y_hat / eps, finite and nonzero.
    assert!(left_gradient[3..6].iter().all(|value| value.is_finite()));
    assert!(left_gradient[3] != 0.0);

    // Ties at |x| = eps: continuous with the smooth derivative (I - e e^T) y_hat / eps.
    let tie = leaf(&[0.0f32, 0.5, 0.0]);
    let tie_similarity =
        cosine_similarity(&tie, &Tensor::from_slice(&partner_values).unwrap(), 0.5).unwrap();
    assert_close(&values(&tie_similarity), &[2.0 / 3.0], "tie value");
    tie_similarity.sum().unwrap().backward().unwrap();
    assert_gradient(
        &gradient_values(&tie),
        &[2.0 / 3.0, 0.0, 4.0 / 3.0],
        "tie gradient is the smooth derivative",
    );
}

#[test]
fn cosine_epsilon_zero_and_infinity_follow_pytorch() {
    let line = [2.0f32, -1.0, 0.5];
    let other = [0.5f32, 1.5, -2.0];

    // eps = 0 floors nothing: ordinary vectors equal the unclamped cosine and its derivative.
    let (first, second) = (leaf(&line), leaf(&other));
    let similarity = cosine_similarity(&first, &second, 0.0).unwrap();
    similarity.backward().unwrap();
    let (wide_first, wide_second) = (wide(&first), wide(&second));

    assert_close(
        &values(&similarity),
        &[cosine_reference(&wide_first, &wide_second, 0.0)],
        "eps 0 value",
    );

    let function = |point: &[f64]| cosine_reference(&point[..3], &point[3..], 0.0);
    let point: Vec<f64> = wide_first.iter().chain(&wide_second).copied().collect();
    let numeric = numeric_gradient(&function, &point);

    assert_gradient(
        &gradient_values(&first),
        &numeric[..3],
        "eps 0 left gradient",
    );
    assert_gradient(
        &gradient_values(&second),
        &numeric[3..],
        "eps 0 right gradient",
    );

    // Nothing floors the zero vector at eps = 0: 0 / 0 is NaN as in PyTorch.
    let zero = leaf(&[0.0f32; 3]);
    let nan = cosine_similarity(&zero, &Tensor::from_slice(&other).unwrap(), 0.0).unwrap();
    assert!(values(&nan)[0].is_nan(), "zero vector at eps 0");

    // eps = +inf divides every vector by infinity: similarity 0 and derivative 0, no NaN.
    let (first, second) = (leaf(&line), leaf(&other));
    let similarity = cosine_similarity(&first, &second, f32::INFINITY).unwrap();
    assert_eq!(values(&similarity), [0.0]);
    similarity.backward().unwrap();
    assert_eq!(gradient_values(&first), [0.0; 3]);
    assert_eq!(gradient_values(&second), [0.0; 3]);

    let zero = leaf(&[0.0f32; 3]);
    let similarity = cosine_similarity(&zero, &second.detach(), f32::INFINITY).unwrap();
    similarity.backward().unwrap();
    assert_eq!(values(&similarity), [0.0]);
    assert_eq!(gradient_values(&zero), [0.0; 3]);
}

#[test]
fn cosine_planted_constant_branch_derivative_is_detected() {
    // The previous composition, sqrt(where(|x|^2 > eps^2, |x|^2, eps^2)), makes a nonzero
    // sub-eps norm constant and so loses the norm's slope PyTorch keeps.
    let (epsilon, partner_values) = (0.01f32, [1.0f32, 2.0, 2.0]);
    let expected = [34.0 / 3.0, 112.0 / 3.0, 200.0 / 3.0];

    let matches = |gradient: &[f32]| {
        gradient
            .iter()
            .zip(expected)
            .all(|(&got, want): (&f32, f64)| (f64::from(got) - want).abs() <= 2e-4 * (1.0 + want))
    };

    let tiny = leaf(&[0.003f32, 0.004, 0.0]);
    cosine_similarity(
        &tiny,
        &Tensor::from_slice(&partner_values).unwrap(),
        epsilon,
    )
    .unwrap()
    .backward()
    .unwrap();

    let correct_ok = matches(&gradient_values(&tiny));

    let tiny = leaf(&[0.003f32, 0.004, 0.0]);
    let floor = Tensor::scalar(epsilon * epsilon).unwrap();
    let squared = tiny
        .square()
        .unwrap()
        .sum_dims(&ReduceOptions::new([-1isize], true))
        .unwrap();
    let norm = squared
        .where_cond(&squared.gt(&floor).unwrap(), &floor)
        .unwrap()
        .sqrt()
        .unwrap();

    let partner = Tensor::from_slice(&partner_values).unwrap();
    let unit_partner = partner.div(&Tensor::scalar(3.0f32).unwrap()).unwrap();
    tiny.div(&norm)
        .unwrap()
        .mul(&unit_partner)
        .unwrap()
        .sum()
        .unwrap()
        .backward()
        .unwrap();

    let faulty_ok = matches(&gradient_values(&tiny));
    assert_detected("constant sub-eps norm", (correct_ok, faulty_ok));
}

#[test]
fn cosine_planted_unsanitized_norm_is_detected() {
    // The usual `x / x.norm()` without the clamp produces NaN at a zero vector.
    let finite = |loss: Option<Vec<f32>>| {
        loss.is_some_and(|data| data.iter().all(|value| value.is_finite()))
    };

    let zero = leaf(&[0.0f32, 0.0, 0.0]);
    let other = leaf(&[1.0f32, 2.0, 2.0]);
    let correct = cosine_loss(&zero, &other, 1e-8).unwrap();
    correct.backward().unwrap();
    let correct_ok = finite(Some(gradient_values(&zero)));

    let (zero, other) = (leaf(&[0.0f32, 0.0, 0.0]), leaf(&[1.0f32, 2.0, 2.0]));
    let norm = |vector: &Tensor| vector.square().unwrap().sum().unwrap().sqrt().unwrap();

    let naive = zero
        .div(&norm(&zero))
        .unwrap()
        .mul(&other.div(&norm(&other)).unwrap())
        .unwrap()
        .sum()
        .unwrap();

    let faulty_ok = naive
        .to_vec::<f32>()
        .ok()
        .is_some_and(|data| finite(Some(data)));

    assert_detected("no norm floor", (correct_ok, faulty_ok));
}

#[test]
fn bce_zero_logit_derivative_is_half_minus_target_for_soft_and_hard_targets() {
    let targets = [0.0f32, 0.25, 0.5, 0.75, 1.0];
    let logits = leaf(&[0.0f32; 5]);
    let labels = Tensor::from_slice(&targets).unwrap();
    let loss = bce_with_logits_loss(&logits, &labels).unwrap();
    loss.backward().unwrap();

    let expected: Vec<f64> = targets
        .iter()
        .map(|y| (0.5 - f64::from(*y)) / 5.0)
        .collect();

    assert_close(
        &gradient_values(&logits),
        &expected,
        "zero-logit derivative",
    );

    // Every element has value ln 2 at a zero logit, whatever the target.
    let each = bce_with_logits_elements(&logits.detach(), &labels).unwrap();
    assert_close(
        &values(&each),
        &[std::f64::consts::LN_2; 5],
        "zero-logit value",
    );
    assert_close(&values(&loss), &[std::f64::consts::LN_2], "zero-logit mean");
}

#[test]
fn bce_extreme_finite_logits_are_finite_with_exact_gradients() {
    let (logit_values, label_values) = (
        [1000.0f32, -1000.0, 1000.0, -1000.0, 88.0, -88.0, 1.0e4, 0.5],
        [0.0f32, 1.0, 1.0, 0.0, 0.3, 0.3, 0.5, 0.0],
    );
    let logits = leaf(&logit_values);
    let labels = Tensor::from_slice(&label_values).unwrap();
    let each = bce_with_logits_elements(&logits, &labels).unwrap();
    let pairs = logit_values.iter().zip(&label_values);
    let want: Vec<f64> = pairs
        .clone()
        .map(|(x, y)| softplus(f64::from(*x)) - f64::from(*y) * f64::from(*x))
        .collect();

    assert_close(&values(&each), &want, "extreme bce none");
    assert!(values(&each).iter().all(|value| value.is_finite()));

    mean_all(&each).backward().unwrap();

    let expected: Vec<f64> = pairs
        .map(|(x, y)| (sigmoid(f64::from(*x)) - f64::from(*y)) / 8.0)
        .collect();

    let gradient = gradient_values(&logits);
    assert!(gradient.iter().all(|value| value.is_finite()));
    assert_close(&gradient, &expected, "extreme bce gradient");

    // Saturated logits: loss 0 with gradient 0 when right, loss |x| with gradient +-1/n when wrong.
    assert_eq!(values(&each)[2], 0.0);
    assert_eq!(gradient[2], 0.0);
    assert_eq!(values(&each)[0], 1000.0);
    assert_eq!(gradient[0], 1.0 / 8.0);
    assert_eq!(gradient[1], -1.0 / 8.0);
}

#[test]
fn bce_matches_central_differences_and_naive_sigmoid_log_is_detected() {
    let (logit_values, label_values) = ([-3.0f32, 0.7, 2.2], [0.0f32, 0.4, 1.0]);
    let logits = leaf(&logit_values);
    let labels = Tensor::from_slice(&label_values).unwrap();

    bce_with_logits_loss(&logits, &labels)
        .unwrap()
        .backward()
        .unwrap();

    let function = |point: &[f64]| -> f64 {
        point
            .iter()
            .zip(&label_values)
            .map(|(x, y)| softplus(*x) - f64::from(*y) * x)
            .sum::<f64>()
            / 3.0
    };

    let numeric = numeric_gradient(&function, &wide(&logits));
    assert_gradient(&gradient_values(&logits), &numeric, "bce difference");

    // sigmoid-then-log: -(y ln s + (1 - y) ln(1 - s)) at x = 1000, y = 0 is ln(0).
    let finite_at_1000 = |loss: Tensor| {
        loss.to_vec::<f32>()
            .is_ok_and(|data| data.iter().all(|value| value.is_finite()))
    };

    let (x, y) = (
        Tensor::from_slice(&[1000.0f32]).unwrap(),
        Tensor::from_slice(&[0.0f32]).unwrap(),
    );

    let correct = finite_at_1000(bce_with_logits_loss(&x, &y).unwrap());

    let one = Tensor::scalar(1.0f32).unwrap();
    let probability = x.sigmoid().unwrap();

    let naive = (|| {
        let positive = y.mul(&probability.log()?)?;
        let negative = one.sub(&y)?.mul(&one.sub(&probability)?.log()?)?;
        positive.add(&negative)?.neg()
    })();

    let faulty = naive.is_ok_and(finite_at_1000);

    assert_detected("sigmoid then log", (correct, faulty));
}
