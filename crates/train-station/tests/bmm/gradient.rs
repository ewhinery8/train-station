//! `bmm` gradients: every requested demand (left, right, both) with signed and nonfinite
//! seeds, empty batch, rows and contraction, a shared operand and an untracked operand.
use train_station::{BackwardOptions, Tensor};

use super::{Dims, SHAPES, dims, float_tensor, runtimes, special};

/// Signed dyadic values (multiples of 1/4 in [-2, 2)), so every sum below is exact in any order.
fn dyadic(count: usize, seed: u32) -> Vec<f32> {
    (0..count)
        .map(|index| (((index as u32 * 7 + seed * 5) % 16) as f32 - 8.0) * 0.25)
        .collect()
}

fn backward(output: &Tensor, seed: &[f32]) {
    output
        .backward_with(
            BackwardOptions::new()
                .with_seed(float_tensor(seed, output.shape()))
                .with_retain(false),
        )
        .unwrap();
}

/// Equal values (so `-0` and `+0` agree) and NaN against NaN.
fn assert_close_class(label: &str, actual: &[f32], expected: &[f32]) {
    assert_eq!(actual.len(), expected.len(), "{label}: length");
    for (index, (&got, &want)) in actual.iter().zip(expected).enumerate() {
        assert!(
            got == want || (got.is_nan() && want.is_nan()),
            "{label}: element {index}: got {got}, expected {want}"
        );
    }
}

/// The left and right operand values and the cotangent of one call.
struct Data<'a> {
    left: &'a [f32],
    right: &'a [f32],
    seed: &'a [f32],
}

/// `dA = G B^T` and `dB = A^T G` per batch, written from the definition with plain sums.
fn expected(shape: Dims, data: &Data) -> [Vec<f32>; 2] {
    let Dims {
        batch,
        rows,
        inner,
        columns,
    } = shape;
    let mut left = vec![0.0f32; batch * rows * inner];
    let mut right = vec![0.0f32; batch * inner * columns];

    for entry in 0..batch {
        for row in 0..rows {
            for column in 0..columns {
                let cotangent = data.seed[(entry * rows + row) * columns + column];
                for term in 0..inner {
                    left[(entry * rows + row) * inner + term] +=
                        cotangent * data.right[(entry * inner + term) * columns + column];
                    right[(entry * inner + term) * columns + column] +=
                        data.left[(entry * rows + row) * inner + term] * cotangent;
                }
            }
        }
    }

    [left, right]
}

fn grad(tensor: &Tensor) -> Option<Vec<f32>> {
    tensor.grad().map(|grad| grad.to_vec::<f32>().unwrap())
}

/// The cotangent of seed class 0 to 4: finite, NaN lanes, infinity lanes, negative zeros, mixed.
fn seed_values(count: usize, class: usize) -> Vec<f32> {
    let mut seed: Vec<f32> = dyadic(count, 3).iter().map(|value| value + 0.5).collect();

    match class {
        1 => seed.iter_mut().step_by(5).for_each(|lane| *lane = f32::NAN),
        2 => seed
            .iter_mut()
            .step_by(4)
            .for_each(|lane| *lane = f32::INFINITY),
        3 => seed.iter_mut().for_each(|lane| *lane = -0.0),
        4 => seed.iter_mut().enumerate().for_each(|(index, lane)| {
            *lane = [special(0), special(2), special(3), special(5), 1.0][index % 5];
        }),
        _ => {}
    }

    seed
}

/// One call under one demand: published gradients equal the definition, absent slots stay absent.
fn check(label: &str, (shape, demand): (Dims, [bool; 2]), seed_class: usize) {
    let Dims {
        batch,
        rows,
        inner,
        columns,
    } = shape;

    let left_values = dyadic(batch * rows * inner, 1);
    let right_values = dyadic(batch * inner * columns, 2);
    let seed = seed_values(batch * rows * columns, seed_class);

    let left = float_tensor(&left_values, &[batch, rows, inner])
        .requires_grad(demand[0])
        .unwrap();
    let right = float_tensor(&right_values, &[batch, inner, columns])
        .requires_grad(demand[1])
        .unwrap();

    let output = left.bmm(&right).unwrap();
    assert_eq!(output.shape(), &[batch, rows, columns], "{label}: shape");
    backward(&output, &seed);

    let data = Data {
        left: &left_values,
        right: &right_values,
        seed: &seed,
    };
    let [want_left, want_right] = expected(shape, &data);

    assert_eq!(grad(&left).is_some(), demand[0], "{label}: left state");
    assert_eq!(grad(&right).is_some(), demand[1], "{label}: right state");

    if let Some(actual) = grad(&left) {
        assert_close_class(&format!("{label} left"), &actual, &want_left);
        assert_eq!(
            left.grad().unwrap().shape(),
            &[batch, rows, inner],
            "{label}"
        );
    }

    if let Some(actual) = grad(&right) {
        assert_close_class(&format!("{label} right"), &actual, &want_right);
        assert_eq!(
            right.grad().unwrap().shape(),
            &[batch, inner, columns],
            "{label}"
        );
    }
}

#[test]
fn every_demand_of_every_shape_class_and_seed_receives_the_definition_gradient() {
    for runtime in runtimes() {
        runtime.enter(|| {
            for (index, &shape) in SHAPES.iter().enumerate() {
                for (mask, demand) in [[true, false], [false, true], [true, true]]
                    .into_iter()
                    .enumerate()
                {
                    for seed_class in 0..5 {
                        let label = format!("shape {index} demand {mask} seed {seed_class}");
                        check(&label, (shape, demand), seed_class);
                    }
                }
            }
        });
    }
}

#[test]
fn a_shared_operand_accumulates_both_contributions() {
    for runtime in runtimes() {
        runtime.enter(|| {
            // product = input input^T with input [2, 3, 3]: d input = G input + G^T input.
            let values = dyadic(18, 4);
            let input = float_tensor(&values, &[2, 3, 3])
                .requires_grad(true)
                .unwrap();

            let product = input.bmm(&input.transpose(1, 2).unwrap()).unwrap();

            let seed = dyadic(18, 6);
            backward(&product, &seed);

            let mut want = vec![0.0f32; 18];
            for entry in 0..2 {
                let at = |row: usize, column: usize| entry * 9 + row * 3 + column;
                for row in 0..3 {
                    for other in 0..3 {
                        for term in 0..3 {
                            want[at(row, term)] += seed[at(row, other)] * values[at(other, term)];
                            want[at(other, term)] += seed[at(row, other)] * values[at(row, term)];
                        }
                    }
                }
            }

            assert_close_class("shared", &grad(&input).unwrap(), &want);
        });
    }
}

#[test]
fn an_empty_contraction_row_or_batch_gives_complete_zero_or_empty_gradients() {
    for runtime in runtimes() {
        runtime.enter(|| {
            // K = 0: both gradients are empty; M = 0: the right gradient is +0 everywhere.
            for (shape, right_zero) in [(dims([2, 3, 0, 4]), false), (dims([2, 0, 3, 4]), true)] {
                let Dims {
                    batch,
                    rows,
                    inner,
                    columns,
                } = shape;

                let left = Tensor::zeros(&[batch, rows, inner])
                    .unwrap()
                    .requires_grad(true)
                    .unwrap();
                let right = Tensor::zeros(&[batch, inner, columns])
                    .unwrap()
                    .requires_grad(true)
                    .unwrap();

                let output = left.bmm(&right).unwrap();
                backward(&output, &vec![f32::NAN; batch * rows * columns]);
                assert_eq!(left.grad().unwrap().shape(), &[batch, rows, inner]);
                assert_eq!(right.grad().unwrap().shape(), &[batch, inner, columns]);

                let values = right.grad().unwrap().to_vec::<f32>().unwrap();
                assert_eq!(values.len(), batch * inner * columns);
                if right_zero {
                    assert!(values.iter().all(|value| value.to_bits() == 0));
                }
            }
        });
    }
}
