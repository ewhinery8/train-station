//! `maximum` gradient routing: ties split the cotangent, a loser gets exact `+0`, requested
//! demands, broadcast reduction and seed publication.
use train_station::{BackwardOptions, ErrorKind, Tensor};

use super::{bits, float_tensor, pair_grid, pattern, runtimes};

fn leaf(values: &[f32], shape: &[usize], tracked: bool) -> Tensor {
    float_tensor(values, shape).requires_grad(tracked).unwrap()
}

fn backward(output: &Tensor, seed: &[f32], shape: &[usize]) {
    output
        .backward_with(
            BackwardOptions::new()
                .with_seed(float_tensor(seed, shape))
                .with_retain(false),
        )
        .unwrap();
}

/// One cotangent slot written from the definition: a tie halves the seed, a strict loser gets
/// `+0` whatever the seed, and anything else, including a NaN operand, keeps the seed.
fn slot(seed: f32, own: f32, other: f32) -> f32 {
    if own == other {
        seed / 2.0
    } else if own < other {
        0.0
    } else {
        seed
    }
}

/// Bit equality, except that two NaNs agree: hardware quiets a signaling payload on division.
fn assert_same_values(actual: &Tensor, expected: &[f32]) {
    let actual = actual.to_vec::<f32>().unwrap();
    assert_eq!(actual.len(), expected.len());
    for (index, (&got, &want)) in actual.iter().zip(expected).enumerate() {
        assert!(
            (got.is_nan() && want.is_nan()) || got.to_bits() == want.to_bits(),
            "element {index}: got {:#010x}, expected {:#010x}",
            got.to_bits(),
            want.to_bits()
        );
    }
}

fn grad_values(tensor: &Tensor) -> Option<Vec<f32>> {
    tensor.grad().map(|grad| grad.to_vec::<f32>().unwrap())
}

#[test]
fn each_demand_receives_the_selected_seed_summed_over_its_broadcast() {
    let left_values = [1.0f32, -2.0, 0.5];
    let right_values = [4.0f32, 1.0, -2.0, 0.5];
    // Dyadic signed seeds keep every sum exact, so the order of summation cannot matter.
    let seed: Vec<f32> = (0..12).map(|index| (index as f32 - 5.5) * 0.25).collect();
    let pair = |row: usize, column: usize| (left_values[row], right_values[column]);

    let expected_left: Vec<f32> = (0..3)
        .map(|row| {
            (0..4)
                .map(|column| {
                    slot(
                        seed[row * 4 + column],
                        pair(row, column).0,
                        pair(row, column).1,
                    )
                })
                .sum()
        })
        .collect();
    let expected_right: Vec<f32> = (0..4)
        .map(|column| {
            (0..3)
                .map(|row| {
                    slot(
                        seed[row * 4 + column],
                        pair(row, column).1,
                        pair(row, column).0,
                    )
                })
                .sum()
        })
        .collect();

    for runtime in runtimes() {
        runtime.enter(|| {
            for (track_left, track_right) in [(true, false), (false, true), (true, true)] {
                let left = leaf(&left_values, &[3, 1], track_left);
                let right = leaf(&right_values, &[4], track_right);
                let output = left.maximum(&right).unwrap();
                backward(&output, &seed, &[3, 4]);

                assert_eq!(
                    grad_values(&left),
                    track_left.then(|| expected_left.clone())
                );
                assert_eq!(
                    grad_values(&right),
                    track_right.then(|| expected_right.clone())
                );

                if track_left {
                    assert_eq!(left.grad().unwrap().shape(), &[3, 1]);
                }
            }
        });
    }
}

#[test]
fn every_value_class_pair_routes_the_seed_with_positive_zero_for_losers() {
    let (left_values, right_values) = pair_grid();
    let seed = pattern(100, 2);
    let expected_left: Vec<f32> = (0..100)
        .map(|index| slot(seed[index], left_values[index], right_values[index]))
        .collect();
    let expected_right: Vec<f32> = (0..100)
        .map(|index| slot(seed[index], right_values[index], left_values[index]))
        .collect();

    for runtime in runtimes() {
        runtime.enter(|| {
            let left = leaf(&left_values, &[100], true);
            let right = leaf(&right_values, &[100], true);
            backward(&left.maximum(&right).unwrap(), &seed, &[100]);

            assert_same_values(&left.grad().unwrap(), &expected_left);
            assert_same_values(&right.grad().unwrap(), &expected_right);

            // Positive zero for every strict loser, checked on the bits.
            let left_bits = bits(&left.grad().unwrap());
            let right_bits = bits(&right.grad().unwrap());

            for index in 0..100 {
                if left_values[index] < right_values[index] {
                    assert_eq!(left_bits[index], 0, "left loser {index}");
                }
                if right_values[index] < left_values[index] {
                    assert_eq!(right_bits[index], 0, "right loser {index}");
                }
            }
        });
    }
}

#[test]
fn an_inactive_infinite_seed_gives_the_loser_exact_zero_and_a_tie_splits_it() {
    for runtime in runtimes() {
        runtime.enter(|| {
            let seed = [f32::INFINITY, f32::NEG_INFINITY, f32::NAN, -0.0];
            // Elements 0-2: the right operand is larger; element 3 ties.
            let left = leaf(&[1.0, 1.0, 1.0, 0.0], &[4], true);
            let right = leaf(&[2.0, 2.0, 2.0, -0.0], &[4], true);
            backward(&left.maximum(&right).unwrap(), &seed, &[4]);

            assert_eq!(bits(&left.grad().unwrap()), vec![0, 0, 0, 0x8000_0000]);
            assert_same_values(&right.grad().unwrap(), &[seed[0], seed[1], seed[2], -0.0]);

            // A tie splits an infinite seed to infinity and a rank-zero tie splits -0 to -0.
            let left = leaf(&[f32::INFINITY, 3.0], &[2], true);
            let right = leaf(&[f32::INFINITY, 3.0], &[2], true);
            backward(
                &left.maximum(&right).unwrap(),
                &[f32::INFINITY, f32::NEG_INFINITY],
                &[2],
            );

            assert_eq!(
                bits(&left.grad().unwrap()),
                vec![f32::INFINITY.to_bits(), f32::NEG_INFINITY.to_bits()]
            );
            assert_eq!(bits(&left.grad().unwrap()), bits(&right.grad().unwrap()));

            let left = leaf(&[1.5], &[], true);
            let right = leaf(&[1.5], &[], true);
            backward(&left.maximum(&right).unwrap(), &[-0.0], &[]);

            assert_eq!(bits(&left.grad().unwrap()), vec![0x8000_0000]);
            assert_eq!(bits(&right.grad().unwrap()), vec![0x8000_0000]);
        });
    }
}

#[test]
fn a_nan_operand_sends_the_whole_seed_to_both_inputs() {
    for runtime in runtimes() {
        runtime.enter(|| {
            let left = leaf(&[f32::NAN, 1.0, f32::NAN], &[3], true);
            let right = leaf(&[1.0, f32::NAN, f32::NAN], &[3], true);
            backward(&left.maximum(&right).unwrap(), &[2.0, 3.0, 4.0], &[3]);

            assert_eq!(
                left.grad().unwrap().to_vec::<f32>().unwrap(),
                vec![2.0, 3.0, 4.0]
            );
            assert_eq!(
                right.grad().unwrap().to_vec::<f32>().unwrap(),
                vec![2.0, 3.0, 4.0]
            );
        });
    }
}

#[test]
fn a_refused_seed_publishes_no_gradient_and_the_graph_can_be_retried() {
    for runtime in runtimes() {
        runtime.enter(|| {
            let left = leaf(&[1.0, 2.0, 3.0, 4.0], &[4], true);
            let right = leaf(&[2.0, 2.0, 1.0, 5.0], &[4], true);
            let output = left.maximum(&right).unwrap();

            let refused = output.backward_with(
                BackwardOptions::new()
                    .with_seed(float_tensor(&[1.0, 1.0, 1.0], &[3]))
                    .with_retain(false),
            );
            assert_eq!(refused.unwrap_err().kind(), ErrorKind::Shape);
            assert!(left.grad().is_none());
            assert!(right.grad().is_none());

            backward(&output, &[1.0, 2.0, 3.0, 4.0], &[4]);
            assert_eq!(grad_values(&left), Some(vec![0.0, 1.0, 3.0, 0.0]));
            assert_eq!(grad_values(&right), Some(vec![1.0, 1.0, 0.0, 4.0]));
        });
    }
}
