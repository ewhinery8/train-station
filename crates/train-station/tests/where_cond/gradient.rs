//! `where_cond` gradient routing, requested demands and seed publication.
use train_station::{BackwardOptions, ErrorKind, Tensor};

use super::{bits, bool_tensor, flags, float_tensor, pattern, runtimes};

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

#[test]
fn each_demand_receives_the_selected_seed_summed_over_its_broadcast() {
    let taken_values = [1.0f32, -2.0, 0.5];
    let other_values = [4.0f32, 3.0, -1.0, 2.0];
    let condition_values = [1u8, 0, 0, 1];
    // Dyadic signed seeds keep every sum exact, so the order of summation cannot matter.
    let seed: Vec<f32> = (0..12).map(|index| (index as f32 - 5.5) * 0.25).collect();
    let expected_taken: Vec<f32> = (0..3)
        .map(|row| {
            (0..4)
                .filter(|&column| condition_values[column] != 0)
                .map(|column| seed[row * 4 + column])
                .sum()
        })
        .collect();
    let expected_other: Vec<f32> = (0..4)
        .map(|column| {
            (0..3)
                .filter(|_| condition_values[column] == 0)
                .map(|row| seed[row * 4 + column])
                .sum()
        })
        .collect();

    for runtime in runtimes() {
        runtime.enter(|| {
            for (track_taken, track_other) in [(true, false), (false, true), (true, true)] {
                let taken = leaf(&taken_values, &[3, 1], track_taken);
                let other = leaf(&other_values, &[4], track_other);
                let condition = bool_tensor(&condition_values, &[1, 4]);
                let output = taken.where_cond(&condition, &other).unwrap();
                backward(&output, &seed, &[3, 4]);

                let grad_values =
                    |tensor: &Tensor| tensor.grad().map(|grad| grad.to_vec::<f32>().unwrap());
                assert_eq!(
                    grad_values(&taken),
                    track_taken.then(|| expected_taken.clone())
                );
                assert_eq!(
                    grad_values(&other),
                    track_other.then(|| expected_other.clone())
                );
                if track_taken {
                    assert_eq!(taken.grad().unwrap().shape(), &[3, 1]);
                }
            }
        });
    }
}

#[test]
fn nonfinite_and_signed_zero_seeds_route_bitwise_and_unselected_gradients_are_positive_zero() {
    let condition_values = flags(10, 0);
    let seed = pattern(10, 2);
    let expected_taken: Vec<u32> = (0..10)
        .map(|index| {
            if condition_values[index] != 0 {
                seed[index].to_bits()
            } else {
                0
            }
        })
        .collect();
    let expected_other: Vec<u32> = (0..10)
        .map(|index| {
            if condition_values[index] == 0 {
                seed[index].to_bits()
            } else {
                0
            }
        })
        .collect();

    for runtime in runtimes() {
        runtime.enter(|| {
            let taken = leaf(&pattern(10, 0), &[10], true);
            let other = leaf(&pattern(10, 6), &[10], true);
            let output = taken
                .where_cond(&bool_tensor(&condition_values, &[10]), &other)
                .unwrap();

            backward(&output, &seed, &[10]);

            assert_eq!(bits(&taken.grad().unwrap()), expected_taken);
            assert_eq!(bits(&other.grad().unwrap()), expected_other);

            // Rank zero: the single seed goes to exactly one side.
            for selected in [1u8, 0] {
                let taken = leaf(&[1.0], &[], true);
                let other = leaf(&[2.0], &[], true);
                let output = taken
                    .where_cond(&bool_tensor(&[selected], &[]), &other)
                    .unwrap();

                backward(&output, &[-0.0], &[]);
                let (kept, dropped) = if selected == 1 {
                    (&taken, &other)
                } else {
                    (&other, &taken)
                };

                assert_eq!(bits(&kept.grad().unwrap()), vec![0x8000_0000]);
                assert_eq!(bits(&dropped.grad().unwrap()), vec![0]);
            }
        });
    }
}

#[test]
fn a_refused_seed_publishes_no_gradient_and_the_graph_can_be_retried() {
    for runtime in runtimes() {
        runtime.enter(|| {
            let taken = leaf(&[1.0, 2.0, 3.0, 4.0], &[4], true);
            let other = leaf(&[5.0, 6.0, 7.0, 8.0], &[4], true);
            let output = taken
                .where_cond(&bool_tensor(&[1, 0, 1, 0], &[4]), &other)
                .unwrap();

            let refused = output.backward_with(
                BackwardOptions::new()
                    .with_seed(float_tensor(&[1.0, 1.0, 1.0], &[3]))
                    .with_retain(false),
            );
            assert_eq!(refused.unwrap_err().kind(), ErrorKind::Shape);
            assert!(taken.grad().is_none());
            assert!(other.grad().is_none());

            backward(&output, &[1.0, 2.0, 3.0, 4.0], &[4]);
            assert_eq!(
                taken.grad().unwrap().to_vec::<f32>().unwrap(),
                vec![1.0, 0.0, 3.0, 0.0]
            );
            assert_eq!(
                other.grad().unwrap().to_vec::<f32>().unwrap(),
                vec![0.0, 2.0, 0.0, 4.0]
            );
        });
    }
}
