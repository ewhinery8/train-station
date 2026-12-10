//! `std` gradient for an empty reduced domain, strided and tracked inputs, a second use, a refused
//! seed and kernel and worker agreement.
use train_station::{BackwardOptions, ErrorKind, SliceRange, Tensor};

use super::{
    NAN, assert_same_values, backward, dyadic, expected_gradient, float_tensor, leaf, options,
    runtimes,
};

#[test]
fn an_empty_reduced_domain_gives_an_empty_or_zero_filled_gradient() {
    for runtime in runtimes() {
        runtime.enter(|| {
            // A reduced axis of size zero: the output is NaN per slot and no element exists.
            let input = leaf(&[], &[0, 3]);
            let output = input.std_dims(&options(&[0], false, 1)).unwrap();
            assert_same_values(&output.to_vec::<f32>().unwrap(), &[NAN; 3]);
            backward(&output, &[1.0, 2.0, 3.0]);
            let grad = input.grad().unwrap();
            assert_eq!(grad.shape(), &[0, 3]);
            assert!(grad.to_vec::<f32>().unwrap().is_empty());

            // An empty output: nothing is reduced and the gradient is zero-filled.
            let input = leaf(&[], &[3, 0]);
            let output = input.std_dims(&options(&[0], false, 1)).unwrap();
            assert_eq!(output.shape(), &[0]);
            backward(&output, &[]);
            assert_eq!(input.grad().unwrap().shape(), &[3, 0]);
        });
    }
}

#[test]
fn strided_seeds_and_tracked_inputs_are_read_and_written_through_their_layouts() {
    for runtime in runtimes() {
        runtime.enter(|| {
            let values = dyadic(12);
            let reference_seed = [0.5f32, -1.0, 0.25];
            let expected = expected_gradient((&values, &[3, 4]), (&[1], 1), &reference_seed);

            // A column of a [3, 2] matrix has stride two and a byte offset.
            let strided = float_tensor(&[9.0, 0.5, 9.0, -1.0, 9.0, 0.25], &[3, 2])
                .slice(1, SliceRange::new(1, 2))
                .unwrap()
                .squeeze(Some(1))
                .unwrap();
            assert!(!strided.layout().is_contiguous());
            let input = leaf(&values, &[3, 4]);
            let output = input.std_dims(&options(&[1], false, 1)).unwrap();
            output
                .backward_with(BackwardOptions::new().with_seed(strided).with_retain(false))
                .unwrap();
            assert_same_values(&input.grad().unwrap().to_vec::<f32>().unwrap(), &expected);

            // A stride-zero seed is one value on every output element.
            let expanded = Tensor::scalar(-0.75f32).unwrap().expand(&[3]).unwrap();
            let input = leaf(&values, &[3, 4]);
            let output = input.std_dims(&options(&[1], false, 1)).unwrap();
            output
                .backward_with(
                    BackwardOptions::new()
                        .with_seed(expanded)
                        .with_retain(false),
                )
                .unwrap();
            assert_same_values(
                &input.grad().unwrap().to_vec::<f32>().unwrap(),
                &expected_gradient((&values, &[3, 4]), (&[1], 1), &[-0.75; 3]),
            );

            // A transposed view: the gradient lands on the stored [4, 4] leaf in its own layout.
            let stored = dyadic(16);
            let input = leaf(&stored, &[4, 4]);
            let view = input.transpose(0, 1).unwrap();
            let seed = [1.0f32, 2.0, 3.0, 4.0];
            backward(&view.std_dims(&options(&[1], false, 1)).unwrap(), &seed);
            let logical: Vec<f32> = (0..16)
                .map(|flat| stored[(flat % 4) * 4 + flat / 4])
                .collect();
            let by_view = expected_gradient((&logical, &[4, 4]), (&[1], 1), &seed);
            let expected: Vec<f32> = (0..16)
                .map(|flat| by_view[(flat % 4) * 4 + flat / 4])
                .collect();
            assert_same_values(&input.grad().unwrap().to_vec::<f32>().unwrap(), &expected);
        });
    }
}

#[test]
fn a_second_use_accumulates_and_an_untracked_input_has_no_graph() {
    for runtime in runtimes() {
        runtime.enter(|| {
            let plain = float_tensor(&dyadic(8), &[2, 4]);
            assert!(
                plain
                    .std_dims(&options(&[0], false, 1))
                    .unwrap()
                    .backward()
                    .is_err()
            );

            let values = dyadic(8);
            let input = leaf(&values, &[2, 4]);
            let rows = input.std_dims(&options(&[1], false, 0)).unwrap();
            let columns = input.std_dims(&options(&[0], false, 1)).unwrap();
            backward(&rows, &[3.0, 6.0]);
            backward(&columns, &[1.0, 2.0, 3.0, 4.0]);
            let by_rows = expected_gradient((&values, &[2, 4]), (&[1], 0), &[3.0, 6.0]);
            let by_columns =
                expected_gradient((&values, &[2, 4]), (&[0], 1), &[1.0, 2.0, 3.0, 4.0]);
            let expected: Vec<f32> = by_rows
                .iter()
                .zip(&by_columns)
                .map(|(rows, columns)| rows + columns)
                .collect();
            assert_same_values(&input.grad().unwrap().to_vec::<f32>().unwrap(), &expected);
        });
    }
}

#[test]
fn a_refused_seed_publishes_no_gradient_and_the_graph_can_be_retried() {
    for runtime in runtimes() {
        runtime.enter(|| {
            let values = dyadic(8);
            let input = leaf(&values, &[2, 4]);
            let output = input.std_dims(&options(&[1], false, 1)).unwrap();

            let refused = output.backward_with(
                BackwardOptions::new()
                    .with_seed(float_tensor(&[1.0, 1.0, 1.0], &[3]))
                    .with_retain(false),
            );
            assert_eq!(refused.err().unwrap().kind(), ErrorKind::Shape);
            assert!(input.grad().is_none());

            backward(&output, &[3.0, 6.0]);
            assert_same_values(
                &input.grad().unwrap().to_vec::<f32>().unwrap(),
                &expected_gradient((&values, &[2, 4]), (&[1], 1), &[3.0, 6.0]),
            );
        });
    }
}

#[test]
fn kernel_and_worker_choices_agree_bitwise_on_the_forward_and_the_gradient() {
    let values: Vec<f32> = (0..70_000)
        .map(|index| (index as f32 * 0.37).sin() * 3.0)
        .collect();
    let mut reference: Option<(Vec<f32>, Vec<f32>)> = None;
    for runtime in runtimes() {
        runtime.enter(|| {
            let input = leaf(&values, &[70, 1000]);
            let output = input.std_dims(&options(&[1], false, 1)).unwrap();
            let seeds: Vec<f32> = (0..70).map(|index| index as f32 * 0.1 - 3.0).collect();
            backward(&output, &seeds);

            let found = (
                output.to_vec::<f32>().unwrap(),
                input.grad().unwrap().to_vec::<f32>().unwrap(),
            );

            match &reference {
                None => reference = Some(found),
                Some((forward, grad)) => {
                    assert_same_values(&found.0, forward);
                    assert_same_values(&found.1, grad);
                }
            }
        });
    }
}
