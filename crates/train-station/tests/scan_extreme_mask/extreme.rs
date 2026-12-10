//! `max`/`min` (ATen `amax`/`amin`) and `argmax`/`argmin`: NaN and signed-zero winners, ties, axes,
//! empty extents, views, refusals and gradient routing. S17.00e follows the pinned
//! `scale_grad_by_count` formula: divide by the equality count, then multiply by the mask.
use train_station::{ErrorKind, Tensor};

use super::{
    INF, NAN, assert_probe, assert_tensor_probe, backward, float_tensor, leaf, matrix, options,
    refusal, runtimes,
};

const VALUE_ROWS: [(&str, &[f32]); 6] = [
    ("nan", &[1.0, NAN, 3.0]),
    ("nan_first", &[NAN, 1.0, NAN]),
    ("negzero", &[-0.0, 0.0]),
    ("zerofirst", &[0.0, -0.0]),
    ("inf", &[-INF, INF, 2.0]),
    ("tie", &[2.0, 5.0, 5.0, 1.0]),
];

/// ATen `argmax` and `argmin` index of each `VALUE_ROWS` row.
const ARGMAX: [i64; 6] = [1, 0, 0, 0, 1, 1];
const ARGMIN: [i64; 6] = [1, 0, 0, 0, 0, 3];

#[test]
fn values_and_indices_equal_aten_for_nan_signed_zero_infinity_and_ties() {
    for runtime in runtimes() {
        runtime.enter(|| {
            for (row, (name, values)) in VALUE_ROWS.into_iter().enumerate() {
                let input = float_tensor(values, &[values.len()]);

                for dims in [&[0isize][..], &[]] {
                    assert_tensor_probe(
                        &format!("amax {name}"),
                        &input.max_dims(&options(dims, false)).unwrap(),
                    );
                    assert_tensor_probe(
                        &format!("amin {name}"),
                        &input.min_dims(&options(dims, false)).unwrap(),
                    );
                }

                assert_tensor_probe(
                    &format!("amax all {name}"),
                    &input.max_dims(&options(&[], false)).unwrap(),
                );

                let high = input.argmax(Some(0), false).unwrap();
                let low = input.argmin(Some(0), false).unwrap();
                assert_eq!(high.dtype().name(), "i64");

                assert_eq!(
                    high.to_vec::<i64>().unwrap(),
                    vec![ARGMAX[row]],
                    "argmax {name}"
                );
                assert_eq!(
                    low.to_vec::<i64>().unwrap(),
                    vec![ARGMIN[row]],
                    "argmin {name}"
                );
            }

            // A maximum tied at 7 and 100000 of 131072 lanes is found at its first lane, split across workers.
            let mut late = vec![0.0f32; 131_072];
            late[7] = 1.0;
            late[100_000] = 1.0;
            let high = float_tensor(&late, &[131_072]);

            assert_eq!(
                high.argmax(Some(0), false)
                    .unwrap()
                    .to_vec::<i64>()
                    .unwrap(),
                vec![7]
            );
            assert_eq!(
                high.max_dims(&options(&[0], false))
                    .unwrap()
                    .to_vec::<f32>()
                    .unwrap(),
                vec![1.0]
            );

            let low = float_tensor(
                &late.iter().map(|value| 1.0 - value).collect::<Vec<_>>(),
                &[131_072],
            );
            assert_eq!(
                low.argmin(Some(0), false).unwrap().to_vec::<i64>().unwrap(),
                vec![7]
            );
        });
    }
}

#[test]
fn axes_keepdim_rank_zero_and_refusals_follow_aten() {
    for runtime in runtimes() {
        runtime.enter(|| {
            let both = matrix().max_dims(&options(&[0, 1], false)).unwrap();
            assert_tensor_probe("amax m dims 0,1", &both);
            assert_tensor_probe(
                "amax m keepdim",
                &matrix().max_dims(&options(&[1], true)).unwrap(),
            );
            assert_eq!(
                matrix().max_dims(&options(&[1], true)).unwrap().shape(),
                &[2, 1]
            );

            assert_eq!(
                refusal(matrix().max_dims(&options(&[1, -1], false))),
                ErrorKind::Shape
            );
            assert_eq!(
                refusal(matrix().max_dims(&options(&[2], false))),
                ErrorKind::Index
            );
            assert_eq!(
                refusal(matrix().min_dims(&options(&[2], false))),
                ErrorKind::Index
            );

            let scalar = Tensor::from_iter([3.5f32], &[]).unwrap();
            assert_tensor_probe(
                "amax rank0",
                &scalar.max_dims(&options(&[0], false)).unwrap(),
            );
            assert_tensor_probe(
                "amax rank0 none",
                &scalar.max_dims(&options(&[], false)).unwrap(),
            );
            assert_eq!(
                scalar
                    .argmax(Some(0), false)
                    .unwrap()
                    .to_vec::<i64>()
                    .unwrap(),
                vec![0]
            );

            let kept = scalar.argmax(Some(-1), true).unwrap();
            assert_eq!(kept.to_vec::<i64>().unwrap(), vec![0]);
            let rows = matrix().argmax(Some(1), true).unwrap();
            assert_eq!(rows.shape(), &[2, 1]);
            assert_eq!(rows.to_vec::<i64>().unwrap(), vec![2, 2]);

            assert_eq!(refusal(matrix().argmax(Some(2), false)), ErrorKind::Index);
            assert_eq!(refusal(matrix().argmin(Some(-3), false)), ErrorKind::Index);
        });
    }
}

#[test]
fn an_empty_reduced_extent_is_refused_and_an_empty_output_publishes_nothing() {
    for runtime in runtimes() {
        runtime.enter(|| {
            let rows = Tensor::zeros(&[2, 0]).unwrap();
            let both = Tensor::zeros(&[0, 0]).unwrap();

            // The reduced extent is empty and the output is not: no identity exists.
            assert_eq!(
                refusal(rows.max_dims(&options(&[1], false))),
                ErrorKind::Execution
            );
            assert_eq!(
                refusal(rows.min_dims(&options(&[1], false))),
                ErrorKind::Execution
            );
            assert_eq!(refusal(rows.argmax(Some(1), false)), ErrorKind::Execution);
            assert_eq!(refusal(rows.argmin(Some(1), false)), ErrorKind::Execution);

            // The reduced extent is not empty and the output is: succeeds with shape [0].
            let kept = rows.max_dims(&options(&[0], false)).unwrap();
            assert_eq!(kept.shape(), &[0]);
            assert_eq!(rows.argmax(Some(0), false).unwrap().shape(), &[0]);

            // ATen also refuses the reduced empty axis when the output is empty too.
            assert_eq!(
                refusal(both.max_dims(&options(&[0], false))),
                ErrorKind::Execution
            );
            assert_eq!(
                refusal(both.min_dims(&options(&[0], false))),
                ErrorKind::Execution
            );
            assert_eq!(refusal(both.argmax(Some(0), false)), ErrorKind::Execution);
            assert_eq!(refusal(both.argmin(Some(0), false)), ErrorKind::Execution);
        });
    }
}

#[test]
fn extrema_gradients_follow_atens_divide_then_equality_mask() {
    for runtime in runtimes() {
        runtime.enter(|| {
            for (input_name, values) in [("uniq", [1.0f32, 3.0, 2.0]), ("inf", [1.0, INF, 2.0])] {
                for (seed_name, seed) in [("1.5", 1.5f32), ("-1.5", -1.5)] {
                    let high = leaf(&values, &[3]);
                    backward(&high.max_dims(&options(&[0], false)).unwrap(), &[seed]);
                    assert_probe(
                        &format!("amax grad {input_name} seed {seed_name}"),
                        &high.grad().unwrap().to_vec::<f32>().unwrap(),
                    );

                    let low = leaf(&values, &[3]);
                    backward(&low.min_dims(&options(&[0], false)).unwrap(), &[seed]);
                    assert_probe(
                        &format!("amin grad {input_name} seed {seed_name}"),
                        &low.grad().unwrap().to_vec::<f32>().unwrap(),
                    );
                }
            }

            // The zero equality mask multiplies the divided nonfinite seed, producing NaN.
            for (seed, winner) in [(INF, INF), (NAN, NAN)] {
                let input = leaf(&[1.0, 3.0, 2.0], &[3]);
                backward(&input.max_dims(&options(&[0], false)).unwrap(), &[seed]);
                let grad = input.grad().unwrap().to_vec::<f32>().unwrap();
                assert!(grad[0].is_nan());
                assert!(grad[2].is_nan());
                assert!(grad[1] == winner || (grad[1].is_nan() && winner.is_nan()));
            }

            // ATen amin/amax split finite ties; a NaN result has no equal input lanes.
            let tie = leaf(&[1.0, 1.0], &[2]);
            backward(&tie.max_dims(&options(&[0], false)).unwrap(), &[-1.0]);
            assert_eq!(
                tie.grad().unwrap().to_vec::<f32>().unwrap(),
                vec![-0.5, -0.5]
            );

            let nan = leaf(&[1.0, NAN, 2.0, NAN], &[4]);
            backward(&nan.min_dims(&options(&[0], false)).unwrap(), &[1.5]);
            assert!(
                nan.grad()
                    .unwrap()
                    .to_vec::<f32>()
                    .unwrap()
                    .iter()
                    .all(|value| value.is_nan())
            );
        });
    }
}

#[test]
fn views_and_multiple_axes_route_the_cotangent_by_logical_position() {
    for runtime in runtimes() {
        runtime.enter(|| {
            // Stored [2, 3]; the transposed view is [3, 2] and reduces dimension 0 over stored rows.
            let stored = leaf(&[1.0, 5.0, 3.0, 6.0, 2.0, 4.0], &[2, 3]);
            let view = stored.transpose(0, 1).unwrap();
            let reduced = view.max_dims(&options(&[0], false)).unwrap();
            assert_eq!(reduced.to_vec::<f32>().unwrap(), vec![5.0, 6.0]);
            backward(&reduced, &[1.0, 2.0]);
            assert_eq!(
                stored.grad().unwrap().to_vec::<f32>().unwrap(),
                vec![0.0, 1.0, 0.0, 2.0, 0.0, 0.0]
            );

            // Both axes of a [2, 3] tensor: one winner for the whole matrix.
            let input = leaf(&[1.0, 5.0, 3.0, 6.0, 2.0, 4.0], &[2, 3]);
            let lowest = input.min_dims(&options(&[0, 1], false)).unwrap();
            backward(&lowest, &[3.0]);
            assert_eq!(
                input.grad().unwrap().to_vec::<f32>().unwrap(),
                vec![3.0, 0.0, 0.0, 0.0, 0.0, 0.0]
            );

            let wide = float_tensor(&[1.0, 2.0], &[1, 2]).expand(&[3, 2]).unwrap();
            assert_eq!(
                wide.argmax(Some(0), false)
                    .unwrap()
                    .to_vec::<i64>()
                    .unwrap(),
                vec![0, 0]
            );
        });
    }
}

#[test]
fn argmax_and_argmin_carry_no_gradient_and_real_floats_are_reduced() {
    let tracked = leaf(&[1.0, 2.0], &[2]);
    let index = tracked.argmax(Some(0), false).unwrap();
    assert!(index.retain_grad().is_err());

    // Integers reduce in native order. The value stays I64 and the index is the first winner.
    let integer = Tensor::from_slice(&[1i64, 2]).unwrap();
    assert_eq!(
        integer
            .max_dims(&options(&[0], false))
            .unwrap()
            .to_vec::<i64>()
            .unwrap(),
        vec![2]
    );
    assert_eq!(
        integer
            .argmax(Some(0), false)
            .unwrap()
            .to_vec::<i64>()
            .unwrap(),
        vec![1]
    );

    let wide = Tensor::from_slice(&[1.0f64, 2.0]).unwrap();
    assert_eq!(
        wide.min_dims(&options(&[0], false))
            .unwrap()
            .to_vec::<f64>()
            .unwrap(),
        vec![1.0]
    );
    assert_eq!(
        wide.argmin(Some(0), false)
            .unwrap()
            .to_vec::<i64>()
            .unwrap(),
        vec![0]
    );
}
