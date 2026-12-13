//! Public overloads preserve stored values and use the overload-specific VJP.

use crate::dtype::{Bf16, F16};
use crate::error::ErrorKind;
use crate::gradtrack::BackwardOptions;
use crate::layout::SliceRange;
use crate::ops::min::tiles::Real;
use crate::ops::shared::reduction::ReduceOptions;
use crate::tensor::Tensor;

#[test]
fn optional_arg_dimension_preserves_legacy_calls_and_flattens_logical_layouts() {
    optional::<f32>();
    optional::<f64>();
    optional::<F16>();
    optional::<Bf16>();
}

fn optional<E: Real>() {
    let input = Tensor::from_iter(
        [4.0, 1.0, -2.0, 9.0, -2.0, 9.0].map(E::from_number),
        &[2, 3],
    )
    .unwrap();

    for input in [input.clone(), input.transpose(0, 1).unwrap()] {
        let expected = if input.shape() == [2, 3] {
            [2, 3]
        } else {
            [3, 1]
        };
        for (result, expected) in [
            (input.argmin(None, false).unwrap(), expected[0]),
            (input.argmax(None, false).unwrap(), expected[1]),
        ] {
            assert!(result.shape().is_empty());
            assert_eq!(result.to_vec::<i64>().unwrap(), [expected]);
        }
        assert_eq!(input.argmin(None, true).unwrap().shape(), &[1, 1]);
        assert_eq!(
            input.argmax(Some(-1), false).unwrap().shape(),
            &[input.shape()[0]]
        );
        assert_eq!(
            input.argmax(Some(-1), true).unwrap().shape(),
            &[input.shape()[0], 1]
        );
    }

    let scalar = Tensor::from_iter([E::from_number(-2.0)], &[]).unwrap();
    for result in [
        scalar.argmin(None, true),
        scalar.argmax(None, false),
        scalar.argmin(Some(0), true),
    ] {
        let result = result.unwrap();
        assert!(result.shape().is_empty());
        assert_eq!(result.to_vec::<i64>().unwrap(), [0]);
    }
}

#[test]
fn dim_values_use_first_indices_and_scatter_nonuniform_seeds() {
    dim_gradient::<f32>();
    dim_gradient::<f64>();
    dim_gradient::<F16>();
    dim_gradient::<Bf16>();
}

fn dim_gradient<E: Real>() {
    let input = Tensor::from_iter([1.0, 1.0, 5.0, 7.0, 7.0, 3.0].map(E::from_number), &[2, 3])
        .unwrap()
        .transpose(0, 1)
        .unwrap()
        .requires_grad(true)
        .unwrap();
    let seed = Tensor::from_iter([3.0, 50.0, -2.0, 50.0].map(E::from_number), &[2, 2])
        .unwrap()
        .slice(1, SliceRange::new(0, 1))
        .unwrap()
        .squeeze(Some(1))
        .unwrap();

    for (minimum, expected_values, expected_indices, expected_grad) in [
        (true, [1.0, 3.0], [0, 2], [3.0, 0.0, 0.0, 0.0, 0.0, -2.0]),
        (false, [5.0, 7.0], [2, 0], [0.0, -2.0, 0.0, 0.0, 3.0, 0.0]),
    ] {
        input.zero_grad().unwrap();
        let (values, indices) = if minimum {
            input.min_dim(0, false)
        } else {
            input.max_dim(0, false)
        }
        .unwrap();

        assert!(indices.track().is_none());
        assert!(values.track().is_some());
        assert_eq!(indices.to_vec::<i64>().unwrap(), expected_indices);
        assert_eq!(numbers::<E>(&values), expected_values);

        values
            .backward_with(BackwardOptions {
                seed: Some(seed.clone()),
                ..BackwardOptions::default()
            })
            .unwrap();
        assert_eq!(numbers::<E>(&input.grad().unwrap()), expected_grad);
    }
}

fn numbers<E: Real>(tensor: &Tensor) -> Vec<f64> {
    tensor
        .to_vec::<E>()
        .unwrap()
        .into_iter()
        .map(Real::number)
        .collect()
}

#[test]
fn full_extrema_share_all_ties_and_keep_positive_zero_off_the_mask() {
    full_gradient::<f32>();
    full_gradient::<f64>();
    full_gradient::<F16>();
    full_gradient::<Bf16>();
}

fn full_gradient<E: Real>() {
    for (minimum, data) in [(true, [1.0, 1.0, 5.0]), (false, [5.0, 5.0, 1.0])] {
        for seed in [-3.0, f64::INFINITY, f64::NAN] {
            let input = Tensor::from_iter(data.map(E::from_number), &[3])
                .unwrap()
                .requires_grad(true)
                .unwrap();

            let output = if minimum { input.min() } else { input.max() }.unwrap();
            output
                .backward_with(BackwardOptions {
                    seed: Some(Tensor::from_iter([E::from_number(seed)], &[]).unwrap()),
                    ..BackwardOptions::default()
                })
                .unwrap();

            let found = numbers::<E>(&input.grad().unwrap());
            for &value in &found[..2] {
                if seed.is_nan() {
                    assert!(value.is_nan());
                } else {
                    assert_eq!(value, seed / 2.0);
                }
            }

            assert_eq!(found[2].to_bits(), 0.0f64.to_bits());
        }
    }
}

#[test]
fn full_nan_ties_and_dim_nan_indices_have_different_correct_gradients() {
    nan_gradient::<f32>();
    nan_gradient::<f64>();
    nan_gradient::<F16>();
    nan_gradient::<Bf16>();
}

fn nan_gradient<E: Real>() {
    for minimum in [true, false] {
        let input = Tensor::from_iter([2.0, f64::NAN, f64::NAN].map(E::from_number), &[3])
            .unwrap()
            .requires_grad(true)
            .unwrap();

        let full = if minimum { input.min() } else { input.max() }.unwrap();
        assert!(numbers::<E>(&full)[0].is_nan());
        full.backward().unwrap();
        assert_eq!(numbers::<E>(&input.grad().unwrap()), [0.0, 0.5, 0.5]);

        input.zero_grad().unwrap();
        let (value, index) = if minimum {
            input.min_dim(0, false)
        } else {
            input.max_dim(0, false)
        }
        .unwrap();

        assert!(index.track().is_none());
        assert_eq!(index.to_vec::<i64>().unwrap(), [1]);
        value.backward().unwrap();
        assert_eq!(numbers::<E>(&input.grad().unwrap()), [0.0, 1.0, 0.0]);
    }
}

#[test]
fn paired_outputs_keep_first_nan_payloads_and_signed_zero_bits() {
    let payload = f32::from_bits(0x7fc0_0011);
    let input = Tensor::from_iter([-0.0f32, 0.0, payload, f32::NAN], &[2, 2]).unwrap();

    for (values, indices) in [
        input.min_dim(1, false).unwrap(),
        input.max_dim(1, true).unwrap(),
    ] {
        assert_eq!(indices.to_vec::<i64>().unwrap(), [0, 0]);
        let bits: Vec<_> = values
            .to_vec::<f32>()
            .unwrap()
            .iter()
            .map(|value| value.to_bits())
            .collect();
        assert_eq!(bits, [0x8000_0000, 0x7fc0_0011]);
    }
}

#[test]
fn full_half_gradients_round_once_after_tie_division() {
    let input = Tensor::from_slice(&[F16::from_f32(1.0); 3])
        .unwrap()
        .requires_grad(true)
        .unwrap();

    input.min().unwrap().backward().unwrap();

    assert_eq!(
        input.grad().unwrap().to_vec::<F16>().unwrap(),
        [F16(0x3555); 3]
    );

    let input = Tensor::from_slice(&[Bf16::from_f32(1.0); 3])
        .unwrap()
        .requires_grad(true)
        .unwrap();

    input.max().unwrap().backward().unwrap();

    assert_eq!(
        input.grad().unwrap().to_vec::<Bf16>().unwrap(),
        [Bf16(0x3eab); 3]
    );
}

#[test]
fn paired_f64_values_do_not_narrow_and_both_output_orders_realize() {
    let input = Tensor::from_slice(&[1.0f64, 1.0 + f64::EPSILON]).unwrap();
    let (value, index) = input.max_dim(0, false).unwrap();
    assert_eq!(value.to_vec::<f64>().unwrap(), [1.0 + f64::EPSILON]);
    assert_eq!(index.to_vec::<i64>().unwrap(), [1]);

    let (value, index) = input.min_dim(0, true).unwrap();
    assert_eq!(index.to_vec::<i64>().unwrap(), [0]);
    assert_eq!(value.to_vec::<f64>().unwrap(), [1.0]);
}

#[test]
fn overloads_check_axes_and_empty_domains_before_execution() {
    let input = Tensor::from_slice(&[1.0f32, 2.0]).unwrap();
    assert_eq!(
        input.min_dim(2, false).err().unwrap().kind(),
        ErrorKind::Index
    );
    assert_eq!(
        input.max_dim(-3, true).err().unwrap().kind(),
        ErrorKind::Index
    );

    let empty = Tensor::from_iter(std::iter::empty::<f64>(), &[0, 3]).unwrap();
    for result in [
        empty.min(),
        empty.max(),
        empty.argmin(None, true),
        empty.argmax(None, false),
    ] {
        assert_eq!(result.err().unwrap().kind(), ErrorKind::Execution);
    }

    assert_eq!(
        empty.min_dim(0, false).err().unwrap().kind(),
        ErrorKind::Execution
    );

    let (values, indices) = empty.max_dim(1, false).unwrap();
    assert_eq!(values.shape(), &[0]);
    assert_eq!(indices.shape(), &[0]);
    assert!(values.to_vec::<f64>().unwrap().is_empty());
    assert!(indices.to_vec::<i64>().unwrap().is_empty());

    // Existing amin/amax semantics remain separate from full min/max, including their VJP.
    assert_eq!(
        input
            .min_dims(&ReduceOptions::all())
            .unwrap()
            .to_vec::<f32>()
            .unwrap(),
        [1.0]
    );
}
