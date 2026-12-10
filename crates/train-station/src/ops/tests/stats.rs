//! Critical reductions, scans, and seeded gradients.

use crate::error::ErrorKind;
use crate::gradtrack::BackwardOptions;
use crate::ops::{AxisKeep, NormOptions, VarOptions};
use crate::tensor::Tensor;

fn values(shape: &[usize], data: &[f32]) -> Tensor {
    Tensor::from_slice(data).unwrap().reshape(shape).unwrap()
}

fn grad_of(input: &Tensor, output: Tensor, seed: &[f32]) -> Vec<f32> {
    let seed = Tensor::from_slice(seed)
        .unwrap()
        .reshape(output.shape())
        .unwrap();
    apply_seed(input, output, seed)
}

fn apply_seed(input: &Tensor, output: Tensor, seed: Tensor) -> Vec<f32> {
    output
        .backward_with(BackwardOptions {
            seed: Some(seed),
            ..BackwardOptions::default()
        })
        .unwrap();
    input.grad().unwrap().to_vec::<f32>().unwrap()
}

fn offset_scalar(value: f32) -> Tensor {
    let parent = Tensor::from_slice(&[0.0f32, value]).unwrap();
    let seed = parent
        .slice(0, crate::layout::SliceRange::new(1, 2))
        .unwrap()
        .squeeze(Some(0))
        .unwrap();
    assert_eq!(seed.shape(), &[] as &[usize]);
    assert_ne!(seed.layout().byte_offset(), 0);
    seed
}

fn column_seed(logical: &[f32]) -> Tensor {
    let mut packed = Vec::with_capacity(logical.len() * 2);
    for value in logical {
        packed.push(*value);
        packed.push(50.0);
    }
    let parent = Tensor::from_slice(&packed)
        .unwrap()
        .reshape(&[logical.len(), 2])
        .unwrap();
    let seed = parent
        .slice(1, crate::layout::SliceRange::new(0, 1))
        .unwrap()
        .squeeze(Some(1))
        .unwrap();
    assert!(!seed.layout().is_contiguous());
    seed
}

#[test]
fn empty_var_is_nan_and_empty_output_is_empty() {
    let empty = values(&[0, 3], &[]);
    let reduced = empty
        .var_dims(&VarOptions::new([0], false, 1))
        .unwrap()
        .to_vec::<f32>()
        .unwrap();
    assert_eq!(reduced.len(), 3);
    assert!(reduced.iter().all(|value| value.is_nan()));

    let over = values(&[3], &[1.0, 2.0, 3.0])
        .var_dims(&VarOptions::new([0], false, 3))
        .unwrap()
        .to_vec::<f32>()
        .unwrap();
    // n == correction divides a positive sum of squares by zero, as ATen does.
    assert_eq!(over[0], f32::INFINITY);

    let constant = values(&[3], &[2.0, 2.0, 2.0])
        .var_dims(&VarOptions::new([0], false, 3))
        .unwrap()
        .to_vec::<f32>()
        .unwrap();
    assert!(constant[0].is_nan());

    let none = values(&[2, 0], &[])
        .var_dims(&VarOptions::new([0], false, 0))
        .unwrap();
    assert_eq!(none.numel(), 0);
}

#[test]
fn large_offset_variance_matches_an_independent_two_pass() {
    let data = [1.0e6f32, 1.0e6 + 1.0, 1.0e6 + 2.0];

    let actual = values(&[3], &data)
        .var_dims(&VarOptions::new([0], false, 0))
        .unwrap()
        .to_vec::<f32>()
        .unwrap()[0];

    let mean = data.iter().map(|value| f64::from(*value)).sum::<f64>() / 3.0;
    let squares = data
        .iter()
        .map(|value| {
            let delta = f64::from(*value) - mean;
            delta * delta
        })
        .sum::<f64>();
    let truth = (squares / 3.0) as f32;

    assert_eq!(actual.to_bits(), truth.to_bits());
}

#[test]
fn norm_orders_cover_zero_infinite_and_power_paths() {
    let data = [1.0f32, -2.0, 0.0, 3.0];
    let row = values(&[4], &data);

    let at = |order: f32| {
        row.norm_dims(&NormOptions::new(order, Some(Box::new([0])), false))
            .unwrap()
            .to_vec::<f32>()
            .unwrap()[0]
    };

    assert_eq!(at(0.0), 3.0);
    assert_eq!(at(f32::INFINITY), 3.0);
    assert_eq!(at(f32::NEG_INFINITY), 0.0);
    assert_eq!(at(2.0), (1.0f32 + 4.0 + 9.0).sqrt());
    assert!(at(3.0).is_finite());

    let mixed = values(&[2], &[0.0, 2.0]);
    assert_eq!(
        mixed
            .norm_dims(&NormOptions::new(-1.0, Some(Box::new([0])), false))
            .unwrap()
            .to_vec::<f32>()
            .unwrap()[0],
        0.0
    );

    for lane in [[0.0, f32::NAN], [f32::NAN, 0.0]] {
        let got = values(&[2], &lane)
            .norm_dims(&NormOptions::new(-1.0, Some(Box::new([0])), false))
            .unwrap()
            .to_vec::<f32>()
            .unwrap()[0];
        assert!(got.is_nan(), "{lane:?}");
    }

    let zeros = values(&[3], &[0.0, 0.0, 0.0]);
    assert_eq!(
        zeros
            .norm_dims(&NormOptions::new(2.0, Some(Box::new([0])), false))
            .unwrap()
            .to_vec::<f32>()
            .unwrap()[0],
        0.0
    );

    let error =
        match values(&[0, 2], &[]).norm_dims(&NormOptions::new(-1.0, Some(Box::new([0])), false)) {
            Ok(_) => panic!("empty negative norm published a value"),
            Err(error) => error,
        };

    assert_eq!(error.kind(), ErrorKind::Execution);
}

#[test]
fn norm_boundaries_match_the_reference_subgradient() {
    let zeros = values(&[2], &[0.0, 0.0]).requires_grad(true).unwrap();
    let norm = zeros
        .norm_dims(&NormOptions::new(1.0, Some(Box::new([0])), false))
        .unwrap();

    assert_eq!(apply_seed(&zeros, norm, offset_scalar(5.0)), vec![0.0, 0.0]);

    let tied = values(&[3], &[1.0, -1.0, 0.5]).requires_grad(true).unwrap();
    let norm = tied
        .norm_dims(&NormOptions::new(f32::INFINITY, Some(Box::new([0])), false))
        .unwrap();

    assert_eq!(
        apply_seed(&tied, norm, offset_scalar(3.0)),
        vec![1.5, -1.5, 0.0]
    );

    // p = 0 counts nonzeros: LibTorch publishes no gradient, which accumulates as zero.
    let counted = values(&[3], &[0.0, 2.0, -1.0]).requires_grad(true).unwrap();
    let norm = counted
        .norm_dims(&NormOptions::new(0.0, Some(Box::new([0])), false))
        .unwrap();

    assert_eq!(
        apply_seed(&counted, norm, offset_scalar(2.0)),
        vec![0.0, 0.0, 0.0]
    );
}

#[test]
fn logsumexp_and_log_softmax_handle_empty_and_nonfinite_rows() {
    let empty = values(&[0, 2], &[])
        .logsumexp_dim(0, false)
        .unwrap()
        .to_vec::<f32>()
        .unwrap();

    assert_eq!(empty.len(), 2);
    assert!(
        empty
            .iter()
            .all(|value| value.to_bits() == f32::NEG_INFINITY.to_bits())
    );

    let special = values(
        &[3],
        &[f32::NEG_INFINITY, f32::NEG_INFINITY, f32::NEG_INFINITY],
    );

    assert_eq!(
        special
            .logsumexp_dim(0, false)
            .unwrap()
            .to_vec::<f32>()
            .unwrap()[0]
            .to_bits(),
        f32::NEG_INFINITY.to_bits()
    );

    let infinite = values(&[2], &[1.0, f32::INFINITY]);
    assert_eq!(
        infinite
            .logsumexp_dim(0, false)
            .unwrap()
            .to_vec::<f32>()
            .unwrap()[0]
            .to_bits(),
        f32::INFINITY.to_bits()
    );

    assert!(
        values(&[2], &[f32::NAN, 1.0])
            .logsumexp_dim(0, false)
            .unwrap()
            .to_vec::<f32>()
            .unwrap()[0]
            .is_nan()
    );

    let finite = values(&[2], &[1.0, 2.0]);
    let softmax = finite.log_softmax(0).unwrap().to_vec::<f32>().unwrap();
    assert!(softmax.iter().all(|value| value.is_finite()));
    let mass = softmax.iter().map(|value| value.exp()).sum::<f32>();
    assert!((mass - 1.0).abs() < 1.0e-6);

    let _ = AxisKeep::new(0, false);
}

#[test]
fn cumprod_gradient_handles_one_zero_and_several_zeros() {
    let one = values(&[4], &[2.0, 0.0, 3.0, 4.0])
        .requires_grad(true)
        .unwrap();
    let output = one.cumprod(0).unwrap();
    let grad = grad_of(&one, output, &[1.0, 1.0, 1.0, 1.0]);

    assert_eq!(grad, vec![1.0, 32.0, 0.0, 0.0]);

    let many = values(&[4], &[2.0, 0.0, 3.0, 0.0])
        .requires_grad(true)
        .unwrap();
    let output = many.cumprod(0).unwrap();
    let grad = grad_of(&many, output, &[1.0, 1.0, 1.0, 1.0]);

    assert_eq!(grad, vec![1.0, 8.0, 0.0, 0.0]);
}

#[test]
fn cumsum_gradient_is_the_reverse_scan() {
    let input = values(&[4], &[1.0, 2.0, 3.0, 4.0])
        .requires_grad(true)
        .unwrap();
    let output = input.cumsum(0).unwrap();
    let grad = grad_of(&input, output, &[1.0, 1.0, 1.0, 1.0]);

    assert_eq!(grad, vec![4.0, 3.0, 2.0, 1.0]);
}

#[test]
fn strided_seeds_address_the_live_layout() {
    let rows = values(&[2, 2], &[3.0, 4.0, 6.0, 8.0])
        .requires_grad(true)
        .unwrap();
    let norm = rows
        .norm_dims(&NormOptions::new(2.0, Some(Box::new([1])), false))
        .unwrap();

    let expanded = Tensor::from_slice(&[2.0f32])
        .unwrap()
        .reshape(&[1])
        .unwrap()
        .expand(&[2])
        .unwrap();

    assert!(!expanded.layout().is_contiguous());
    let grad = apply_seed(&rows, norm, expanded);
    assert_eq!(grad, vec![1.2, 1.6, 1.2, 1.6]);

    let moments = values(&[2, 2], &[1.0, 3.0, 2.0, 6.0])
        .requires_grad(true)
        .unwrap();
    let variance = moments.var_dims(&VarOptions::new([1], false, 1)).unwrap();
    let sliced = column_seed(&[1.0, 2.0]);
    let grad = apply_seed(&moments, variance, sliced);
    assert_eq!(grad, vec![-2.0, 2.0, -8.0, 8.0]);

    let deviation = values(&[2, 2], &[1.0, 3.0, 2.0, 6.0])
        .requires_grad(true)
        .unwrap();
    let std = deviation.std_dims(&VarOptions::new([1], false, 1)).unwrap();
    let grad = apply_seed(&deviation, std, column_seed(&[1.0, 1.0]));
    let unit = 1.0 / 2.0f32.sqrt();

    for (actual, truth) in grad.iter().zip([-unit, unit, -unit, unit]) {
        assert!((actual - truth).abs() < 1.0e-6, "{actual} {truth}");
    }

    let logits = values(&[2], &[1.0e8, 1.0e8]).requires_grad(true).unwrap();
    let summed = logits.logsumexp_dim(0, false).unwrap();

    assert_eq!(
        summed.to_vec::<f32>().unwrap()[0].to_bits(),
        1.0e8f32.to_bits()
    );

    let grad = apply_seed(&logits, summed, offset_scalar(1.0));
    assert_eq!(grad, vec![1.0, 1.0]);

    let parent = values(&[2, 4], &[1.0e8, 1.0e8, 0.0, 0.0, -1.0e8, -1.0e8, 0.0, 0.0]);
    let shifted = parent
        .slice(1, crate::layout::SliceRange::new(0, 2))
        .unwrap()
        .requires_grad(true)
        .unwrap();

    assert!(!shifted.layout().is_contiguous());
    let logged = shifted.log_softmax(1).unwrap();
    let half = -(2.0f32.ln());
    let published = logged.to_vec::<f32>().unwrap();
    assert_eq!(published, vec![half, half, half, half]);

    let seed = Tensor::from_slice(&[1.0f32, 0.0, 0.0, 1.0])
        .unwrap()
        .reshape(&[2, 2])
        .unwrap()
        .transpose(0, 1)
        .unwrap();
    assert!(!seed.layout().is_contiguous());
    let grad = apply_seed(&shifted, logged, seed);
    let expected = [0.5, -0.5, -0.5, 0.5];

    for (actual, truth) in grad.iter().zip(expected) {
        assert!((actual - truth).abs() < 1.0e-6, "{actual} {truth}");
    }
}

#[test]
fn scan_seeds_honor_live_strides() {
    let input = values(&[2, 2], &[1.0, 2.0, 3.0, 4.0])
        .requires_grad(true)
        .unwrap();
    let output = input.cumsum(1).unwrap();

    let seed = Tensor::from_slice(&[1.0f32, 9.0, 1.0, 9.0])
        .unwrap()
        .reshape(&[2, 2])
        .unwrap()
        .slice(1, crate::layout::SliceRange::new(0, 1))
        .unwrap()
        .expand(&[2, 2])
        .unwrap();

    let grad = apply_seed(&input, output, seed);
    assert_eq!(grad, vec![2.0, 1.0, 2.0, 1.0]);
}

#[test]
fn variance_gradient_matches_the_analytic_two_pass() {
    let input = values(&[3], &[1.0, 2.0, 3.0]).requires_grad(true).unwrap();
    let output = input.var_dims(&VarOptions::new([0], false, 0)).unwrap();
    let grad = grad_of(&input, output, &[1.0]);

    let expected = [-2.0 / 3.0, 0.0, 2.0 / 3.0];
    for (actual, truth) in grad.iter().zip(expected) {
        assert!((actual - truth).abs() < 1.0e-6, "{actual} {truth}");
    }
}

/// A `[2, 2]` seed whose logical `(i, j)` is `logical[i][j]`, stored transposed.
fn transposed_seed(logical: [[f32; 2]; 2]) -> Tensor {
    let packed = [logical[0][0], logical[1][0], logical[0][1], logical[1][1]];
    let seed = Tensor::from_slice(&packed)
        .unwrap()
        .reshape(&[2, 2])
        .unwrap()
        .transpose(0, 1)
        .unwrap();
    assert!(!seed.layout().is_contiguous());

    seed
}

/// Rows of `[2, 2, 3]` reduced on the last axis, each with its own seed lane.
fn check_transposed_seed(
    reduce: impl Fn(&Tensor) -> Tensor,
    gradient: impl Fn(&[f64], f64) -> Vec<f64>,
) {
    let data = [
        1.0f32, 2.0, 4.0, -3.0, 0.5, 2.5, 6.0, -1.0, 0.0, 0.25, -2.0, 3.0,
    ];
    let logical = [[1.0f32, 2.0], [-3.0, 0.5]];

    let input = values(&[2, 2, 3], &data).requires_grad(true).unwrap();
    let grad = apply_seed(&input, reduce(&input), transposed_seed(logical));

    for row in 0..4 {
        let lane: Vec<f64> = data[row * 3..row * 3 + 3]
            .iter()
            .map(|value| f64::from(*value))
            .collect();
        let seed = f64::from(logical[row / 2][row % 2]);
        for (step, truth) in gradient(&lane, seed).into_iter().enumerate() {
            let actual = f64::from(grad[row * 3 + step]);
            assert!(
                (actual - truth).abs() <= 2.0e-6 * truth.abs().max(1.0),
                "row {row} step {step}: {actual} vs {truth}"
            );
        }
    }
}

fn mean_and_square_sum(lane: &[f64]) -> (f64, f64) {
    let mean = lane.iter().sum::<f64>() / lane.len() as f64;
    (mean, lane.iter().map(|value| (value - mean).powi(2)).sum())
}

#[test]
fn transposed_nonuniform_seeds_reach_norm_var_std_and_logsumexp() {
    check_transposed_seed(
        |input| {
            input
                .norm_dims(&NormOptions::new(2.0, Some(Box::new([2])), false))
                .unwrap()
        },
        |lane, seed| {
            let norm = lane.iter().map(|value| value * value).sum::<f64>().sqrt();
            lane.iter().map(|value| seed * value / norm).collect()
        },
    );
    check_transposed_seed(
        |input| input.var_dims(&VarOptions::new([2], false, 1)).unwrap(),
        |lane, seed| {
            let (mean, _) = mean_and_square_sum(lane);
            let denominator = (lane.len() - 1) as f64;
            lane.iter()
                .map(|value| seed * 2.0 * (value - mean) / denominator)
                .collect()
        },
    );
    check_transposed_seed(
        |input| input.std_dims(&VarOptions::new([2], false, 1)).unwrap(),
        |lane, seed| {
            let (mean, squares) = mean_and_square_sum(lane);
            let denominator = (lane.len() - 1) as f64;
            let std = (squares / denominator).sqrt();
            lane.iter()
                .map(|value| seed * (value - mean) / (denominator * std))
                .collect()
        },
    );
    check_transposed_seed(
        |input| input.logsumexp_dim(2, false).unwrap(),
        |lane, seed| {
            let total: f64 = lane.iter().map(|value| value.exp()).sum();
            lane.iter()
                .map(|value| seed * value.exp() / total)
                .collect()
        },
    );
}

#[test]
fn masked_rows_with_whole_negative_infinity_blocks_stay_finite() {
    let mut masked = vec![f32::NEG_INFINITY; 3072];
    masked[2500] = 1.0;
    masked[1030] = 2.0;

    let row = values(&[3072], &masked).requires_grad(true).unwrap();
    let published = row.logsumexp_dim(0, false).unwrap();

    let truth = 2.0 + (1.0f64 + (-1.0f64).exp()).ln();
    let actual = published.to_vec::<f32>().unwrap()[0];
    assert!((f64::from(actual) - truth).abs() < 1.0e-6, "{actual}");

    let grad = apply_seed(&row, published, offset_scalar(1.0));
    let weight = 1.0 / (1.0 + 1.0f64.exp());
    assert!((f64::from(grad[1030]) - (1.0 - weight)).abs() < 1.0e-6);
    assert!((f64::from(grad[2500]) - weight).abs() < 1.0e-6);
    assert_eq!(grad.iter().filter(|value| **value != 0.0).count(), 2);

    let shifted = row.log_softmax(0).unwrap().to_vec::<f32>().unwrap();
    assert!((f64::from(shifted[1030]) + (1.0 + (-1.0f64).exp()).ln()).abs() < 1.0e-6);
    assert_eq!(shifted[0], f32::NEG_INFINITY);
}
