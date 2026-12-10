//! `var` gradient: `f32(2 / dof) * seed * (value - mean)` with `dof = n - correction`, the
//! whole-tensor form at `dof <= 0`, signed and nonfinite seeds, strided seeds and inputs, an empty
//! reduced domain and seed publication. The literal rows are native LibTorch 2.14 observations
//! (`r03-02f07-var-probe.txt`).
use train_station::{BackwardOptions, ErrorKind, SliceRange, Tensor};

use super::{dyadic, float_tensor, options, plan, runtimes, slots};

const NAN: f32 = f32::NAN;
const INF: f32 = f32::INFINITY;

fn leaf(values: &[f32], shape: &[usize]) -> Tensor {
    float_tensor(values, shape).requires_grad(true).unwrap()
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

/// Gradient of `var` over `dims` with `seed`, as a vector.
fn gradient(input: (&[f32], &[usize]), axes: (&[isize], usize), seed: &[f32]) -> Vec<f32> {
    let (values, shape) = input;
    let input = leaf(values, shape);
    let output = input.var_dims(&options(axes.0, false, axes.1)).unwrap();
    backward(&output, seed);

    let grad = input.grad().unwrap();
    assert_eq!(grad.shape(), shape);
    grad.to_vec::<f32>().unwrap()
}

/// Bit equality, except that two NaNs agree.
fn assert_same_values(actual: &[f32], expected: &[f32]) {
    assert_eq!(actual.len(), expected.len());
    for (index, (&got, &want)) in actual.iter().zip(expected).enumerate() {
        assert!(
            (got.is_nan() && want.is_nan()) || got.to_bits() == want.to_bits(),
            "element {index}: got {got} ({:#010x}), expected {want} ({:#010x})",
            got.to_bits(),
            want.to_bits()
        );
    }
}

/// The gradient written from `var_backward`: per element `f32(2 / dof) * seed * (value - mean)`,
/// where the whole-tensor form (empty `dims` or a rank-zero input) at `dof <= 0` is the seed times
/// NaN where the value equals the mean and times `+Inf` elsewhere.
fn expected_gradient(
    (values, shape): (&[f32], &[usize]),
    (dims, correction): (&[isize], usize),
    seed: &[f32],
) -> Vec<f32> {
    let (_, reduced) = plan(shape, dims, false);
    let (slot_of, outputs, extent) = slots(shape, &reduced);

    let mut sums = vec![0.0f64; outputs];
    for (&slot, &value) in slot_of.iter().zip(values) {
        sums[slot] += f64::from(value);
    }

    let whole_tensor = dims.is_empty() || shape.is_empty();
    let degrees_of_freedom = extent as f64 - correction as f64;

    slot_of
        .iter()
        .zip(values)
        .map(|(&slot, &value)| {
            let mean = (sums[slot] / extent as f64) as f32;

            if whole_tensor && degrees_of_freedom <= 0.0 {
                return seed[slot] * if value == mean { NAN } else { INF };
            }

            let factor = (2.0 / degrees_of_freedom) as f32;

            factor * seed[slot] * (value - mean)
        })
        .collect()
}

#[test]
fn every_axes_correction_and_shape_class_matches_the_definition_bitwise() {
    // Power-of-two extents at most 16: the mean and the deviations are exact in F32.
    let cases: [(&[usize], &[&[isize]]); 7] = [
        (&[8], &[&[], &[0]]),
        (&[2, 4], &[&[], &[0], &[1], &[-1], &[0, 1], &[1, 0]]),
        (
            &[2, 2, 4],
            &[&[], &[0], &[1], &[2], &[0, 2], &[2, 0], &[1, 2], &[0, 1, 2]],
        ),
        (&[4, 1, 2], &[&[1], &[0, 1], &[-2, 2], &[]]),
        (&[1], &[&[], &[0]]),
        (&[], &[&[], &[0], &[-1]]),
        (
            &[2, 1, 2, 1, 2, 1, 2, 1, 1],
            &[&[1, 4, 8], &[0, 2, 4, 6], &[]],
        ),
    ];
    for runtime in runtimes() {
        runtime.enter(|| {
            for (shape, axes_list) in cases {
                let count: usize = shape.iter().product();
                let values = dyadic(count);
                for dims in axes_list {
                    let (_, reduced) = plan(shape, dims, false);
                    let (_, outputs, _) = slots(shape, &reduced);
                    // Distinct signed dyadic seeds make a misrouted element visible.
                    let seed: Vec<f32> = (0..outputs)
                        .map(|index| (index as f32 - 2.5) * 0.375)
                        .collect();
                    for correction in [0, 1, 2, 5] {
                        assert_same_values(
                            &gradient((&values, shape), (dims, correction), &seed),
                            &expected_gradient((&values, shape), (dims, correction), &seed),
                        );
                    }
                }
            }
        });
    }
}

#[test]
fn the_whole_tensor_form_at_or_below_zero_dof_is_infinity_or_nan_scaled_by_the_seed() {
    for runtime in runtimes() {
        runtime.enter(|| {
            let spread = [1.0, 2.0, 3.0];
            // Native: the element equal to the mean is NaN (inf * 0), the others carry the seed's
            // sign; the same at dof 0 and below.
            for correction in [3, 4] {
                assert_same_values(
                    &gradient((&spread, &[3]), (&[], correction), &[1.0]),
                    &[INF, NAN, INF],
                );
            }
            assert_same_values(
                &gradient((&spread, &[3]), (&[], 3), &[-1.0]),
                &[-INF, NAN, -INF],
            );
            // A zero or NaN seed times infinity is NaN everywhere.
            assert_same_values(&gradient((&spread, &[3]), (&[], 3), &[0.0]), &[NAN; 3]);
            assert_same_values(&gradient((&spread, &[3]), (&[], 3), &[NAN]), &[NAN; 3]);
            // A constant tensor: every element equals the mean.
            assert_same_values(&gradient((&[2.0; 3], &[3]), (&[], 3), &[1.0]), &[NAN; 3]);
            // A matrix with no element on the mean is infinity everywhere.
            assert_same_values(
                &gradient((&[1.0, 2.0, 3.0, 5.0], &[2, 2]), (&[], 4), &[1.0]),
                &[INF; 4],
            );
            // A rank-zero input is one element: count one, correction one is NaN; the explicit
            // axis 0 takes the same whole-tensor form.
            for dims in [&[][..], &[0]] {
                assert_same_values(&gradient((&[3.0], &[]), (dims, 1), &[1.0]), &[NAN]);
                // Correction zero: 2 * seed * 0, which keeps the seed's sign.
                assert_eq!(
                    gradient((&[3.0], &[]), (dims, 0), &[-2.0])[0].to_bits(),
                    0x8000_0000
                );
            }
        });
    }
}

#[test]
fn the_axis_form_divides_by_the_signed_dof_even_at_zero_or_below() {
    for runtime in runtimes() {
        runtime.enter(|| {
            let spread = [1.0, 2.0, 3.0];
            // dof 0: infinity times the signed deviation; the element on the mean is NaN.
            assert_same_values(
                &gradient((&spread, &[3]), (&[0], 3), &[1.0]),
                &[-INF, NAN, INF],
            );
            assert_same_values(
                &gradient((&spread, &[3]), (&[0], 3), &[-1.0]),
                &[INF, NAN, -INF],
            );
            assert_same_values(&gradient((&spread, &[3]), (&[0], 3), &[0.0]), &[NAN; 3]);
            // dof -1: a finite negative factor, so the gradient has the opposite sign of dof +1
            // and the element on the mean is a signed zero.
            let negative = gradient((&spread, &[3]), (&[0], 4), &[1.0]);
            assert_same_values(&negative, &[2.0, -0.0, -2.0]);
            assert_eq!(negative[1].to_bits(), 0x8000_0000);
            assert_same_values(
                &gradient((&spread, &[3]), (&[0], 4), &[-0.5]),
                &[-1.0, 0.0, 1.0],
            );
            // A constant row: infinity * 0 is NaN at dof 0 and a signed zero at dof -1.
            assert_same_values(&gradient((&[2.0; 3], &[3]), (&[0], 3), &[1.0]), &[NAN; 3]);
            let constant = gradient((&[2.0; 3], &[3]), (&[0], 4), &[1.0]);
            assert!(constant.iter().all(|value| value.to_bits() == 0x8000_0000));
            // Every axis listed is the axis form, not the whole-tensor form.
            let values = [1.0, 2.0, 3.0, 5.0];
            assert_same_values(
                &gradient((&values, &[2, 2]), (&[0, 1], 4), &[1.0]),
                &[-INF, -INF, INF, INF],
            );
            assert_same_values(
                &gradient((&values, &[2, 2]), (&[0, 1], 5), &[1.0]),
                &[3.5, 1.5, -0.5, -4.5],
            );
            // Rows of a matrix: per-row signs; a singleton row at correction one has dof zero.
            assert_same_values(
                &gradient(
                    (&[1.0, 2.0, 4.0, 5.0, 6.0, 7.0], &[2, 3]),
                    (&[0], 2),
                    &[1.0, -1.0, 2.0],
                ),
                &[-INF, INF, -INF, INF, -INF, INF],
            );
            assert_same_values(
                &gradient((&[3.0, 4.0], &[2, 1]), (&[1], 1), &[1.0, -2.0]),
                &[NAN; 2],
            );
        });
    }
}

#[test]
fn ordinary_dof_matches_native_and_nonfinite_values_and_seeds_follow_ieee() {
    for runtime in runtimes() {
        runtime.enter(|| {
            let values = [1.0, 2.0, 4.0];
            // Native: correction 0 gives 2/3 * (x - 7/3) per element.
            let seeded = gradient((&values, &[3]), (&[], 0), &[INF]);
            assert_same_values(&seeded, &[-INF, -INF, INF]);
            assert_same_values(&gradient((&values, &[3]), (&[0], 1), &[NAN]), &[NAN; 3]);
            // A NaN input makes the mean NaN, so every element is NaN.
            assert_same_values(
                &gradient((&[1.0, NAN, 3.0], &[3]), (&[0], 0), &[1.0]),
                &[NAN; 3],
            );
            // An infinite input: the infinite element's deviation is NaN, the others -inf.
            let inf_input = gradient((&[1.0, INF, 4.0], &[3]), (&[0], 1), &[1.0]);
            assert_eq!(inf_input[0], -INF);
            assert!(inf_input[1].is_nan());
            assert_eq!(inf_input[2], -INF);
            // A signed-zero seed keeps its sign through the product: 2/3 * -0 * delta is -0 for a
            // zero or positive deviation and +0 for the negative one.
            let signed = gradient((&[1.0, 2.0, 3.0], &[3]), (&[0], 0), &[-0.0]);
            assert_eq!(signed[0].to_bits(), 0);
            assert_eq!(signed[1].to_bits(), 0x8000_0000);
            assert_eq!(signed[2].to_bits(), 0x8000_0000);
        });
    }
}

#[test]
fn an_empty_reduced_domain_gives_an_empty_gradient() {
    for runtime in runtimes() {
        runtime.enter(|| {
            // Every empty-domain input has no elements, so its gradient is an empty tensor of the
            // input shape, whatever the correction and the seed.
            for correction in [0usize, 1, 4] {
                for (shape, dims) in [
                    (&[0usize, 3][..], &[0isize][..]),
                    (&[0, 3], &[]),
                    (&[2, 0], &[1]),
                    (&[0], &[]),
                    (&[2, 0, 4], &[1]),
                ] {
                    let input = leaf(&[], shape);
                    let output = input.var_dims(&options(dims, false, correction)).unwrap();
                    backward(&output, &vec![NAN; output.numel()]);
                    let grad = input.grad().unwrap();
                    assert_eq!(grad.shape(), shape);
                    assert!(grad.to_vec::<f32>().unwrap().is_empty());
                }
            }

            // An empty output (the reduced domain is not empty) seeds nothing.
            let input = leaf(&[], &[0, 3]);
            let output = input.var_dims(&options(&[1], false, 1)).unwrap();
            assert_eq!(output.numel(), 0);
            backward(&output, &[]);
            assert_eq!(input.grad().unwrap().shape(), &[0, 3]);
        });
    }
}

#[test]
fn a_strided_expanded_or_offset_seed_is_read_through_its_layout() {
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
            let output = input.var_dims(&options(&[1], false, 1)).unwrap();
            output
                .backward_with(BackwardOptions::new().with_seed(strided).with_retain(false))
                .unwrap();
            assert_same_values(&input.grad().unwrap().to_vec::<f32>().unwrap(), &expected);

            // A stride-zero seed is one value on every output element.
            let expanded = Tensor::scalar(-0.75f32).unwrap().expand(&[3]).unwrap();
            let input = leaf(&values, &[3, 4]);
            let output = input.var_dims(&options(&[1], false, 1)).unwrap();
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
        });
    }
}

#[test]
fn a_strided_or_expanded_tracked_input_receives_its_gradient_at_the_stored_leaf() {
    for runtime in runtimes() {
        runtime.enter(|| {
            // A transposed view: the gradient lands on the stored [4, 4] leaf in its own layout.
            let stored = dyadic(16);
            let input = leaf(&stored, &[4, 4]);
            let view = input.transpose(0, 1).unwrap();
            let seed = [1.0f32, 2.0, 3.0, 4.0];

            backward(&view.var_dims(&options(&[1], false, 1)).unwrap(), &seed);

            let logical: Vec<f32> = (0..16)
                .map(|flat| stored[(flat % 4) * 4 + flat / 4])
                .collect();
            let by_view = expected_gradient((&logical, &[4, 4]), (&[1], 1), &seed);
            let expected: Vec<f32> = (0..16)
                .map(|flat| by_view[(flat % 4) * 4 + flat / 4])
                .collect();
            assert_same_values(&input.grad().unwrap().to_vec::<f32>().unwrap(), &expected);

            // An expanded view of a [1, 4] leaf: four equal rows; the gradients sum back to one row.
            let row = [1.0f32, -2.0, 0.5, 1.5];
            let input = leaf(&row, &[1, 4]);
            let expanded = input.expand(&[4, 4]).unwrap();
            backward(
                &expanded.var_dims(&options(&[1], false, 0)).unwrap(),
                &[0.5; 4],
            );

            let one = expected_gradient((&row, &[4]), (&[0], 0), &[0.5]);
            let grad = input.grad().unwrap();
            assert_eq!(grad.shape(), &[1, 4]);
            let grad = grad.to_vec::<f32>().unwrap();

            for (got, one) in grad.iter().zip(&one) {
                assert!((got - 4.0 * one).abs() <= 1.0e-6, "{got} {one}");
            }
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
                    .var_dims(&options(&[0], false, 1))
                    .unwrap()
                    .backward()
                    .is_err()
            );

            let values = dyadic(8);
            let input = leaf(&values, &[2, 4]);
            let rows = input.var_dims(&options(&[1], false, 0)).unwrap();
            let columns = input.var_dims(&options(&[0], false, 1)).unwrap();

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
            let output = input.var_dims(&options(&[1], false, 1)).unwrap();

            let refused = output.backward_with(
                BackwardOptions::new()
                    .with_seed(float_tensor(&[1.0, 1.0, 1.0], &[3]))
                    .with_retain(false),
            );
            assert_eq!(refused.unwrap_err().kind(), ErrorKind::Shape);
            assert!(input.grad().is_none());

            backward(&output, &[3.0, 6.0]);
            assert_same_values(
                &input.grad().unwrap().to_vec::<f32>().unwrap(),
                &expected_gradient((&values, &[2, 4]), (&[1], 1), &[3.0, 6.0]),
            );
        });
    }
}
