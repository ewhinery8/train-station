//! `mean` gradient: the seed scaled by `1 / n` and broadcast over the reduced axes, signed and
//! nonfinite seeds, an empty reduced domain, strided and expanded inputs and seed publication.
use train_station::{BackwardOptions, ErrorKind, Tensor};

use super::{dyadic, float_tensor, options, plan, runtimes};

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

/// The scale the VJP multiplies the seed by: `1 / n` in F64, rounded once to F32.
fn scale(extent: usize) -> f32 {
    (1.0f64 / extent as f64) as f32
}

/// Bit equality, except that two NaNs agree.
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

/// The input gradient written from the definition: every input element receives its output
/// element's seed times `scale(n)`, so the reduced axes broadcast the seed.
fn expected_gradient(shape: &[usize], dims: &[isize], seed: &[f32]) -> Vec<f32> {
    let (_, reduced) = plan(shape, dims, false);
    let extent: usize = shape
        .iter()
        .zip(&reduced)
        .filter_map(|(&size, &gone)| gone.then_some(size))
        .product();
    let factor = scale(extent);

    (0..shape.iter().product::<usize>())
        .map(|flat| {
            let mut rest = flat;
            let mut slot = 0;
            let mut stride = 1;

            for axis in (0..shape.len()).rev() {
                let coordinate = rest % shape[axis];
                rest /= shape[axis];
                if !reduced[axis] {
                    slot += coordinate * stride;
                    stride *= shape[axis];
                }
            }

            seed[slot] * factor
        })
        .collect()
}

fn output_count(shape: &[usize], dims: &[isize]) -> usize {
    let (_, reduced) = plan(shape, dims, false);
    shape
        .iter()
        .zip(&reduced)
        .filter_map(|(&size, &gone)| (!gone).then_some(size))
        .product()
}

#[test]
fn the_seed_is_scaled_and_broadcast_over_every_reduced_axis_class() {
    let cases: [(&[usize], &[isize]); 11] = [
        (&[5], &[]),
        (&[7], &[0]),
        (&[3, 4], &[0]),
        (&[3, 4], &[1]),
        (&[3, 4], &[-1, 0]),
        (&[2, 3, 4], &[0, 2]),
        (&[2, 3, 4], &[1]),
        (&[2, 3, 4], &[-3, -2, -1]),
        (&[4, 1, 3], &[1]),
        (&[1], &[]),
        (&[2, 1, 2, 1, 2, 1, 2, 1, 3], &[1, 4, 8]),
    ];
    for runtime in runtimes() {
        runtime.enter(|| {
            for (shape, dims) in cases {
                let count: usize = shape.iter().product();
                for keepdim in [false, true] {
                    let input = leaf(&dyadic(count), shape);
                    let output = input.mean_dims(&options(dims, keepdim)).unwrap();

                    // Distinct signed dyadic seeds make a misrouted element visible.
                    let seed: Vec<f32> = (0..output.numel())
                        .map(|index| (index as f32 - 2.5) * 0.375)
                        .collect();

                    backward(&output, &seed);
                    let grad = input.grad().unwrap();
                    assert_eq!(grad.shape(), shape);
                    assert_same_values(&grad, &expected_gradient(shape, dims, &seed));
                }
            }
        });
    }
}

#[test]
fn a_scalar_output_spreads_one_seed_over_every_element() {
    for runtime in runtimes() {
        runtime.enter(|| {
            // Rank-zero input, with and without an axis: the mean is the element, scale one.
            for dims in [&[][..], &[0], &[-1]] {
                let input = leaf(&[3.5], &[]);
                backward(&input.mean_dims(&options(dims, false)).unwrap(), &[-1.25]);
                assert_eq!(input.grad().unwrap().shape(), &[] as &[usize]);
                assert_eq!(input.grad().unwrap().to_vec::<f32>().unwrap(), vec![-1.25]);
            }

            // Seven elements: the seed times the F32 rounding of 1/7, not seed / 7.
            let input = leaf(&dyadic(7), &[7]);
            backward(&input.mean().unwrap(), &[3.0]);
            assert_eq!(
                input.grad().unwrap().to_vec::<f32>().unwrap(),
                vec![3.0 * scale(7); 7]
            );
        });
    }
}

#[test]
fn nonfinite_and_signed_zero_seeds_route_bitwise() {
    let inf = f32::INFINITY;
    let seed = [inf, f32::NAN, -inf, -0.0, 0.0, 1.0e38];
    for runtime in runtimes() {
        runtime.enter(|| {
            // Rows reduced: every element of a row receives its row's seed times 1/4.
            let input = leaf(&dyadic(24), &[6, 4]);
            let output = input.mean_dims(&options(&[1], false)).unwrap();
            backward(&output, &seed);

            assert_same_values(
                &input.grad().unwrap(),
                &expected_gradient(&[6, 4], &[1], &seed),
            );

            let grad = input.grad().unwrap().to_vec::<f32>().unwrap();
            // The signs of infinity and zero survive; `-0 * 0.25` is `-0`.
            assert_eq!(grad[0], inf);
            assert!(grad[4].is_nan());
            assert_eq!(grad[8], -inf);
            assert_eq!(grad[12].to_bits(), 0x8000_0000);
            assert_eq!(grad[16].to_bits(), 0);

            // One scalar output with a nonfinite seed reaches every element.
            for value in [inf, -inf, f32::NAN, -0.0] {
                let input = leaf(&dyadic(9), &[3, 3]);
                backward(&input.mean().unwrap(), &[value]);
                assert_same_values(&input.grad().unwrap(), &[value * scale(9); 9]);
            }
        });
    }
}

#[test]
fn an_empty_reduced_domain_gives_an_empty_or_zero_gradient_and_never_divides_by_zero() {
    for runtime in runtimes() {
        runtime.enter(|| {
            // Every empty-domain input has no elements, so its gradient is an empty tensor of
            // the input shape.
            for (shape, dims) in [
                (&[0usize, 3][..], &[0isize][..]),
                (&[0, 3], &[]),
                (&[2, 0], &[1]),
                (&[0], &[]),
                (&[2, 0, 4], &[1]),
            ] {
                let input = leaf(&[], shape);
                let output = input.mean_dims(&options(dims, false)).unwrap();

                // The NaN outputs take a nonfinite seed without effect.
                backward(&output, &vec![f32::NAN; output.numel()]);

                let grad = input.grad().unwrap();
                assert_eq!(grad.shape(), shape);
                assert!(grad.to_vec::<f32>().unwrap().is_empty());
            }

            // An empty output (the reduced domain is not empty) seeds nothing.
            let input = leaf(&[], &[0, 3]);
            let output = input.mean_dims(&options(&[1], false)).unwrap();
            assert_eq!(output.numel(), 0);
            backward(&output, &[]);
            assert_eq!(input.grad().unwrap().shape(), &[0, 3]);
        });
    }
}

#[test]
fn a_strided_or_expanded_tracked_input_receives_its_gradient_at_the_stored_leaf() {
    for runtime in runtimes() {
        runtime.enter(|| {
            // A transposed view: the gradient lands on the stored [3, 4] leaf in its own layout.
            let stored = dyadic(12);
            let input = leaf(&stored, &[3, 4]);
            let view = input.transpose(0, 1).unwrap();
            backward(
                &view.mean_dims(&options(&[1], false)).unwrap(),
                &[1.0, 2.0, 3.0, 4.0],
            );

            let grad = input.grad().unwrap();
            assert_eq!(grad.shape(), &[3, 4]);

            // View row r (stored column r) holds seed r + 1; each element gets seed / 3 as F32.
            let factor = scale(3);
            let expected: Vec<f32> = (0..12).map(|flat| (flat % 4 + 1) as f32 * factor).collect();
            assert_same_values(&grad, &expected);

            // An expanded view of a [1, 3] leaf: four equal rows of 0.25 of the seed sum back to
            // exactly the seed.
            let input = leaf(&[1.0, -2.0, 0.5], &[1, 3]);
            let expanded = input.expand(&[4, 3]).unwrap();
            backward(
                &expanded.mean_dims(&options(&[0], false)).unwrap(),
                &[0.5, -1.0, 2.0],
            );
            assert_eq!(input.grad().unwrap().shape(), &[1, 3]);
            assert_eq!(
                input.grad().unwrap().to_vec::<f32>().unwrap(),
                vec![0.5, -1.0, 2.0]
            );
        });
    }
}

#[test]
fn an_untracked_input_has_no_graph_and_a_second_use_accumulates() {
    for runtime in runtimes() {
        runtime.enter(|| {
            let plain = float_tensor(&dyadic(6), &[2, 3]);
            // Nothing tracked: the output is not part of a graph and cannot run backward.
            assert!(
                plain
                    .mean_dims(&options(&[0], false))
                    .unwrap()
                    .backward()
                    .is_err()
            );

            // The mean twice from one leaf adds the two scaled seeds.
            let input = leaf(&dyadic(6), &[2, 3]);
            let first = input.mean_dims(&options(&[1], false)).unwrap();
            let second = input.mean_dims(&options(&[0], false)).unwrap();

            backward(&first, &[3.0, 6.0]);
            backward(&second, &[1.0, 2.0, 3.0]);

            let seed_rows = [3.0f32, 6.0];
            let seed_columns = [1.0f32, 2.0, 3.0];
            let expected: Vec<f32> = (0..6)
                .map(|flat| seed_rows[flat / 3] * scale(3) + seed_columns[flat % 3] * scale(2))
                .collect();

            assert_same_values(&input.grad().unwrap(), &expected);
        });
    }
}

#[test]
fn a_refused_seed_publishes_no_gradient_and_the_graph_can_be_retried() {
    for runtime in runtimes() {
        runtime.enter(|| {
            let input = leaf(&dyadic(6), &[2, 3]);
            let output = input.mean_dims(&options(&[1], false)).unwrap();

            let refused = output.backward_with(
                BackwardOptions::new()
                    .with_seed(float_tensor(&[1.0, 1.0, 1.0], &[3]))
                    .with_retain(false),
            );
            assert_eq!(refused.unwrap_err().kind(), ErrorKind::Shape);
            assert!(input.grad().is_none());

            backward(&output, &[3.0, 6.0]);
            assert_same_values(
                &input.grad().unwrap(),
                &expected_gradient(&[2, 3], &[1], &[3.0, 6.0]),
            );
            assert_eq!(output_count(&[2, 3], &[1]), 2);
        });
    }
}
