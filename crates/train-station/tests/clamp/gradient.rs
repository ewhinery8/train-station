//! Scalar `clamp` gradient (ATen's scalar-bound `clamp_backward`): the seed passes only
//! strictly between the bounds; everything else is exact `+0`.
use train_station::{BackwardOptions, ErrorKind, Tensor};

use super::{BOUNDS, bits, float_tensor, pattern, runtimes};

fn leaf(values: &[f32], shape: &[usize]) -> Tensor {
    float_tensor(values, shape).requires_grad(true).unwrap()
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

/// One cotangent slot from the definition: the seed's own bits strictly between the bounds
/// (a NaN or infinite seed included), exact `+0` otherwise, for NaN input, NaN bounds and
/// reversed or equal bounds too.
fn slot_bits(seed: f32, value: f32, (min, max): (f32, f32)) -> u32 {
    if value > min && value < max {
        seed.to_bits()
    } else {
        0
    }
}

#[test]
fn the_endpoints_are_inactive_and_the_interior_passes_the_seed() {
    for runtime in runtimes() {
        runtime.enter(|| {
            let input = leaf(&[-2.0, -1.0, -0.5, 0.0, 0.5, 1.0, 2.0], &[7]);
            let output = input.clamp(-1.0, 1.0).unwrap();
            backward(&output, &[1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0], &[7]);
            assert_eq!(
                input.grad().unwrap().to_vec::<f32>().unwrap(),
                vec![0.0, 0.0, 3.0, 4.0, 5.0, 0.0, 0.0]
            );
        });
    }
}

#[test]
fn every_value_class_and_bound_class_routes_the_seed_by_the_definition() {
    let values = pattern(60, 0);

    // Finite and nonfinite signed seeds, including NaN and -0, to check routing on the bits.
    let seeds: Vec<f32> = [1.5, -2.0, f32::INFINITY, f32::NEG_INFINITY, -0.0, f32::NAN]
        .iter()
        .cycle()
        .take(60)
        .copied()
        .collect();

    for runtime in runtimes() {
        runtime.enter(|| {
            for (min, max) in BOUNDS {
                let input = leaf(&values, &[60]);
                backward(&input.clamp(min, max).unwrap(), &seeds, &[60]);
                let got = bits(&input.grad().unwrap());

                for index in 0..60 {
                    let want = slot_bits(seeds[index], values[index], (min, max));
                    assert!(
                        got[index] == want
                            || (f32::from_bits(got[index]).is_nan()
                                && f32::from_bits(want).is_nan()),
                        "bounds ({min}, {max}) element {index}: got {:#010x}, want {want:#010x}",
                        got[index]
                    );
                }
            }
        });
    }
}

#[test]
fn nan_bounds_and_reversed_bounds_give_exact_positive_zero_everywhere() {
    for runtime in runtimes() {
        runtime.enter(|| {
            for bounds in [(f32::NAN, 1.0), (-1.0, f32::NAN), (1.0, -1.0), (0.5, 0.5)] {
                let input = leaf(&[-2.0, 0.0, 0.5, 2.0, f32::NAN], &[5]);
                backward(
                    &input.clamp(bounds.0, bounds.1).unwrap(),
                    &[1.0, f32::INFINITY, -3.0, f32::NAN, 5.0],
                    &[5],
                );

                assert_eq!(bits(&input.grad().unwrap()), vec![0; 5], "{bounds:?}");
            }
        });
    }
}

#[test]
fn infinite_bounds_leave_infinite_inputs_inactive() {
    for runtime in runtimes() {
        runtime.enter(|| {
            let input = leaf(&[f32::NEG_INFINITY, -1.0, f32::INFINITY], &[3]);
            backward(
                &input.clamp(f32::NEG_INFINITY, f32::INFINITY).unwrap(),
                &[1.0, 2.0, 3.0],
                &[3],
            );

            assert_eq!(
                input.grad().unwrap().to_vec::<f32>().unwrap(),
                vec![0.0, 2.0, 0.0]
            );
        });
    }
}

#[test]
fn the_in_place_form_differentiates_through_its_snapshot() {
    for runtime in runtimes() {
        runtime.enter(|| {
            let input = leaf(&[-2.0, -1.0, 0.5, 1.0, 2.0], &[5]);
            let mut working = input.mul(&Tensor::scalar(2.0).unwrap()).unwrap();
            working.clamp_(-2.0, 2.0).unwrap();
            backward(&working, &[1.0, 1.0, 1.0, 1.0, 1.0], &[5]);

            // x * 2 is -4, -2, 1, 2, 4: only the interior value passes, scaled by 2.
            assert_eq!(
                input.grad().unwrap().to_vec::<f32>().unwrap(),
                vec![0.0, 0.0, 2.0, 0.0, 0.0]
            );
        });
    }
}

#[test]
fn a_refused_seed_publishes_no_gradient_and_the_graph_can_be_retried() {
    for runtime in runtimes() {
        runtime.enter(|| {
            let input = leaf(&[-2.0, 0.0, 0.5, 2.0], &[4]);
            let output = input.clamp(-1.0, 1.0).unwrap();

            let refused = output.backward_with(
                BackwardOptions::new()
                    .with_seed(float_tensor(&[1.0, 1.0, 1.0], &[3]))
                    .with_retain(false),
            );
            assert_eq!(refused.unwrap_err().kind(), ErrorKind::Shape);
            assert!(input.grad().is_none());

            backward(&output, &[1.0, 2.0, 3.0, 4.0], &[4]);
            assert_eq!(
                input.grad().unwrap().to_vec::<f32>().unwrap(),
                vec![0.0, 2.0, 3.0, 0.0]
            );
        });
    }
}
