//! `std` gradient: ATen's `std_backward`, bit for bit, at ordinary, zero and negative degrees of
//! freedom, signed and nonfinite seeds and the `var_backward` identity.
use super::{
    INF, NAN, assert_same_values, backward, dyadic, expected_gradient, float_tensor, gradient,
    leaf, options, runtimes, shape_classes, slots,
};

#[test]
fn every_axes_correction_and_shape_class_matches_std_backward_bitwise() {
    for runtime in runtimes() {
        runtime.enter(|| {
            for (shape, axes_list) in shape_classes() {
                let values = dyadic(shape.iter().product());
                for dims in axes_list {
                    let (_, outputs, _) = slots(shape, dims);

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
fn ordinary_degrees_of_freedom_match_the_native_values_bitwise() {
    for runtime in runtimes() {
        runtime.enter(|| {
            let ramp = [1.0, 2.0, 3.0];
            assert_same_values(
                &gradient((&ramp, &[3]), (&[0], 0), &[1.0]),
                &[
                    f32::from_bits(0xbed1_05eb),
                    0.0,
                    f32::from_bits(0x3ed1_05eb),
                ],
            );
            assert_same_values(
                &gradient((&ramp, &[3]), (&[0], 1), &[-0.75]),
                &[0.375, -0.0, -0.375],
            );
            assert_same_values(
                &gradient((&ramp, &[3]), (&[0], 2), &[1.0]),
                &[
                    f32::from_bits(0xbf35_04f3),
                    0.0,
                    f32::from_bits(0x3f35_04f3),
                ],
            );
            assert_same_values(
                &gradient((&[1.0, 2.0, 4.0, 8.0, 16.0], &[5]), (&[0], 1), &[0.3]),
                &[
                    f32::from_bits(0xbd82_f48f),
                    f32::from_bits(0xbd53_8b0e),
                    f32::from_bits(0xbcdd_9dde),
                    f32::from_bits(0x3cb5_52a0),
                    f32::from_bits(0x3df6_cce7),
                ],
            );
        });
    }
}

#[test]
fn at_zero_degrees_of_freedom_the_infinite_deviation_zeroes_the_cotangent_and_the_gradient_is_nan()
{
    for runtime in runtimes() {
        runtime.enter(|| {
            let ramp = [1.0, 2.0, 3.0];

            // Native: infinity (the variance factor 2 / 0) times zero (the cotangent seed / inf) is
            // NaN for every seed, including 0 and -1; a constant row is NaN already in the forward.
            for seed in [1.0, -1.0, 0.0] {
                assert_same_values(&gradient((&ramp, &[3]), (&[0], 3), &[seed]), &[NAN; 3]);
            }
            assert_same_values(&gradient((&[2.0; 3], &[3]), (&[0], 3), &[1.0]), &[NAN; 3]);
            // The whole-tensor form is NaN on the mean and infinity times zero elsewhere.
            assert_same_values(&gradient((&ramp, &[3]), (&[], 3), &[1.0]), &[NAN; 3]);
            assert_same_values(&gradient((&[2.0; 3], &[3]), (&[], 3), &[1.0]), &[NAN; 3]);
            // Every axis listed is the axis form; the whole-tensor form needs an absent `dim`.
            let matrix = [1.0, 2.0, 3.0, 5.0];
            assert_same_values(
                &gradient((&matrix, &[2, 2]), (&[0, 1], 4), &[1.0]),
                &[NAN; 4],
            );
            // Native: count two over an axis at correction three is below zero degrees of freedom, so the
            // cotangent is zero and the gradient a signed zero.
            let rows = [1.0, 2.0, 4.0, 5.0, 6.0, 7.0];
            assert_same_values(
                &gradient((&rows, &[2, 3]), (&[1], 3), &[1.0, -1.0]),
                &[NAN; 6],
            );
            assert_same_values(
                &gradient((&rows, &[2, 3]), (&[0], 3), &[1.0, -1.0, 2.0]),
                &[0.0, -0.0, 0.0, -0.0, 0.0, -0.0],
            );
        });
    }
}

#[test]
fn below_zero_degrees_of_freedom_the_axis_form_is_a_signed_zero_and_the_whole_form_is_nan() {
    for runtime in runtimes() {
        runtime.enter(|| {
            let ramp = [1.0, 2.0, 3.0];

            // Native: the cotangent is zero (seed / inf), times the finite negative factor
            // 2 / (n - correction) and the deviation: the sign follows the seed, the factor and the
            // deviation.
            for correction in [4, 6] {
                assert_same_values(
                    &gradient((&ramp, &[3]), (&[0], correction), &[1.0]),
                    &[0.0, -0.0, -0.0],
                );
            }
            assert_same_values(
                &gradient((&ramp, &[3]), (&[0], 4), &[-0.5]),
                &[-0.0, 0.0, 0.0],
            );
            assert_same_values(
                &gradient((&ramp, &[3]), (&[0], 4), &[0.0]),
                &[0.0, -0.0, -0.0],
            );
            // A constant row has no deviation: its forward is NaN, and so is the gradient.
            assert_same_values(&gradient((&[2.0; 3], &[3]), (&[0], 4), &[1.0]), &[NAN; 3]);
            // Every axis listed over a 2 x 2 matrix at correction five is the axis form.
            let matrix = [1.0, 2.0, 3.0, 5.0];
            assert_same_values(
                &gradient((&matrix, &[2, 2]), (&[0, 1], 5), &[1.0]),
                &[0.0, 0.0, -0.0, -0.0],
            );
            // The whole-tensor form is NaN everywhere for a spread tensor.
            assert_same_values(&gradient((&ramp, &[3]), (&[], 4), &[1.0]), &[NAN; 3]);
            assert_same_values(&gradient((&matrix, &[2, 2]), (&[], 5), &[1.0]), &[NAN; 4]);
            // Keepdim over rows: correction three is NaN, four a signed zero.
            let rows = float_tensor(&[1.0, 2.0, 4.0, 5.0, 6.0, 7.0], &[2, 3]);
            for (correction, expected) in [(3, [NAN; 6]), (4, [0.0, 0.0, -0.0, -0.0, 0.0, 0.0])] {
                let input = leaf(&[1.0, 2.0, 4.0, 5.0, 6.0, 7.0], &[2, 3]);
                let output = input.std_dims(&options(&[1], true, correction)).unwrap();
                backward(&output, &[1.0, -1.0]);
                assert_eq!(rows.shape(), input.shape());
                assert_same_values(&input.grad().unwrap().to_vec::<f32>().unwrap(), &expected);
            }
        });
    }
}

#[test]
fn a_constant_row_publishes_positive_zero_and_a_nonconstant_nan_is_nan() {
    for runtime in runtimes() {
        runtime.enter(|| {
            // std == 0 masks the cotangent to +0, whatever the seed.
            for correction in [0, 1] {
                for seed in [1.0, -3.0, 0.0, -0.0, INF, NAN] {
                    assert_same_values(
                        &gradient((&[2.0; 8], &[8]), (&[0], correction), &[seed]),
                        &[0.0; 8],
                    );
                }
            }

            // Native: a NaN or infinite input makes the forward NaN and every gradient NaN.
            for bad in [NAN, INF] {
                assert_same_values(
                    &gradient((&[1.0, bad, 3.0], &[3]), (&[0], 0), &[1.0]),
                    &[NAN; 3],
                );
            }
        });
    }
}

#[test]
fn nonfinite_and_signed_zero_seeds_follow_ieee() {
    for runtime in runtimes() {
        runtime.enter(|| {
            let row = [1.0, 2.0, 4.0];

            // Native observations at correction 1.
            assert_same_values(
                &gradient((&row, &[3]), (&[0], 1), &[INF]),
                &[-INF, -INF, INF],
            );
            assert_same_values(&gradient((&row, &[3]), (&[0], 1), &[NAN]), &[NAN; 3]);
            assert_same_values(
                &gradient((&row, &[3]), (&[0], 1), &[0.0]),
                &[-0.0, -0.0, 0.0],
            );
            assert_same_values(
                &gradient((&row, &[3]), (&[0], 1), &[-0.0]),
                &[0.0, 0.0, -0.0],
            );

            // The same through the definition for a matrix of mixed seeds.
            let values = dyadic(24);
            let seed = [INF, NAN, -INF, -0.0, 1.0e38, 2.0];
            assert_same_values(
                &gradient((&values, &[6, 4]), (&[1], 1), &seed),
                &expected_gradient((&values, &[6, 4]), (&[1], 1), &seed),
            );
        });
    }
}

#[test]
fn the_gradient_is_var_backward_of_the_std_cotangent() {
    for runtime in runtimes() {
        runtime.enter(|| {
            // The control: `std` over `seed` equals `var` over `seed / (2 * std)` bit for bit,
            // for finite and for degrees-of-freedom cases alike.
            let values = dyadic(24);
            for (dims, correction) in [(&[1isize][..], 1usize), (&[0], 0), (&[], 2), (&[1], 5)] {
                // The extents 4 and 6 are not all exact, so take `std` from the engine.
                let deviations = float_tensor(&values, &[6, 4])
                    .std_dims(&options(dims, false, correction))
                    .unwrap()
                    .to_vec::<f32>()
                    .unwrap();
                let seed: Vec<f32> = (0..deviations.len())
                    .map(|index| index as f32 * 0.25 - 0.5)
                    .collect();
                let cotangent: Vec<f32> = seed
                    .iter()
                    .zip(&deviations)
                    .map(|(&seed, &deviation)| {
                        if deviation == 0.0 {
                            0.0
                        } else {
                            seed / (deviation * 2.0)
                        }
                    })
                    .collect();

                let by_std = gradient((&values, &[6, 4]), (dims, correction), &seed);
                let input = leaf(&values, &[6, 4]);
                let variance = input.var_dims(&options(dims, false, correction)).unwrap();
                backward(&variance, &cotangent);

                assert_same_values(&by_std, &input.grad().unwrap().to_vec::<f32>().unwrap());
            }
        });
    }
}
