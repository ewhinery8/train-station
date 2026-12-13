//! Branch cuts, Annex G values and endpoint scaling of the inverse component algorithms.

macro_rules! inverse_tests {
    ($module:ident, $real:ident, $acos_from_asin:literal) => {
        mod $module {
            use crate::dtype::complex_functions::$module as functions;

            fn assert_component(actual: $real, expected: $real) {
                if expected.is_nan() {
                    assert!(actual.is_nan(), "{actual:?} should be NaN");
                } else {
                    assert_eq!(
                        actual.to_bits(),
                        expected.to_bits(),
                        "{actual:?} != {expected:?}"
                    );
                }
            }

            fn assert_pair(actual: ($real, $real), expected: ($real, $real)) {
                assert_component(actual.0, expected.0);
                assert_component(actual.1, expected.1);
            }

            #[test]
            fn inverse_annex_g_table_preserves_classification_and_cut_side() {
                let infinity = $real::INFINITY;
                let nan = $real::NAN;
                let half_pi = core::f64::consts::FRAC_PI_2 as $real;
                let quarter_pi = core::f64::consts::FRAC_PI_4 as $real;
                let pi = core::f64::consts::PI as $real;
                let values = [0.0, -0.0, infinity, -infinity, nan];
                // Rows are real components, columns imaginary components. These are the
                // Annex G tables, with the preexisting optional infinity signs retained.
                let asinh = [
                    [
                        (0.0, 0.0),
                        (0.0, -0.0),
                        (infinity, half_pi),
                        (infinity, -half_pi),
                        (nan, nan),
                    ],
                    [
                        (-0.0, 0.0),
                        (-0.0, -0.0),
                        (-infinity, half_pi),
                        (-infinity, -half_pi),
                        (nan, nan),
                    ],
                    [
                        (infinity, 0.0),
                        (infinity, -0.0),
                        (infinity, quarter_pi),
                        (infinity, -quarter_pi),
                        (infinity, nan),
                    ],
                    [
                        (-infinity, 0.0),
                        (-infinity, -0.0),
                        (-infinity, quarter_pi),
                        (-infinity, -quarter_pi),
                        (-infinity, nan),
                    ],
                    [
                        (nan, 0.0),
                        (nan, -0.0),
                        (infinity, nan),
                        (infinity, nan),
                        (nan, nan),
                    ],
                ];
                let acos = [
                    [
                        (half_pi, -0.0),
                        (half_pi, 0.0),
                        (half_pi, -infinity),
                        (half_pi, infinity),
                        (half_pi, nan),
                    ],
                    [
                        (half_pi, -0.0),
                        (half_pi, 0.0),
                        (half_pi, -infinity),
                        (half_pi, infinity),
                        (half_pi, nan),
                    ],
                    [
                        (0.0, -infinity),
                        (0.0, infinity),
                        (quarter_pi, -infinity),
                        (quarter_pi, infinity),
                        (nan, -infinity),
                    ],
                    [
                        (pi, -infinity),
                        (pi, infinity),
                        (3.0 * quarter_pi, -infinity),
                        (3.0 * quarter_pi, infinity),
                        (nan, -infinity),
                    ],
                    [
                        (nan, nan),
                        (nan, nan),
                        (nan, -infinity),
                        (nan, infinity),
                        (nan, nan),
                    ],
                ];
                let atanh = [
                    [
                        (0.0, 0.0),
                        (0.0, -0.0),
                        (0.0, half_pi),
                        (0.0, -half_pi),
                        (0.0, nan),
                    ],
                    [
                        (-0.0, 0.0),
                        (-0.0, -0.0),
                        (-0.0, half_pi),
                        (-0.0, -half_pi),
                        (-0.0, nan),
                    ],
                    [
                        (0.0, half_pi),
                        (0.0, -half_pi),
                        (0.0, half_pi),
                        (0.0, -half_pi),
                        (0.0, nan),
                    ],
                    [
                        (-0.0, half_pi),
                        (-0.0, -half_pi),
                        (-0.0, half_pi),
                        (-0.0, -half_pi),
                        (-0.0, nan),
                    ],
                    [
                        (nan, nan),
                        (nan, nan),
                        (0.0, half_pi),
                        (0.0, -half_pi),
                        (nan, nan),
                    ],
                ];

                for (row, &real) in values.iter().enumerate() {
                    for (column, &imaginary) in values.iter().enumerate() {
                        assert_pair(functions::asinh(real, imaginary), asinh[row][column]);
                        let reversed = asinh[column][row];
                        assert_pair(functions::asin(real, imaginary), (reversed.1, reversed.0));
                        assert_pair(functions::atanh(real, imaginary), atanh[row][column]);
                        let reversed = atanh[column][row];
                        assert_pair(functions::atan(real, imaginary), (reversed.1, reversed.0));

                        let expected_acos = if $acos_from_asin {
                            let reversed = asinh[column][row];
                            (half_pi - reversed.1, 0.0 - reversed.0)
                        } else {
                            acos[row][column]
                        };
                        assert_pair(functions::acos(real, imaginary), expected_acos);

                        let (angle, magnitude) = acos[row][column];
                        let expected_acosh = if angle.is_nan() {
                            (magnitude.abs(), nan)
                        } else {
                            (magnitude.abs(), angle.copysign(imaginary))
                        };
                        assert_pair(functions::acosh(real, imaginary), expected_acosh);
                    }
                }

                // The LibTorch fixture keeps this angle even when the imaginary input
                // is NaN; its sign remains the side of the cut for a negative NaN.
                for real in [0.0, -0.0] {
                    assert_pair(functions::acosh(real, -nan), (nan, -half_pi));
                }
            }

            #[test]
            fn inverse_branch_points_keep_subnormal_perturbations() {
                let perturbation = $real::from_bits(1);
                let root = perturbation.sqrt();
                let half_pi = core::f64::consts::FRAC_PI_2 as $real;

                for sign in [-1.0, 1.0] {
                    let (real, imaginary) = functions::asin(1.0, sign * perturbation);
                    assert_component(real, half_pi);
                    assert_component(imaginary, sign * root);

                    let (real, imaginary) = functions::asinh(sign * perturbation, 1.0);
                    assert_component(real, sign * root);
                    assert_component(imaginary, half_pi);

                    if !$acos_from_asin {
                        let (real, imaginary) = functions::acos(1.0, sign * perturbation);
                        assert_component(real, root);
                        assert_component(imaginary, -sign * root);
                    }

                    let (real, imaginary) = functions::atanh(1.0, sign * perturbation);
                    assert!(real.is_finite() && real > 1.0);
                    assert_component(imaginary, sign * (core::f64::consts::FRAC_PI_4 as $real));
                }
            }

            #[test]
            fn inverse_finite_identities_and_extreme_reciprocals_are_bounded() {
                let expected_real = (5.0 as $real).ln() / 4.0;
                let expected_imaginary = (2.0 as $real).atan() / 2.0;
                let actual = functions::atanh(0.5, 0.5);
                assert!((actual.0 - expected_real).abs() <= 2.0 * $real::EPSILON * expected_real);
                assert!(
                    (actual.1 - expected_imaginary).abs()
                        <= 2.0 * $real::EPSILON * expected_imaginary
                );

                for sign in [-1.0, 1.0] {
                    let (real, imaginary) = functions::atanh(sign * $real::MAX, $real::MAX);
                    assert!(real.is_finite() && real != 0.0);
                    assert_eq!(real.is_sign_negative(), sign < 0.0);
                    assert_component(imaginary, core::f64::consts::FRAC_PI_2 as $real);
                }

                // Odd analytic functions round to their input when both components are tiny.
                let tiny = $real::from_bits(1);
                for function in [
                    functions::asin,
                    functions::asinh,
                    functions::atan,
                    functions::atanh,
                ] {
                    assert_pair(function(tiny, -tiny), (tiny, -tiny));
                }
            }
        }
    };
}

inverse_tests!(single, f32, false);
inverse_tests!(double, f64, true);
