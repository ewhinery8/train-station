use super::inverse_trigonometric::{boundary_values, enclosure, gradient_enclosure};
use super::{
    candidate_forward, candidate_gradient, correctly_rounded_root, gradient_seeds,
    log_spaced_values, score_forward, score_rounded, ulp_bound,
};
use crate::correctness::oracle::tests::test_support::{Threading, isas};

const FAMILIES: [&str; 3] = ["asin_f64", "acos_f64", "atan_f64"];

fn inputs(per_binade: u64) -> Vec<f64> {
    let mut values = log_spaced_values(per_binade);
    values.extend(boundary_values());

    values
}

#[test]
fn inverse_trig_sweeps_cover_endpoints_transitions_and_extremes_on_every_isa() {
    let inputs = inputs(64);

    for family in FAMILIES {
        let bound = ulp_bound(family).unwrap();
        let mut baseline = None;

        for (isa, runtime) in isas(Threading::CallerOnly) {
            let candidate = candidate_forward(&runtime, family, &inputs);
            let score = score_forward(family, bound, &inputs, &candidate);

            assert_eq!(score.checked, inputs.len());
            assert_eq!(score.failures, 0, "{family} {isa}: {score:?}");
            assert_eq!(score.max_ulp, bound, "{family} {isa}: {score:?}");

            let bits: Vec<_> = candidate.iter().map(|value| value.to_bits()).collect();

            if let Some(expected) = &baseline {
                assert_eq!(&bits, expected, "{family} {isa}");
            } else {
                baseline = Some(bits);
            }
        }
    }
}

#[test]
fn inverse_trig_reference_handles_exact_limits_and_endpoint_cancellation() {
    for input in [0.0, -0.0, f64::from_bits(1), -f64::from_bits(1)] {
        for family in ["asin_f64", "atan_f64"] {
            assert!(
                enclosure(family, input)
                    .iter()
                    .all(|value| value.to_bits() == input.to_bits())
            );
        }

        assert_eq!(
            enclosure("acos_f64", input),
            [std::f64::consts::FRAC_PI_2; 2]
        );
    }

    for input in [1.0, -1.0, f64::INFINITY, f64::NEG_INFINITY] {
        let half_pi = std::f64::consts::FRAC_PI_2;

        if input.is_finite() {
            assert_eq!(enclosure("asin_f64", input), [half_pi.copysign(input); 2]);
            assert_eq!(
                enclosure("acos_f64", input),
                [if input > 0.0 {
                    0.0
                } else {
                    std::f64::consts::PI
                }; 2]
            );
        } else {
            assert_eq!(enclosure("atan_f64", input), [half_pi.copysign(input); 2]);
        }
    }

    // acos(1-2^-53) = 2^-26 + O(2^-81), strictly below its first rounding midpoint.
    assert_eq!(
        enclosure("acos_f64", 1.0f64.next_down()),
        [2.0f64.powi(-26); 2]
    );
    assert_eq!(enclosure("atan_f64", 1.0), [std::f64::consts::FRAC_PI_4; 2]);

    for family in FAMILIES {
        assert!(enclosure(family, f64::NAN).iter().all(|x| x.is_nan()));

        if family != "atan_f64" {
            assert!(
                enclosure(family, 1.0f64.next_up())
                    .iter()
                    .all(|x| x.is_nan())
            );
        }
    }
}

/// The preserved saved-input IEEE formulas; the root is independently rounded
/// by integer arithmetic. ATen instead stages -x*x+1, rsqrt and multiplication
/// for asin/acos, and lets x*x overflow for atan. Those parity verdicts are separate.
fn ieee_gradient(family: &str, input: f64, seed: f64) -> f64 {
    if family == "atan_f64" {
        let square = input * input;

        return if square == f64::INFINITY {
            (seed / input.abs()) / input.abs()
        } else {
            seed / (1.0 + square)
        };
    }

    let radicand = (1.0 - input) * (1.0 + input);
    let root = if radicand > 0.0 && radicand.is_finite() {
        correctly_rounded_root(radicand)
    } else if radicand < 0.0 || radicand.is_nan() {
        f64::NAN
    } else {
        radicand
    };

    (if family == "acos_f64" { -seed } else { seed }) / root
}

#[test]
fn inverse_trig_seeded_vjps_preserve_ieee_extremes_and_mathematical_accuracy() {
    let inputs = inputs(4);
    let seeds = gradient_seeds(inputs.len());

    for family in FAMILIES {
        let mut baseline = None;

        for (isa, runtime) in isas(Threading::CallerOnly) {
            let candidate = candidate_gradient(&runtime, family, &inputs, &seeds);

            for (index, (&input, &seed)) in inputs.iter().zip(&seeds).enumerate() {
                let reference = ieee_gradient(family, input, seed);
                let actual = candidate[index];

                assert!(
                    score_rounded(actual, reference, 0).0,
                    "{family} {isa} x={input:e} seed={seed:e} actual={actual:e} reference={reference:e}"
                );

                if input.is_finite()
                    && input.abs() <= 1.0e100
                    && (family == "atan_f64" || input.abs() < 1.0)
                {
                    // Stable factors have <=3u relative error, root and quotient
                    // add <=2u. Eight ULP conservatively covers that IEEE staging.
                    for endpoint in gradient_enclosure(family, input, seed) {
                        assert!(
                            score_rounded(actual, endpoint, 8).0,
                            "{family} {isa} mathematical VJP x={input:e} seed={seed:e} actual={actual:e} endpoint={endpoint:e}"
                        );
                    }
                }
            }

            let bits: Vec<_> = candidate.iter().map(|value| value.to_bits()).collect();

            if let Some(expected) = &baseline {
                assert_eq!(&bits, expected, "{family} {isa}");
            } else {
                baseline = Some(bits);
            }
        }
    }
}

#[test]
fn inverse_trig_checker_rejects_ulp_class_zero_sign_and_seeded_gradient_faults() {
    for family in FAMILIES {
        let bound = ulp_bound(family).unwrap();
        let reference = enclosure(family, 0.5)[1];
        let faulty = f64::from_bits(reference.to_bits() + u64::from(bound) + 1);

        assert_eq!(score_forward(family, bound, &[0.5], &[faulty]).failures, 1);
        assert_eq!(
            score_forward(family, bound, &[f64::NAN], &[0.0]).failures,
            1
        );
        assert_eq!(
            score_forward(
                family,
                bound,
                &[if family == "acos_f64" { 1.0 } else { -0.0 }],
                &[if family == "acos_f64" { -0.0 } else { 0.0 }],
            )
            .failures,
            1
        );

        let gradient = ieee_gradient(family, 0.5, -0.75);

        assert!(!score_rounded(gradient.next_up(), gradient, 0).0);
        assert!(!score_rounded(-gradient, gradient, 0).0);

        for endpoint in gradient_enclosure(family, 0.5, -0.75) {
            assert!(!score_rounded(gradient + 1.0, endpoint, 8).0);
        }
    }
}
