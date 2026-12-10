use super::hyperbolic::{boundary_values, enclosure, gradient_enclosure};
use super::{
    candidate_forward, candidate_gradient, correctly_rounded_root, gradient_seeds,
    log_spaced_values, score_forward, score_rounded, ulp_bound,
};
use crate::correctness::oracle::tests::test_support::{Threading, isas};

const FAMILIES: [&str; 6] = [
    "sinh_f64",
    "cosh_f64",
    "tanh_f64",
    "asinh_f64",
    "acosh_f64",
    "atanh_f64",
];

fn inputs(per_binade: u64) -> Vec<f64> {
    let mut values = log_spaced_values(per_binade);
    values.extend(boundary_values());

    values
}

#[test]
fn hyperbolic_sweeps_cover_cancellation_overflow_and_domain_edges_on_every_isa() {
    let inputs = inputs(64);

    for family in FAMILIES {
        let bound = ulp_bound(family).expect("hyperbolic F64 bound is registered");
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
fn hyperbolic_reference_preserves_signed_limits_poles_and_overflow_classes() {
    for input in [0.0, -0.0, f64::from_bits(1), -f64::from_bits(1)] {
        for family in ["sinh_f64", "tanh_f64", "asinh_f64", "atanh_f64"] {
            assert!(
                enclosure(family, input)
                    .iter()
                    .all(|value| value.to_bits() == input.to_bits())
            );
        }

        assert_eq!(enclosure("cosh_f64", input), [1.0; 2]);
    }

    assert_eq!(enclosure("acosh_f64", 1.0), [0.0; 2]);

    for input in [1.0, -1.0] {
        assert_eq!(
            enclosure("atanh_f64", input),
            [f64::INFINITY.copysign(input); 2]
        );
        assert!(
            enclosure("atanh_f64", input * 1.0f64.next_up())
                .iter()
                .all(|x| x.is_nan())
        );
    }

    for input in [f64::INFINITY, f64::NEG_INFINITY] {
        assert_eq!(enclosure("sinh_f64", input), [input; 2]);
        assert_eq!(enclosure("cosh_f64", input), [f64::INFINITY; 2]);
        assert_eq!(enclosure("tanh_f64", input), [1.0f64.copysign(input); 2]);
        assert_eq!(enclosure("asinh_f64", input), [input; 2]);
    }

    for family in FAMILIES {
        assert!(enclosure(family, f64::NAN).iter().all(|x| x.is_nan()));
    }

    // Adjacent inputs straddle sinh/cosh's overflow threshold.
    let overflow = 710.475_860_073_943_9f64;
    for family in ["sinh_f64", "cosh_f64"] {
        assert!(enclosure(family, overflow).iter().all(|x| x.is_finite()));
        assert_eq!(enclosure(family, overflow.next_up()), [f64::INFINITY; 2]);
    }

    assert!(
        enclosure("acosh_f64", 1.0f64.next_down())
            .iter()
            .all(|x| x.is_nan())
    );
    assert!(
        enclosure("acosh_f64", 1.0f64.next_up())
            .iter()
            .all(|x| *x > 0.0)
    );
}

fn smooth(family: &str, input: f64) -> bool {
    if !input.is_finite() || input.abs() < 2.0f64.powi(-500) {
        return false;
    }

    match family {
        "sinh_f64" | "cosh_f64" | "tanh_f64" => input.abs() <= 350.0,
        "asinh_f64" => input.abs() <= 1.0e100,
        "acosh_f64" => input > 1.0 && input <= 1.0e100,
        "atanh_f64" => input.abs() < 1.0,
        _ => false,
    }
}

#[test]
fn hyperbolic_seeded_vjps_follow_independent_derivatives_on_every_isa() {
    let values = inputs(4);

    for family in FAMILIES {
        let inputs: Vec<_> = values
            .iter()
            .copied()
            .filter(|&input| smooth(family, input))
            .collect();
        let seeds = gradient_seeds(inputs.len());
        let mut baseline = None;

        assert!(inputs.len() > 1000, "{family} gradient coverage");

        for (isa, runtime) in isas(Threading::CallerOnly) {
            let candidate = candidate_gradient(&runtime, family, &inputs, &seeds);

            for ((&input, &seed), &actual) in inputs.iter().zip(&seeds).zip(&candidate) {
                // The forward approximation, root/division staging and seed product
                // each round. Eight ULP covers their combined rounding allowance.
                for endpoint in gradient_enclosure(family, input, seed) {
                    assert!(
                        score_rounded(actual, endpoint, 8).0,
                        "{family} {isa} x={input:e} seed={seed:e} actual={actual:e} endpoint={endpoint:e}"
                    );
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

/// Preserved IEEE branches, independently rounded roots, including out-of-domain
/// inputs whose forward is NaN but whose saved-input derivative is still defined.
fn inverse_gradient(family: &str, input: f64, seed: f64) -> f64 {
    let radicand = match family {
        "asinh_f64" => 1.0 + input * input,
        "acosh_f64" => (input.abs() - 1.0) * (input.abs() + 1.0),
        _ => return seed / ((1.0 - input) * (1.0 + input)),
    };

    if radicand == f64::INFINITY {
        return seed / input.abs();
    }

    let root = if radicand.is_nan() || radicand < 0.0 {
        f64::NAN
    } else if radicand == 0.0 {
        radicand
    } else {
        correctly_rounded_root(radicand)
    };

    seed / root
}

#[test]
fn inverse_hyperbolic_vjps_preserve_ieee_poles_and_overflow_safe_quotients() {
    let inputs = inputs(4);
    let seeds = gradient_seeds(inputs.len());

    for family in ["asinh_f64", "acosh_f64", "atanh_f64"] {
        for (isa, runtime) in isas(Threading::CallerOnly) {
            let candidate = candidate_gradient(&runtime, family, &inputs, &seeds);

            for ((&input, &seed), &actual) in inputs.iter().zip(&seeds).zip(&candidate) {
                let reference = inverse_gradient(family, input, seed);

                assert!(
                    score_rounded(actual, reference, 0).0,
                    "{family} {isa} x={input:e} seed={seed:e} actual={actual:e} reference={reference:e}"
                );
            }
        }
    }
}

#[test]
fn hyperbolic_checker_rejects_ulp_class_zero_sign_and_seeded_gradient_faults() {
    for family in FAMILIES {
        let bound = ulp_bound(family).unwrap();
        let input = if family == "acosh_f64" { 1.5 } else { 0.5 };
        let reference = enclosure(family, input)[1];
        let faulty = f64::from_bits(reference.to_bits() + u64::from(bound) + 1);

        assert_eq!(
            score_forward(family, bound, &[input], &[faulty]).failures,
            1
        );
        assert_eq!(
            score_forward(family, bound, &[f64::NAN], &[0.0]).failures,
            1
        );

        for endpoint in gradient_enclosure(family, input, -0.75) {
            assert!(!score_rounded(endpoint + 1.0, endpoint, 8).0);
            assert!(!score_rounded(-endpoint, endpoint, 8).0);
        }

        if family != "cosh_f64" {
            let input = if family == "acosh_f64" { 1.0 } else { -0.0 };
            let faulty = if family == "acosh_f64" { -0.0 } else { 0.0 };

            assert_eq!(
                score_forward(family, bound, &[input], &[faulty]).failures,
                1
            );
        }
    }
}
