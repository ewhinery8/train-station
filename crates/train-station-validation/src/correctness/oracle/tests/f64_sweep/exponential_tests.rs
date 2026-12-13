use super::exponential::{boundary_values, enclosure};
use super::{
    candidate_forward, candidate_gradient, gradient_seeds, log_spaced_values, score_enclosure,
    score_forward, ulp_bound,
};
use crate::correctness::oracle::tests::test_support::{Threading, isas};

const FAMILIES: [&str; 3] = ["exp_f64", "exp2_f64", "expm1_f64"];

fn inputs() -> Vec<f64> {
    let mut inputs = log_spaced_values(64);
    inputs.extend(boundary_values());

    inputs
}

#[test]
fn exponential_sweeps_satisfy_their_enclosures_on_every_isa() {
    let inputs = inputs();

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
fn exponential_reference_covers_exact_values_subnormal_ties_and_cancellation() {
    for exponent in [-1075, -1074, -1023, -1022, -1, 0, 1, 1023, 1024] {
        let expected = if exponent == -1075 {
            0.0
        } else if exponent == 1024 {
            f64::INFINITY
        } else if exponent < -1022 {
            f64::from_bits(1 << (exponent + 1074))
        } else {
            f64::from_bits(((exponent + 1023) as u64) << 52)
        };

        assert_eq!(enclosure("exp2_f64", f64::from(exponent)), [expected; 2]);
    }

    for input in [0.0, -0.0, f64::from_bits(1), -f64::from_bits(1)] {
        for family in FAMILIES {
            let expected = if family == "expm1_f64" { input } else { 1.0 };

            assert!(
                enclosure(family, input)
                    .iter()
                    .all(|value| value.to_bits() == expected.to_bits())
            );
        }
    }

    assert_eq!(enclosure("expm1_f64", -38.0), [-1.0; 2]);
    assert_eq!(enclosure("exp_f64", 0.0), [1.0; 2]);
}

#[test]
fn exponential_checker_rejects_ulp_class_zero_sign_and_uncertain_rounding_faults() {
    let runtime = isas(Threading::CallerOnly).swap_remove(0).1;

    for family in FAMILIES {
        let bound = ulp_bound(family).unwrap();
        // Exact nonzero values exercise the ULP limit independently of zero classification.
        let (input, exact) = if family == "expm1_f64" {
            (-38.0, -1.0f64)
        } else {
            (0.0, 1.0f64)
        };

        let faulty = f64::from_bits(exact.to_bits() + u64::from(bound) + 1);

        assert_eq!(
            score_forward(family, bound, &[input], &[faulty]).failures,
            1
        );
        assert_eq!(
            score_forward(family, bound, &[f64::NAN], &[0.0]).failures,
            1
        );
        assert_eq!(
            score_forward(family, bound, &[f64::INFINITY], &[1.0]).failures,
            1
        );

        let zero_input = if family == "expm1_f64" { -0.0 } else { -2000.0 };
        let zero = candidate_forward(&runtime, family, &[zero_input])[0];

        assert_eq!(
            score_forward(family, bound, &[zero_input], &[-zero]).failures,
            1
        );
    }

    // An enclosure straddling a midpoint cannot certify either endpoint at bound zero.
    let lower = 1.0;
    let upper = f64::from_bits(1.0f64.to_bits() + 1);

    assert!(!score_enclosure(lower, [lower, upper], 0).0);
    assert!(!score_enclosure(upper, [lower, upper], 0).0);
    assert!(score_enclosure(lower, [lower, upper], 1).0);
    assert!(!score_enclosure(lower.next_down(), [lower, upper], 1).0);
}

/// A forward enclosure expanded by the declared forward ULP limit, then pulled through
/// the exact IEEE saved-output formula. This is independent of host transcendental math.
/// expm1's cancellation is measured in units of the saved output, not relative to exp(x).
fn gradient_range(family: &str, input: f64, seed: f64) -> [f64; 2] {
    let endpoints = enclosure(family, input);
    let bound = ulp_bound(family).unwrap();
    let down = |mut value: f64| {
        for _ in 0..bound {
            value = value.next_down();
        }
        value
    };
    let up = |mut value: f64| {
        for _ in 0..bound {
            value = value.next_up();
        }
        value
    };
    let derivative = |value: f64| match family {
        "exp2_f64" => (seed * value) * std::f64::consts::LN_2,
        "expm1_f64" => seed * (value + 1.0),
        _ => seed * value,
    };

    let first = derivative(down(endpoints[0]));
    let second = derivative(up(endpoints[1]));

    [first.min(second), first.max(second)]
}

fn gradient_matches(gradient: f64, range: [f64; 2]) -> bool {
    gradient >= range[0] && gradient <= range[1]
}

#[test]
fn exponential_seeded_gradients_obey_the_independent_saved_output_enclosures() {
    let mut inputs: Vec<_> = log_spaced_values(4)
        .into_iter()
        .filter(|value| (-32.0..32.0).contains(value))
        .collect();
    inputs.extend([-37.5, -37.0, -36.0, -1.0, -0.0, 0.0, 1.0, 30.0]);
    let seeds = gradient_seeds(inputs.len());

    for family in FAMILIES {
        let ranges: Vec<_> = inputs
            .iter()
            .zip(&seeds)
            .map(|(&input, &seed)| gradient_range(family, input, seed))
            .collect();
        let mut baseline = None;

        for (isa, runtime) in isas(Threading::CallerOnly) {
            let candidate = candidate_gradient(&runtime, family, &inputs, &seeds);

            for (index, (&gradient, range)) in candidate.iter().zip(&ranges).enumerate() {
                assert!(
                    gradient_matches(gradient, *range),
                    "{family} {isa} x={} seed={} gradient={gradient:e} range={range:?}",
                    inputs[index],
                    seeds[index]
                );
            }

            let bits: Vec<_> = candidate.iter().map(|value| value.to_bits()).collect();

            if let Some(expected) = &baseline {
                assert_eq!(&bits, expected, "{family} {isa}");
            } else {
                baseline = Some(bits);
            }
        }

        let ordinary = inputs.iter().position(|input| *input == 1.0).unwrap();
        let faulty = ranges[ordinary][1] + 1.0;

        assert!(!gradient_matches(faulty, ranges[ordinary]));
    }
}
