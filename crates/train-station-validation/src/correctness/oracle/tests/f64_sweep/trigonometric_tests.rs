use super::trigonometric::{boundary_values, enclosure};
use super::{
    candidate_forward, candidate_gradient, gradient_seeds, log_spaced_values, score_forward,
    ulp_bound,
};
use crate::correctness::oracle::tests::test_support::{Threading, isas};

const FAMILIES: [&str; 3] = ["sin_f64", "cos_f64", "tan_f64"];

#[test]
fn direct_trig_sweeps_cover_full_magnitude_and_repair_boundaries_on_every_isa() {
    let mut inputs = log_spaced_values(64);
    inputs.extend(boundary_values());

    for family in FAMILIES {
        let bound = ulp_bound(family).unwrap();
        let mut baseline = None;

        for (isa, runtime) in isas(Threading::CallerOnly) {
            let candidate = candidate_forward(&runtime, family, &inputs);
            let score = score_forward(family, bound, &inputs, &candidate);

            assert_eq!(score.checked, inputs.len());
            assert_eq!(score.failures, 0, "{family} {isa}: {score:?}");
            assert!(score.max_ulp <= bound, "{family} {isa}: {score:?}");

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
fn direct_trig_reference_handles_zero_tiny_values_and_huge_argument_symmetries() {
    for family in FAMILIES {
        for input in [0.0, -0.0, f64::from_bits(1), -f64::from_bits(1)] {
            let expected = if family == "cos_f64" { 1.0 } else { input };

            assert!(
                enclosure(family, input)
                    .iter()
                    .all(|value| value.to_bits() == expected.to_bits())
            );
        }

        assert!(enclosure(family, f64::INFINITY).iter().all(|x| x.is_nan()));
    }

    for input in [1_647_099.0, 1.0e22, 1.0e100, f64::MAX] {
        let sine = enclosure("sin_f64", input)[0];
        let cosine = enclosure("cos_f64", input)[0];

        assert!((sine * sine + cosine * cosine - 1.0).abs() <= 4.0 * f64::EPSILON);

        for family in FAMILIES {
            let positive = enclosure(family, input);
            let negative = enclosure(family, -input);
            let expected = if family == "cos_f64" {
                positive
            } else {
                [-positive[1], -positive[0]]
            };

            assert_eq!(negative, expected);
        }
    }
}

#[test]
fn direct_trig_checker_rejects_ulp_class_zero_sign_and_gradient_faults() {
    for family in FAMILIES {
        let bound = ulp_bound(family).unwrap();
        let reference = enclosure(family, 1.0)[1];
        let faulty = f64::from_bits(reference.to_bits() + u64::from(bound) + 1);

        assert_eq!(score_forward(family, bound, &[1.0], &[faulty]).failures, 1);
        assert_eq!(
            score_forward(family, bound, &[f64::NAN], &[0.0]).failures,
            1
        );
        assert_eq!(
            score_forward(family, bound, &[f64::INFINITY], &[1.0]).failures,
            1
        );

        if family != "cos_f64" {
            assert_eq!(score_forward(family, bound, &[-0.0], &[0.0]).failures, 1);
        }

        let range = gradient_range(family, 1.0, -0.75);

        assert!(!gradient_matches(range[1] + 1.0, range));
        assert!(!gradient_matches(f64::NAN, range));
    }
}

fn widened(family: &str, input: f64) -> [f64; 2] {
    let mut endpoints = enclosure(family, input);

    for _ in 0..ulp_bound(family).unwrap() {
        endpoints[0] = endpoints[0].next_down();
        endpoints[1] = endpoints[1].next_up();
    }

    endpoints
}

/// The input-saved sin/cos formulas and output-saved tan formula, retaining each
/// IEEE rounding. Forward uncertainty includes both the oracle and candidate bound.
fn gradient_range(family: &str, input: f64, seed: f64) -> [f64; 2] {
    let forward_family = match family {
        "sin_f64" => "cos_f64",
        "cos_f64" => "sin_f64",
        _ => "tan_f64",
    };
    let endpoints = widened(forward_family, input);
    let derivative = |value: f64| match family {
        "sin_f64" => seed * value,
        "cos_f64" => seed * -value,
        _ => seed * (1.0 + value * value),
    };

    if !input.is_finite() {
        return [f64::NAN; 2];
    }
    if input == 0.0 {
        return [derivative(if forward_family == "cos_f64" {
            1.0
        } else {
            input
        }); 2];
    }

    let first = derivative(endpoints[0]);
    let second = derivative(endpoints[1]);
    let mut range = [first.min(second), first.max(second)];

    if family == "tan_f64" && endpoints[0] <= 0.0 && endpoints[1] >= 0.0 {
        range[0] = range[0].min(seed);
        range[1] = range[1].max(seed);
    }

    range
}

fn gradient_matches(candidate: f64, range: [f64; 2]) -> bool {
    if range[0].is_nan() {
        return candidate.is_nan();
    }
    if range[0] == 0.0 && range[1] == 0.0 {
        return candidate.to_bits() == range[0].to_bits();
    }

    candidate >= range[0] && candidate <= range[1]
}

#[test]
fn direct_trig_seeded_vjps_match_independent_enclosures_through_huge_inputs() {
    let mut inputs = log_spaced_values(4);
    inputs.extend(boundary_values());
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
                    "{family} {isa} x={:e} seed={:e} gradient={gradient:e} range={range:?}",
                    inputs[index],
                    seeds[index],
                );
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
