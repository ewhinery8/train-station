use super::logarithm::{boundary_values, enclosure};
use super::{
    candidate_forward, candidate_gradient, gradient_seeds, log_spaced_values, score_forward,
    score_rounded, ulp_bound,
};
use crate::correctness::oracle::tests::test_support::{Threading, isas};

const FAMILIES: [&str; 4] = ["log_f64", "log2_f64", "log10_f64", "log1p_f64"];

fn inputs(per_binade: u64) -> Vec<f64> {
    let mut inputs = log_spaced_values(per_binade);
    inputs.extend(boundary_values());

    inputs
}

#[test]
fn logarithm_sweeps_satisfy_their_enclosures_on_every_isa() {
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
fn logarithm_reference_covers_exact_values_constants_and_cancellation() {
    for exponent in -1074..=1023 {
        let value = if exponent < -1022 {
            f64::from_bits(1 << (exponent + 1074))
        } else {
            f64::from_bits(((exponent + 1023) as u64) << 52)
        };

        assert_eq!(enclosure("log2_f64", value), [f64::from(exponent); 2]);
    }

    for (family, input, exact) in [
        ("log_f64", 1.0, 0.0),
        ("log2_f64", 1.0, 0.0),
        ("log10_f64", 1.0, 0.0),
        ("log10_f64", 10.0, 1.0),
        ("log_f64", 2.0, std::f64::consts::LN_2),
        ("log_f64", 10.0, std::f64::consts::LN_10),
        ("log1p_f64", 1.0, std::f64::consts::LN_2),
    ] {
        assert_eq!(enclosure(family, input), [exact; 2], "{family}");
    }

    for input in [0.0, -0.0, f64::from_bits(1), -f64::from_bits(1)] {
        assert!(
            enclosure("log1p_f64", input)
                .iter()
                .all(|value| value.to_bits() == input.to_bits())
        );
    }

    // Binary64 roundings of ln(1+2^-52) and ln(1-2^-53), from the alternating series.
    assert_eq!(
        enclosure("log_f64", 1.0f64.next_up()),
        [f64::EPSILON.next_down(); 2]
    );
    assert_eq!(
        enclosure("log_f64", 1.0f64.next_down()),
        [-f64::EPSILON / 2.0; 2]
    );
}

#[test]
fn logarithm_checker_rejects_ulp_class_and_zero_sign_faults() {
    for family in FAMILIES {
        let bound = ulp_bound(family).unwrap();
        let input = if family == "log1p_f64" { 1.0 } else { 2.0 };
        let reference = enclosure(family, input)[1];
        let faulty = f64::from_bits(reference.to_bits() + u64::from(bound) + 1);

        assert_eq!(
            score_forward(family, bound, &[input], &[faulty]).failures,
            1
        );

        for (input, faulty) in [
            (f64::NAN, 0.0),
            (f64::INFINITY, 1.0),
            (-2.0, f64::NEG_INFINITY),
            (if family == "log1p_f64" { -1.0 } else { 0.0 }, 0.0),
            (
                if family == "log1p_f64" { -0.0 } else { 1.0 },
                if family == "log1p_f64" { 0.0 } else { -0.0 },
            ),
        ] {
            assert_eq!(
                score_forward(family, bound, &[input], &[faulty]).failures,
                1
            );
        }
    }
}

/// Independent IEEE arithmetic oracle: the input is saved, so no approximate forward
/// value enters the derivative. Constants are checked against the independent series above;
/// the staged multiplication/addition and quotient each round to binary64, as ATen does.
fn gradient(family: &str, input: f64, seed: f64) -> f64 {
    let divisor = match family {
        "log2_f64" => input * enclosure("log_f64", 2.0)[0],
        "log10_f64" => input * enclosure("log_f64", 10.0)[0],
        "log1p_f64" => input + 1.0,
        _ => input,
    };

    seed / divisor
}

#[test]
fn logarithm_seeded_gradients_match_independent_ieee_arithmetic_on_every_isa() {
    let inputs = inputs(4);
    let seeds = gradient_seeds(inputs.len());

    for family in FAMILIES {
        let references: Vec<_> = inputs
            .iter()
            .zip(&seeds)
            .map(|(&input, &seed)| gradient(family, input, seed))
            .collect();
        let mut baseline = None;

        for (isa, runtime) in isas(Threading::CallerOnly) {
            let candidate = candidate_gradient(&runtime, family, &inputs, &seeds);

            for (index, (&actual, &expected)) in candidate.iter().zip(&references).enumerate() {
                assert!(
                    score_rounded(actual, expected, 0).0,
                    "{family} {isa} x={} seed={} actual={actual:e} expected={expected:e}",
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

        let expected = gradient(family, 2.0, 0.75);

        assert!(!score_rounded(expected.next_up(), expected, 0).0);
        assert!(!score_rounded(0.0, f64::INFINITY, 0).0);
        assert!(!score_rounded(-0.0, 0.0, 0).0);
    }
}
