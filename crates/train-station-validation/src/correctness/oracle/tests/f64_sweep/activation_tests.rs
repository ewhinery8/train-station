use super::activations::{
    boundary_values, enclosure, gradient_target, silu_tail_gradient_enclosure,
};
use super::{
    candidate_forward, candidate_gradient, gradient_seeds, log_spaced_values, score_forward,
    score_rounded, ulp_bound,
};
use crate::correctness::oracle::f64_score::score_targets;
use crate::correctness::oracle::tests::test_support::{Threading, isas};
use crate::correctness::oracle::types::OracleStatus;

const FAMILIES: [&str; 6] = [
    "erf_f64",
    "erfc_f64",
    "sigmoid_f64",
    "silu_f64",
    "relu_f64",
    "leaky_relu_f64",
];

fn inputs() -> Vec<f64> {
    let mut values = log_spaced_values(64);
    values.extend(boundary_values());

    values
}

#[test]
#[allow(clippy::print_stderr)]
fn activation_sweeps_cover_binades_interval_boundaries_and_subnormal_tails() {
    let inputs = inputs();

    for family in FAMILIES {
        let bound = ulp_bound(family).expect("activation F64 bound is registered");
        let mut baseline = None;

        for (isa, runtime) in isas(Threading::CallerOnly) {
            let candidate = candidate_forward(&runtime, family, &inputs);
            let score = score_forward(family, bound, &inputs, &candidate);

            eprintln!("{family} {isa}: {score:?}");
            assert_eq!(score.checked, inputs.len());
            assert_eq!(score.failures, 0, "{family} {isa}: {score:?}");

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
fn activation_seeded_vjps_follow_independent_series_on_every_isa() {
    let values: Vec<_> = inputs()
        .into_iter()
        .filter(|value| value.is_finite() && (2.0f64.powi(-500)..=20.0).contains(&value.abs()))
        .collect();
    let seeds = gradient_seeds(values.len());

    assert!(values.len() > 2000);
    for family in FAMILIES {
        let targets: Vec<_> = values
            .iter()
            .zip(&seeds)
            .map(|(&input, &seed)| gradient_target(family, input, seed))
            .collect();
        let mut baseline = None;

        for (isa, runtime) in isas(Threading::CallerOnly) {
            let candidate = candidate_gradient(&runtime, family, &values, &seeds);
            let bytes: Vec<_> = candidate
                .iter()
                .flat_map(|value| value.to_le_bytes())
                .collect();
            let score = score_targets(&targets, &bytes, false);

            assert_eq!(
                score.status,
                OracleStatus::Pass,
                "{family} {isa}: {score:?}"
            );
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
fn activation_reference_and_checker_preserve_classes_and_reject_faults() {
    assert_eq!(
        enclosure("erf_f64", -0.0).map(f64::to_bits),
        [(-0.0f64).to_bits(); 2]
    );
    assert_eq!(enclosure("erfc_f64", f64::INFINITY), [0.0; 2]);
    assert_eq!(enclosure("erfc_f64", f64::NEG_INFINITY), [2.0; 2]);
    assert_eq!(enclosure("sigmoid_f64", 0.0), [0.5; 2]);
    assert!(
        enclosure("silu_f64", -746.0)
            .iter()
            .all(|value| *value < 0.0)
    );

    for family in FAMILIES {
        let bound = ulp_bound(family).unwrap();
        let input = 0.5;
        let reference = enclosure(family, input)[1];
        let faulty = f64::from_bits(reference.to_bits() + u64::from(bound) + 2);

        assert_eq!(
            score_forward(family, bound, &[input], &[faulty]).failures,
            1
        );
        assert_eq!(
            score_forward(family, bound, &[f64::NAN], &[0.0]).failures,
            1
        );

        let target = gradient_target(family, input, -0.75);
        let score = score_targets(&[target], &0.0f64.to_le_bytes(), false);

        assert_eq!(
            score.status,
            OracleStatus::Fail,
            "{family} seeded gradient fault"
        );
    }
    for family in ["erf_f64", "silu_f64", "relu_f64", "leaky_relu_f64"] {
        assert_eq!(
            score_forward(family, ulp_bound(family).unwrap(), &[-0.0], &[0.0]).failures,
            1
        );
    }
}

#[test]
fn silu_subnormal_seeded_vjps_use_scaled_exponential_enclosures_on_every_isa() {
    let mut inputs = Vec::new();

    for anchor in [
        -708.396_418_532_264_1f64,
        -709.0,
        -714.0,
        -720.0,
        -744.0,
        -745.0,
        -746.0,
        -750.0,
        -754.0,
    ] {
        for bits in (anchor.to_bits() - 4)..=(anchor.to_bits() + 4) {
            inputs.push(f64::from_bits(bits));
        }
    }
    let seeds = gradient_seeds(inputs.len());
    let mut baseline = None;

    for (isa, runtime) in isas(Threading::CallerOnly) {
        let candidate = candidate_gradient(&runtime, "silu_f64", &inputs, &seeds);

        for ((&input, &seed), &actual) in inputs.iter().zip(&seeds).zip(&candidate) {
            for endpoint in silu_tail_gradient_enclosure(input, seed) {
                // Two exponential approximations and the three staged products
                // have the same eight-ULP allowance as the other sweep VJPs.
                assert!(
                    score_rounded(actual, endpoint, 8).0,
                    "silu {isa} x={input:e} seed={seed:e} actual={actual:e} endpoint={endpoint:e}"
                );
            }
        }
        let bits: Vec<_> = candidate.iter().map(|value| value.to_bits()).collect();

        if let Some(expected) = &baseline {
            assert_eq!(&bits, expected, "silu subnormal VJP {isa}");
        } else {
            baseline = Some(bits);
        }
    }

    // The old exp(x)-first path erased a representable seeded gradient here.
    let endpoints = silu_tail_gradient_enclosure(-746.0, -0.75);

    assert!(endpoints.iter().all(|value| *value > 0.0));
    for endpoint in endpoints {
        assert!(!score_rounded(0.0, endpoint, 8).0);
        assert!(!score_rounded(-endpoint, endpoint, 8).0);
    }
}
