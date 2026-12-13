use train_station::{BackwardOptions, GeluApproximation, Runtime, Tensor};

use super::gelu::{boundary_values, enclosure, tanh_tail_gradient_interval};
use super::{gradient_seeds, log_spaced_values, score_rounded, ulp_bound};
use crate::correctness::oracle::tests::test_support::{Threading, isas};

fn candidate(runtime: &Runtime, approximate: GeluApproximation, inputs: &[f64]) -> Vec<f64> {
    runtime.enter(|| {
        Tensor::from_slice(inputs)
            .unwrap()
            .gelu(approximate)
            .unwrap()
            .to_vec::<f64>()
            .unwrap()
    })
}

#[test]
#[allow(clippy::print_stderr)]
fn gelu_sweeps_cover_every_binade_both_forms_and_scaled_negative_tails() {
    let mut inputs = log_spaced_values(64);
    inputs.extend(boundary_values());
    let bound = ulp_bound("gelu_f64").expect("GELU's F64 bound is registered");

    for approximate in [GeluApproximation::Erf, GeluApproximation::Tanh] {
        let references: Vec<_> = inputs
            .iter()
            .map(|&input| enclosure(approximate, input))
            .collect();
        let mut baseline = None;

        for (isa, runtime) in isas(Threading::CallerOnly) {
            let values = candidate(&runtime, approximate, &inputs);
            let mut maximum = 0;
            let mut worst_input = 0;
            let mut failures = 0;
            let mut first_failure = None;

            for ((&input, &actual), endpoints) in inputs.iter().zip(&values).zip(&references) {
                let mut accepted = true;

                for &endpoint in endpoints {
                    let (passes, distance) = score_rounded(actual, endpoint, bound);
                    accepted &= passes;

                    if distance > maximum {
                        maximum = distance;
                        worst_input = input.to_bits();
                    }
                }
                if !accepted {
                    failures += 1;
                    first_failure.get_or_insert((
                        input.to_bits(),
                        actual.to_bits(),
                        endpoints.map(f64::to_bits),
                    ));
                }
            }

            eprintln!(
                "gelu_f64 {approximate:?} {isa}: checked={} maximum_ulp={maximum} worst_input={worst_input:016x} failures={failures} first_failure={first_failure:?}",
                inputs.len()
            );
            assert_eq!(values.len(), inputs.len());
            assert_eq!(
                failures, 0,
                "GELU {approximate:?} {isa} first={first_failure:?}"
            );
            let bits: Vec<_> = values.iter().map(|value| value.to_bits()).collect();

            if let Some(expected) = &baseline {
                assert_eq!(&bits, expected, "GELU {approximate:?} {isa} bits");
            } else {
                baseline = Some(bits);
            }
        }
    }
}

#[test]
fn gelu_enclosures_preserve_classes_zero_sign_and_reject_beyond_bound_faults() {
    let bound = ulp_bound("gelu_f64").unwrap();

    for approximate in [GeluApproximation::Erf, GeluApproximation::Tanh] {
        assert_eq!(
            enclosure(approximate, -0.0).map(f64::to_bits),
            [(-0.0f64).to_bits(); 2]
        );
        assert_eq!(enclosure(approximate, f64::INFINITY), [f64::INFINITY; 2]);
        assert!(
            enclosure(approximate, f64::NEG_INFINITY)
                .iter()
                .all(|value| value.is_nan())
        );
        assert!(
            enclosure(approximate, f64::NAN)
                .iter()
                .all(|value| value.is_nan())
        );

        for input in [-8.0, 1.0] {
            let endpoints = enclosure(approximate, input);
            let faulty = if input > 0.0 {
                f64::from_bits(endpoints[1].to_bits() + u64::from(bound) + 2)
            } else {
                0.0
            };

            assert!(
                endpoints
                    .iter()
                    .all(|&endpoint| !score_rounded(faulty, endpoint, bound).0)
            );
            assert!(
                endpoints
                    .iter()
                    .all(|&endpoint| !score_rounded(f64::NAN, endpoint, bound).0)
            );
        }
        assert!(!score_rounded(0.0, enclosure(approximate, -0.0)[0], bound).0);
    }
}

fn candidate_tanh_gradient(runtime: &Runtime, inputs: &[f64], seeds: &[f64]) -> Vec<f64> {
    runtime.enter(|| {
        let input = Tensor::from_slice(inputs)
            .unwrap()
            .requires_grad(true)
            .unwrap();
        let output = input.gelu(GeluApproximation::Tanh).unwrap();

        output
            .backward_with(BackwardOptions::new().with_seed(Tensor::from_slice(seeds).unwrap()))
            .unwrap();

        input.grad().unwrap().to_vec::<f64>().unwrap()
    })
}

fn within_interval(actual: f64, interval: [f64; 2]) -> bool {
    actual.is_finite()
        && actual >= interval[0]
        && actual <= interval[1]
        && (actual != 0.0
            || interval
                .iter()
                .any(|endpoint| endpoint.to_bits() == actual.to_bits()))
}

#[test]
fn tanh_gelu_seeded_tail_gradients_preserve_the_original_argument_scaled_bound() {
    let mut inputs = Vec::new();

    for anchor in (208..=220).map(|index| -f64::from(index) / 10.0).chain([
        -21.226_520_664_972_44,
        -21.55,
        -21.58,
        -21.59,
    ]) {
        for bits in (anchor.to_bits() - 4)..=(anchor.to_bits() + 4) {
            inputs.push(f64::from_bits(bits));
        }
    }

    let seeds = gradient_seeds(inputs.len());
    let intervals: Vec<_> = inputs
        .iter()
        .zip(&seeds)
        .map(|(&input, &seed)| tanh_tail_gradient_interval(input, seed))
        .collect();
    let mut baseline = None;

    assert_eq!(inputs.len(), 153);
    assert!(seeds.windows(2).all(|pair| pair[0] != pair[1]));
    for (isa, runtime) in isas(Threading::CallerOnly) {
        let values = candidate_tanh_gradient(&runtime, &inputs, &seeds);
        let mut saturated = 0;

        for (((&input, &seed), &actual), &interval) in
            inputs.iter().zip(&seeds).zip(&values).zip(&intervals)
        {
            if input < -21.595 {
                let expected = (seed * 0.0).to_bits();

                assert_eq!(interval.map(f64::to_bits), [expected; 2]);
                assert_eq!(
                    actual.to_bits(),
                    expected,
                    "saturated Tanh GELU {isa} x={input:e}"
                );
                saturated += 1;
            }
            assert!(
                within_interval(actual, interval),
                "Tanh GELU {isa} x={input:e} seed={seed:e} actual={actual:e} interval={interval:?}"
            );
        }

        assert_eq!(saturated, 45);
        let bits: Vec<_> = values.iter().map(|value| value.to_bits()).collect();

        if let Some(expected) = &baseline {
            assert_eq!(&bits, expected, "Tanh GELU tail VJP {isa} bits");
        } else {
            baseline = Some(bits);
        }
    }

    let interval = tanh_tail_gradient_interval(-21.226_520_664_972_44, -0.75);

    assert!(interval.iter().all(|value| *value > 0.0));
    assert!(!within_interval(0.0, interval));
    assert!(!within_interval(-interval[0], interval));
    assert!(!within_interval(f64::NAN, interval));
}
