//! Native-preflight IEEE zeros and finite direct-gradient preservation.

use crate::ops::cross_entropy::{CrossEntropyOptions, LossReduction};
use crate::{BackwardOptions, Tensor};

fn gradient(
    values: &[f32],
    (rows, target): (usize, i64),
    (options, seed): (CrossEntropyOptions, f32),
) -> Vec<f32> {
    let input = Tensor::from_slice(values)
        .unwrap()
        .reshape(&[rows, values.len() / rows])
        .unwrap()
        .requires_grad(true)
        .unwrap();
    let targets = Tensor::from_iter(std::iter::repeat_n(target, rows), &[rows]).unwrap();

    let output = input.cross_entropy_with(&targets, options).unwrap();
    let seed =
        Tensor::from_iter(std::iter::repeat_n(seed, output.numel()), output.shape()).unwrap();
    output
        .backward_with(BackwardOptions {
            seed: Some(seed),
            retain: false,
        })
        .unwrap();

    input.grad().unwrap().to_vec::<f32>().unwrap()
}

const REDUCTIONS: [LossReduction; 3] =
    [LossReduction::None, LossReduction::Mean, LossReduction::Sum];
const SEEDS: [f32; 11] = [
    0.375,
    -0.375,
    f32::MAX,
    -f32::MAX,
    f32::from_bits(1),
    -f32::from_bits(1),
    0.0,
    -0.0,
    f32::INFINITY,
    f32::NEG_INFINITY,
    f32::NAN,
];

#[test]
fn single_class_signed_seeds_zero_seeds_and_mean_underflow_match_native_zero_bits() {
    // The pinned preflight has +0 for every finite C1 seed, including ±0 and
    // ±minsub/three mean underflow, and NaN for every nonfinite seed.
    for rows in [1, 3] {
        for reduction in REDUCTIONS {
            for smoothing in [0.0, 0.2, 1.0] {
                for seed in SEEDS {
                    let options = CrossEntropyOptions::new()
                        .with_reduction(reduction)
                        .with_label_smoothing(smoothing);
                    let actual = gradient(&vec![0.25; rows], (rows, 0), (options, seed));

                    for value in actual {
                        if seed.is_finite() {
                            assert_eq!(
                                value.to_bits(),
                                0,
                                "{rows}/{reduction:?}/{smoothing}/{seed:?}"
                            );
                        } else {
                            assert!(value.is_nan());
                        }
                    }
                }
            }
        }
    }
}

#[test]
fn saturated_two_class_zero_signs_keep_the_positive_zero_seed_counterexample() {
    for rows in [1, 3] {
        let values: Vec<_> = (0..rows).flat_map(|_| [-1e4, 0.0]).collect();
        for reduction in REDUCTIONS {
            for seed in SEEDS {
                let options = CrossEntropyOptions::new().with_reduction(reduction);
                let actual = gradient(&values, (rows, 1), (options, seed));
                for pair in actual.as_chunks::<2>().0 {
                    if !seed.is_finite() {
                        assert!(pair.iter().all(|value| value.is_nan()));
                        continue;
                    }

                    let scale = if reduction == LossReduction::Mean {
                        (f64::from(seed) / rows as f64) as f32
                    } else {
                        seed
                    };
                    let target = if scale == 0.0 && seed.is_sign_positive() {
                        0x8000_0000
                    } else {
                        0
                    };

                    assert_eq!([pair[0].to_bits(), pair[1].to_bits()], [0, target]);
                }
            }
        }
    }
}

#[test]
fn finite_direct_magnitudes_survive_native_intermediate_overflow() {
    // Native's finite-MAX smoothed cotangent sum can overflow. Its NaN/Inf
    // results do not authorize changing the bounded, finite direct derivative.
    for rows in [1, 3] {
        let values: Vec<_> = (0..rows).flat_map(|_| [-1e4, 0.0]).collect();
        for reduction in REDUCTIONS {
            for target in [0, 1] {
                for seed in [0.375, -0.375, f32::MAX, -f32::MAX] {
                    let options = CrossEntropyOptions::new()
                        .with_reduction(reduction)
                        .with_label_smoothing(0.2);
                    let actual = gradient(&values, (rows, target), (options, seed));
                    let (alpha, beta) = options.coefficients(2);
                    let scale = if reduction == LossReduction::Mean {
                        (f64::from(seed) / rows as f64) as f32
                    } else {
                        seed
                    };
                    let expected: Vec<_> = [0.0f32, 1.0]
                        .into_iter()
                        .enumerate()
                        .map(|(class, probability)| {
                            let expected_target = if class == target as usize {
                                alpha + beta
                            } else {
                                beta
                            };
                            ((probability - expected_target) * scale).to_bits()
                        })
                        .collect();

                    assert!(actual.iter().all(|value| value.is_finite()));
                    for pair in actual.as_chunks::<2>().0 {
                        assert_eq!(
                            pair.iter().map(|value| value.to_bits()).collect::<Vec<_>>(),
                            expected
                        );
                    }
                }
            }
        }
    }
}

#[test]
fn uniform_smoothed_exact_zero_does_not_copy_a_native_rounding_residual() {
    for seed in SEEDS {
        let actual = gradient(
            &[0.0; 7],
            (1, 0),
            (CrossEntropyOptions::new().with_label_smoothing(1.0), seed),
        );
        if seed.is_finite() {
            assert!(actual.iter().all(|&value| value == 0.0));
        } else {
            assert!(actual.iter().all(|value| value.is_nan()));
        }
    }
}
