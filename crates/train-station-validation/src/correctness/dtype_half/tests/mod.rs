pub(super) mod activation_tests;
pub(super) mod logsumexp_tests;
pub(super) mod moment_tests;
pub(super) mod norm_tests;
pub(super) mod power_tests;
pub(super) mod projection_tests;
pub(super) mod softmax_tests;

use super::{FAMILIES, compare_power, scenarios};
use crate::correctness::{CheckStatus, ComparisonPolicy, compare_values};
use crate::worker::EncodedTensor;
use crate::worker::process::encode_tensor_bytes;
use crate::worker::{CandidateCall, CandidateRegistry};
#[test]
fn half_oracle_forward_matrix_and_real_gate_faults() {
    let registry = CandidateRegistry::seed().unwrap();
    let selected = std::env::var("TS_TEST_FAMILIES").ok();

    assert!(selected.as_ref().is_none_or(|names| {
        FAMILIES
            .iter()
            .any(|family| names.split(',').any(|name| name == *family))
    }));

    for &family in FAMILIES {
        if selected
            .as_ref()
            .is_some_and(|names| !names.split(',').any(|name| name == family))
        {
            continue;
        }
        for scenario in scenarios(family) {
            let inputs = scenario.fixture.import().unwrap();

            let outputs = registry
                .invoke(CandidateCall {
                    name: family,
                    version: "1.0.0",
                    attributes: &scenario.attributes,
                    inputs: &inputs,
                })
                .unwrap();

            let actual = EncodedTensor::new(
                outputs[0].shape().iter().map(|dim| *dim as u64).collect(),
                encode_tensor_bytes(&outputs[0]).unwrap(),
            );

            let result = if family == "cross_entropy" {
                super::cross_entropy::compare(&scenario, std::slice::from_ref(&actual), None)
            } else if family == "scaled_dot_product_attention" {
                super::attention::compare(&scenario, std::slice::from_ref(&actual), None)
            } else if matches!(family, "layer_norm" | "rms_norm") {
                super::normalization::compare(
                    family,
                    &scenario,
                    std::slice::from_ref(&actual),
                    None,
                )
            } else if matches!(family, "bmm" | "linear") {
                super::projection::compare(
                    family,
                    &scenario,
                    std::slice::from_ref(&actual),
                    None,
                    true,
                )
            } else if matches!(
                family,
                "pow"
                    | "pow_scalar"
                    | "atan2"
                    | "logaddexp"
                    | "var"
                    | "std"
                    | "norm"
                    | "logsumexp"
                    | "softmax"
                    | "log_softmax"
            ) {
                compare_power(
                    std::slice::from_ref(&actual),
                    std::slice::from_ref(&scenario.output),
                    scenario.brain,
                )
            } else {
                compare_values(
                    std::slice::from_ref(&actual),
                    std::slice::from_ref(&scenario.output),
                    ComparisonPolicy::I64,
                )
            };

            assert_eq!(
                result.status(),
                CheckStatus::Pass,
                "{family}/{}: {:?}",
                scenario.name,
                result.reason()
            );

            // Normalization's outward enclosure has its own larger rejected faults;
            // toggling one bit can remain inside a certified rounding interval.
            if !actual.bytes().is_empty() && !matches!(family, "layer_norm" | "rms_norm") {
                let mut bytes = actual.bytes().to_vec();
                if matches!(family, "scaled_dot_product_attention" | "cross_entropy") {
                    bytes[..2].copy_from_slice(&super::encode(100.0, scenario.brain).to_le_bytes());
                } else {
                    bytes[0] ^= 1;
                }

                let mutant = EncodedTensor::new(actual.shape().to_vec(), bytes);
                assert_eq!(
                    if family == "cross_entropy" {
                        super::cross_entropy::compare(&scenario, &[mutant], None)
                    } else if family == "scaled_dot_product_attention" {
                        super::attention::compare(&scenario, &[mutant], None)
                    } else {
                        compare_values(
                            &[mutant],
                            std::slice::from_ref(&scenario.output),
                            ComparisonPolicy::I64,
                        )
                    }
                    .status(),
                    CheckStatus::Fail,
                    "{family}/{} fault escaped",
                    scenario.name
                );
            }
        }
    }
}

/// The published half is one rounding of the F32 canonical total. That total stays inside the
/// F32 gamma bound against the double-double sum. A sequential half accumulator does not.
#[test]
fn half_reductions_score_the_f32_tree_and_round_once() {
    use crate::correctness::oracle::{OracleStatus, bound_ratio};

    for family in ["sum", "sum_dims", "mean", "product"] {
        for scenario in scenarios(family)
            .into_iter()
            .filter(|scenario| scenario.output.shape().iter().product::<u64>() == 1)
        {
            let values = widened(&scenario);
            let (candidate, oracle, uncertain, abs_sum, depth) = reduction_bound(family, &values);
            let (status, _) = bound_ratio(candidate, oracle, uncertain, abs_sum, depth);

            assert_eq!(status, OracleStatus::Pass, "{family}/{}", scenario.name);
            let published = super::encode(candidate, scenario.brain).to_le_bytes();
            assert_eq!(
                scenario.output.bytes(),
                &published,
                "{family}/{}",
                scenario.name
            );

            if scenario.name.contains("saturated") || scenario.name.contains("cancelled") {
                let sequential = sequential_half(family, &values, scenario.brain);
                let canonical = super::encode(candidate, scenario.brain);
                assert_ne!(sequential, canonical, "{family}/{}", scenario.name);
            }
        }
    }
}

fn widened(scenario: &super::Scenario) -> Vec<f32> {
    let tensors = scenario.fixture.import().unwrap();
    if scenario.brain {
        tensors[0]
            .to_vec::<train_station::Bf16>()
            .unwrap()
            .into_iter()
            .map(|value| value.to_f32())
            .collect()
    } else {
        tensors[0]
            .to_vec::<train_station::F16>()
            .unwrap()
            .into_iter()
            .map(|value| value.to_f32())
            .collect()
    }
}

fn double_sum(values: &[f32]) -> crate::correctness::oracle::DoubleDouble {
    use crate::correctness::oracle::DoubleDouble;

    let mut acc = DoubleDouble::zero();

    for value in values {
        acc = acc.add_f64(f64::from(*value));
    }

    acc
}

fn reduction_bound(family: &str, values: &[f32]) -> (f64, f64, f64, f64, u64) {
    use crate::correctness::oracle::sequential_depth;

    let count = values.len();

    if family == "product" {
        let mut product = 1.0f64;
        for value in values {
            product *= f64::from(*value);
        }
        let abs = product.abs().max(1.0);

        return (
            f64::from(super::product(values)),
            product,
            abs * count as f64 * f64::EPSILON,
            abs,
            sequential_depth(count),
        );
    }

    let acc = double_sum(values);
    let abs: f64 = values.iter().map(|value| f64::from(value.abs())).sum();
    let depth = train_station::canonical_sum_depth(count);
    let uncertain = acc.lo().abs() + count as f64 * f64::EPSILON * abs.max(1.0);
    let total = super::sum(values);

    if family == "mean" {
        let n = count as f64;
        (
            f64::from((f64::from(total) / n) as f32),
            acc.value() / n,
            uncertain / n,
            abs / n,
            depth,
        )
    } else {
        (f64::from(total), acc.value(), uncertain, abs, depth)
    }
}

fn sequential_half(family: &str, values: &[f32], brain: bool) -> u16 {
    let mut total = if family == "product" { 1.0 } else { 0.0 };

    for value in values {
        let term = super::decode(super::encode(f64::from(*value), brain), brain);
        let running = super::decode(super::encode(total, brain), brain);

        total = if family == "product" {
            running * term
        } else {
            running + term
        };
    }

    if family == "mean" {
        total /= values.len() as f64;
    }

    super::encode(total, brain)
}
