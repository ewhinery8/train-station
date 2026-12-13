//! Half rows use the existing worker protocol and exact-byte gate after independent rounding.
#![allow(clippy::min_ident_chars, clippy::too_many_arguments)]
mod cross_entropy;

use super::{CheckRow, SeedCase};
use crate::ValidationError;
use crate::correctness::dtype_half;
use crate::correctness::execute::helpers::{SplitOutcome, dispatch_status, split_outcome};
use crate::correctness::execute::wide::row;
use crate::correctness::{
    CheckKind, CheckStatus, ComparisonPolicy, compare_structure, compare_values,
};
use crate::worker::{CaseRequest, EncodedTensor, GradSlot, IsolatedWorker, RunKind};

pub(super) fn execute(
    candidate: &mut IsolatedWorker,
    mut reference: Option<&mut IsolatedWorker>,
    case: &SeedCase,
    oracle: bool,
) -> Result<Vec<CheckRow>, ValidationError> {
    let scenario = dtype_half::scenarios(&case.family)
        .into_iter()
        .find(|scenario| scenario.name == case.scenario)
        .expect("registered half scenario");

    let mut request = CaseRequest::new(
        &case.case_id,
        (case.contract.name(), case.contract.semantic_version()),
        (case.attributes.clone(), case.fixture.encode()?),
    );

    if let Some((name, version)) = &case.force_path {
        request = crate::correctness::training_paths::force_request(request, name, version);
    }

    if case.derivative_order != 0 {
        request = request
            .with_run_kind(RunKind::Vjp)
            .with_seed(EncodedTensor::new(
                scenario.output.shape().to_vec(),
                scenario.seed.iter().flat_map(|v| v.to_le_bytes()).collect(),
            ));
    }

    let mut actual = split_outcome(candidate.execute(&request)?)?;
    let mut native = if oracle {
        Some(split_outcome(
            reference
                .as_mut()
                .expect("available reference")
                .execute(&request)?,
        )?)
    } else {
        None
    };

    if case.family == "copy_host" {
        // The materializer's destination operand is untracked and unused: it has no gradient
        // slot to judge, while a missing gradient of the source still fails the slot count.
        let tracked = |grads: &mut Vec<GradSlot>| grads.retain(|slot| *slot != GradSlot::Unused);
        tracked(&mut actual.grads);
        if let Some(native) = native.as_mut() {
            tracked(&mut native.grads);
        }
    }

    let expected = std::slice::from_ref(&scenario.output);
    let pointwise = matches!(case.family.as_str(), "atan2" | "logaddexp");
    let projection = matches!(case.family.as_str(), "bmm" | "linear");
    let normalization = matches!(case.family.as_str(), "layer_norm" | "rms_norm");
    let attention = case.family == "scaled_dot_product_attention";
    let midpoint = attention && dtype_half::attention::native_midpoint::covers(case, &scenario);
    let attention_shape_conflict =
        attention && dtype_half::attention::shape_paths::covers(case, &scenario);
    let matmul_zero_conflict =
        case.family == "matmul" && dtype_half::matmul_shapes::native_zero::covers(case, &scenario);
    let cross_entropy = case.family == "cross_entropy";
    let entropy_conflict =
        cross_entropy && dtype_half::cross_entropy::native_staging::covers(case, &scenario);
    let layer_conflict = case.family == "layer_norm"
        && dtype_half::normalization::native_paths::covers(case, &scenario);

    let relation_evidence = if pointwise {
        pointwise_evidence(&actual, native.as_ref())
    } else {
        String::new()
    };

    let power_dtype = matches!(
        case.family.as_str(),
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
            | "layer_norm"
            | "rms_norm"
            | "scaled_dot_product_attention"
            | "cross_entropy"
    )
    .then_some(scenario.brain);
    let mut results = Vec::new();
    for &kind in &case.checks {
        if kind == CheckKind::CanonicalInvariance {
            let baseline = request
                .seed()
                .map(|seed| crate::correctness::oracle::GradBaseline {
                    slots: actual.grads.as_slice(),
                    seed,
                });

            let report = crate::correctness::oracle::run_invariance(
                candidate,
                &actual.outputs,
                &request,
                &case.family,
                if cfg!(feature = "parallel") { 4 } else { 1 },
                baseline,
            )?;

            use crate::correctness::oracle::OracleStatus;
            let status = match report.status() {
                OracleStatus::Pass => CheckStatus::Pass,
                OracleStatus::Fail => CheckStatus::Fail,
                OracleStatus::Inconclusive => CheckStatus::Inconclusive,
            };

            let evidence = format!(
                "half projection invariance configs={} mismatches={} hardware_deferred={} ineligible={}\n",
                report.configs_compared(),
                report.bitwise_mismatches(),
                report.hardware_deferred(),
                report.ineligible()
            );

            results.push(row(
                kind,
                status,
                report.reason().map(str::to_string),
                report.matched_paths(),
                &evidence,
            ));
            continue;
        }

        let mut native_comparison = None;
        let mut midpoint_evidence = String::new();

        let (status, reason) = match kind {
            CheckKind::Dispatch => dispatch_status(case.force_path.as_ref(), &actual.paths),
            CheckKind::AccuracyOracle => {
                let score = if cross_entropy {
                    dtype_half::cross_entropy::compare(&scenario, &actual.outputs, None)
                } else if attention {
                    dtype_half::attention::compare(&scenario, &actual.outputs, None)
                } else if projection {
                    dtype_half::projection::compare(
                        &case.family,
                        &scenario,
                        &actual.outputs,
                        None,
                        true,
                    )
                } else if normalization {
                    dtype_half::normalization::compare(
                        &case.family,
                        &scenario,
                        &actual.outputs,
                        None,
                    )
                } else {
                    compare_outputs(&actual.outputs, expected, power_dtype)
                };
                (score.status(), score.reason().map(str::to_string))
            }
            CheckKind::ForwardStructure | CheckKind::ForwardValues => {
                if let Some(native) = &native {
                    let score = if kind == CheckKind::ForwardStructure {
                        compare_structure(&actual.outputs, &native.outputs)
                    } else if midpoint {
                        let raw = compare_outputs(&actual.outputs, &native.outputs, power_dtype);
                        midpoint_evidence = format!(
                            "NativeRawParity decision={} status={} reason={:?} metrics={:?} candidate={:?} native={:?}\n",
                            dtype_half::attention::native_midpoint::DECISION,
                            raw.status().as_str(),
                            raw.reason(),
                            raw.metrics(),
                            actual.outputs,
                            native.outputs,
                        );
                        native_comparison = Some(raw);
                        dtype_half::attention::native_midpoint::compare(
                            &actual.outputs,
                            &native.outputs,
                        )
                    } else if attention_shape_conflict {
                        let raw = compare_outputs(&actual.outputs, &native.outputs, power_dtype);
                        midpoint_evidence = format!(
                            "NativeRawParity decision={} status={} reason={:?} metrics={:?} candidate={:?} native={:?}\n",
                            dtype_half::attention::shape_paths::DECISION,
                            raw.status().as_str(),
                            raw.reason(),
                            raw.metrics(),
                            actual.outputs,
                            native.outputs,
                        );
                        native_comparison = Some(raw);
                        dtype_half::attention::shape_paths::forward(
                            case,
                            &scenario,
                            &actual.outputs,
                            &native.outputs,
                        )
                    } else if entropy_conflict {
                        let raw = compare_outputs(&actual.outputs, &native.outputs, power_dtype);
                        midpoint_evidence = format!(
                            "NativeRawParity decision={} status={} reason={:?} metrics={:?} candidate={:?} native={:?}\n",
                            dtype_half::cross_entropy::native_staging::DECISION,
                            raw.status().as_str(),
                            raw.reason(),
                            raw.metrics(),
                            actual.outputs,
                            native.outputs
                        );
                        native_comparison = Some(raw);
                        dtype_half::cross_entropy::native_staging::forward(
                            &scenario,
                            (&actual.outputs, &native.outputs),
                        )
                    } else if layer_conflict {
                        let raw = compare_outputs(&actual.outputs, &native.outputs, power_dtype);
                        midpoint_evidence = format!(
                            "NativeRawParity decision={} status={} reason={:?} metrics={:?} candidate={:?} native={:?}\n",
                            dtype_half::normalization::native_paths::DECISION,
                            raw.status().as_str(),
                            raw.reason(),
                            raw.metrics(),
                            actual.outputs,
                            native.outputs
                        );
                        native_comparison = Some(raw);
                        dtype_half::normalization::native_paths::forward(
                            case,
                            &scenario,
                            (&actual.outputs, &native.outputs),
                        )
                    } else if pointwise {
                        dtype_half::pointwise_reference::compare_forward(
                            &case.family,
                            &scenario,
                            (&actual.outputs, &native.outputs),
                        )
                    } else if projection {
                        let score = dtype_half::projection::compare(
                            &case.family,
                            &scenario,
                            &actual.outputs,
                            None,
                            false,
                        );
                        if score.status() == CheckStatus::Pass {
                            dtype_half::projection::compare(
                                &case.family,
                                &scenario,
                                &native.outputs,
                                None,
                                false,
                            )
                        } else {
                            score
                        }
                    } else {
                        compare_outputs(&actual.outputs, &native.outputs, power_dtype)
                    };

                    let verdict = (score.status(), score.reason().map(str::to_string));
                    if pointwise && kind == CheckKind::ForwardValues {
                        native_comparison = Some(score);
                    }

                    verdict
                } else {
                    (
                        CheckStatus::Inconclusive,
                        Some("LibTorch reference unavailable".to_string()),
                    )
                }
            }
            CheckKind::GradientOracle | CheckKind::GradientState => {
                if cross_entropy {
                    cross_entropy::gradients(&scenario, &actual.grads)
                } else if attention {
                    attention_gradients(&scenario, &actual.grads)
                } else if normalization {
                    normalization_gradients(&case.family, &scenario, &actual.grads)
                } else if projection {
                    projection_gradients(&case.family, &scenario, &actual.grads, true)
                } else {
                    judge_gradients(&actual.grads, &scenario.gradients, power_dtype)
                }
            }
            CheckKind::Vjp => {
                if let Some(native) = &native {
                    if matmul_zero_conflict {
                        let raw = judge_native(&actual.grads, &native.grads, power_dtype);
                        midpoint_evidence = format!(
                            "NativeRawParity decision={} status={} reason={:?} candidate={:?} native={:?}\n",
                            dtype_half::matmul_shapes::native_zero::DECISION,
                            raw.0.as_str(),
                            raw.1,
                            actual.grads,
                            native.grads,
                        );

                        let score = dtype_half::matmul_shapes::native_zero::vjp(
                            case,
                            &scenario,
                            (&actual.grads, &native.grads),
                        );
                        (score.status(), score.reason().map(str::to_string))
                    } else if attention_shape_conflict {
                        let raw = judge_native(&actual.grads, &native.grads, power_dtype);
                        midpoint_evidence = format!(
                            "NativeRawParity decision={} status={} reason={:?} candidate={:?} native={:?}\n",
                            dtype_half::attention::shape_paths::DECISION,
                            raw.0.as_str(),
                            raw.1,
                            actual.grads,
                            native.grads,
                        );

                        let score = dtype_half::attention::shape_paths::gradients(
                            case,
                            &scenario,
                            &actual.grads,
                            &native.grads,
                        );
                        (score.status(), score.reason().map(str::to_string))
                    } else if entropy_conflict {
                        let raw =
                            cross_entropy::native(&actual.grads, &native.grads, scenario.brain);
                        midpoint_evidence = format!(
                            "NativeRawParity decision={} status={} reason={:?} candidate={:?} native={:?}\n",
                            dtype_half::cross_entropy::native_staging::DECISION,
                            raw.0.as_str(),
                            raw.1,
                            actual.grads,
                            native.grads
                        );

                        let score = dtype_half::cross_entropy::native_staging::vjp(
                            &scenario,
                            (&actual.grads, &native.grads),
                        );
                        (score.status(), score.reason().map(str::to_string))
                    } else if cross_entropy {
                        cross_entropy::native(&actual.grads, &native.grads, scenario.brain)
                    } else if case.family == "log_softmax" {
                        let score = dtype_half::softmax_reference::compare_vjp(
                            &scenario,
                            &actual.grads,
                            &native.grads,
                        );
                        let verdict = (score.status(), score.reason().map(str::to_string));
                        native_comparison = Some(score);
                        verdict
                    } else if layer_conflict {
                        let raw = judge_native(&actual.grads, &native.grads, power_dtype);
                        midpoint_evidence = format!(
                            "NativeRawParity decision={} status={} reason={:?} candidate={:?} native={:?}\n",
                            dtype_half::normalization::native_paths::DECISION,
                            raw.0.as_str(),
                            raw.1,
                            actual.grads,
                            native.grads
                        );
                        dtype_half::normalization::native_paths::gradients(
                            case,
                            &scenario,
                            (&actual.grads, &native.grads),
                        )
                    } else if pointwise {
                        let score = dtype_half::pointwise_reference::compare_vjp(
                            &case.family,
                            &scenario,
                            (&actual.grads, &native.grads),
                        );
                        let verdict = (score.status(), score.reason().map(str::to_string));
                        native_comparison = Some(score);
                        verdict
                    } else if normalization
                        && dtype_half::normalization::mixed::is_mixed(&scenario.name)
                    {
                        dtype_half::normalization::mixed::native_gradients(
                            &scenario,
                            &actual.grads,
                            &native.grads,
                        )
                    } else if projection {
                        let candidate =
                            projection_gradients(&case.family, &scenario, &actual.grads, false);
                        if candidate.0 == CheckStatus::Pass {
                            projection_gradients(&case.family, &scenario, &native.grads, false)
                        } else {
                            candidate
                        }
                    } else {
                        judge_native(&actual.grads, &native.grads, power_dtype)
                    }
                } else {
                    (
                        CheckStatus::Inconclusive,
                        Some("LibTorch reference unavailable".to_string()),
                    )
                }
            }
            _ => unreachable!("half matrix declares only checks this engine executes"),
        };

        let summary = |values: &[EncodedTensor]| {
            values
                .iter()
                .map(|value| {
                    (
                        value.shape().to_vec(),
                        value.bytes().len(),
                        value.bytes()[..value.bytes().len().min(16)].to_vec(),
                    )
                })
                .collect::<Vec<_>>()
        };

        let mut evidence = format!(
            "half dtype={} case={} order={} expected={:?} actual={:?} gradient_slots={}\n",
            if scenario.brain { "bf16" } else { "f16" },
            case.scenario,
            case.derivative_order,
            summary(expected),
            summary(&actual.outputs),
            actual.grads.len()
        );
        evidence.push_str(&relation_evidence);
        evidence.push_str(&midpoint_evidence);

        if kind == CheckKind::Vjp && status == CheckStatus::Fail {
            let gradients = |slots: &[GradSlot]| {
                slots
                    .iter()
                    .take(8)
                    .map(|slot| match slot {
                        GradSlot::Defined(value) => Some((
                            value.shape().to_vec(),
                            value.bytes().len(),
                            value.bytes().iter().copied().take(64).collect::<Vec<_>>(),
                        )),
                        GradSlot::Unused => None,
                    })
                    .collect::<Vec<_>>()
            };

            evidence.push_str(&format!(
                "gradient_first8_slots_first64bytes actual={:?} native={:?} expected_first16bytes={:?}\n",
                gradients(&actual.grads),
                native.as_ref().map(|native| gradients(&native.grads)),
                summary(&scenario.gradients),
            ));
        }

        if let Some(comparison) = native_comparison {
            evidence.push_str(&format!("raw_native_metrics={:?}\n", comparison.metrics()));
        }

        results.push(row(kind, status, reason, &actual.paths, &evidence));
    }

    Ok(results)
}

fn attention_gradients(
    scenario: &dtype_half::Scenario,
    actual: &[GradSlot],
) -> (CheckStatus, Option<String>) {
    if actual.len() != scenario.gradients.len() {
        return (
            CheckStatus::Fail,
            Some("attention gradient slot count".into()),
        );
    }

    for (index, slot) in actual.iter().enumerate() {
        let GradSlot::Defined(tensor) = slot else {
            return (CheckStatus::Fail, Some("attention gradient missing".into()));
        };
        let score =
            dtype_half::attention::compare(scenario, std::slice::from_ref(tensor), Some(index));
        if score.status() != CheckStatus::Pass {
            return (score.status(), score.reason().map(str::to_string));
        }
    }

    (CheckStatus::Pass, None)
}

fn normalization_gradients(
    family: &str,
    scenario: &dtype_half::Scenario,
    actual: &[GradSlot],
) -> (CheckStatus, Option<String>) {
    if actual.len() != scenario.gradients.len() {
        return (
            CheckStatus::Fail,
            Some("normalization gradient slot count".into()),
        );
    }

    for (index, slot) in actual.iter().enumerate() {
        let GradSlot::Defined(tensor) = slot else {
            return (
                CheckStatus::Fail,
                Some("normalization gradient missing".into()),
            );
        };
        let score = dtype_half::normalization::compare(
            family,
            scenario,
            std::slice::from_ref(tensor),
            Some(index),
        );
        if score.status() != CheckStatus::Pass {
            return (score.status(), score.reason().map(str::to_string));
        }
    }

    (CheckStatus::Pass, None)
}

fn projection_gradients(
    family: &str,
    scenario: &dtype_half::Scenario,
    actual: &[GradSlot],
    canonical: bool,
) -> (CheckStatus, Option<String>) {
    if actual.len() != scenario.gradients.len() {
        return (
            CheckStatus::Fail,
            Some("projection gradient slot count differs".into()),
        );
    }

    for (index, slot) in actual.iter().enumerate() {
        let GradSlot::Defined(tensor) = slot else {
            return (
                CheckStatus::Fail,
                Some(format!("projection gradient {index} missing")),
            );
        };
        let score = dtype_half::projection::compare(
            family,
            scenario,
            std::slice::from_ref(tensor),
            Some(index),
            canonical,
        );
        if score.status() != CheckStatus::Pass {
            return (
                score.status(),
                Some(format!("gradient {index}: {:?}", score.reason())),
            );
        }
    }

    (CheckStatus::Pass, None)
}

fn pointwise_evidence(actual: &SplitOutcome, native: Option<&SplitOutcome>) -> String {
    let byte_differences = |left: &EncodedTensor, right: &EncodedTensor| {
        left.bytes()
            .iter()
            .zip(right.bytes())
            .filter(|(left, right)| left != right)
            .count()
    };

    let differences = native.map(|native| {
        let outputs = actual
            .outputs
            .iter()
            .zip(&native.outputs)
            .map(|(left, right)| byte_differences(left, right))
            .sum::<usize>();
        let gradients = actual
            .grads
            .iter()
            .zip(&native.grads)
            .map(|(left, right)| match (left, right) {
                (GradSlot::Defined(left), GradSlot::Defined(right)) => {
                    byte_differences(left, right)
                }
                _ => 0,
            })
            .sum::<usize>();
        (outputs, gradients)
    });

    format!(
        "native_relation=atan2-logaddexp-source-half-staging-v1 candidate_oracle=exact-single-store raw_byte_differences={differences:?}\n"
    )
}

fn judge_gradients(
    actual: &[GradSlot],
    expected: &[EncodedTensor],
    power_dtype: Option<bool>,
) -> (CheckStatus, Option<String>) {
    if actual.len() != expected.len() {
        return (
            CheckStatus::Fail,
            Some("gradient slot count differs".into()),
        );
    }

    for (index, (slot, expected)) in actual.iter().zip(expected).enumerate() {
        let GradSlot::Defined(actual) = slot else {
            return (
                CheckStatus::Fail,
                Some(format!("gradient {index} is missing")),
            );
        };
        let score = compare_outputs(
            std::slice::from_ref(actual),
            std::slice::from_ref(expected),
            power_dtype,
        );
        if score.status() != CheckStatus::Pass {
            return (
                score.status(),
                Some(format!("gradient {index}: {:?}", score.reason())),
            );
        }
    }

    (CheckStatus::Pass, None)
}

fn judge_native(
    actual: &[GradSlot],
    expected: &[GradSlot],
    power_dtype: Option<bool>,
) -> (CheckStatus, Option<String>) {
    let values: Vec<_> = expected
        .iter()
        .filter_map(|slot| {
            if let GradSlot::Defined(value) = slot {
                Some(value.clone())
            } else {
                None
            }
        })
        .collect();

    if values.len() != expected.len() {
        return (
            CheckStatus::Fail,
            Some("native gradient slot missing".into()),
        );
    }

    judge_gradients(actual, &values, power_dtype)
}

fn compare_outputs(
    actual: &[EncodedTensor],
    expected: &[EncodedTensor],
    power_dtype: Option<bool>,
) -> crate::correctness::ComparisonOutcome {
    if let Some(brain) = power_dtype {
        dtype_half::compare_power(actual, expected, brain)
    } else {
        compare_values(actual, expected, ComparisonPolicy::I64)
    }
}

#[cfg(test)]
mod tests;
