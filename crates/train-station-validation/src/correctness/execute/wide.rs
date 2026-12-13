//! Execution of one F64-matrix case: LibTorch comparison, the double-double oracle,
//! forced-schedule bit invariance and the dtype dispatch assertion.

#![allow(clippy::too_many_arguments)]

use crate::correctness::alias::gap_rows;
use crate::correctness::compare_wide::{WidePolicy, compare_wide_grads, compare_wide_values};
use crate::correctness::dtype_f64::logical_operands;
use crate::correctness::oracle::{OracleStatus, WideOperand};
use crate::correctness::{CheckKind, CheckStatus, ComparisonOutcome, SeedCase, compare_structure};
use crate::worker::{CaseRequest, EncodedTensor, IsolatedWorker, PathId, RunKind, WorkerOutcome};
use crate::{Fixture, ValidationError};

use super::{CheckRow, gradient_state};
use crate::correctness::execute::helpers::{
    SplitOutcome, dispatch_status, dump_grads, dump_outputs, expected_error_row, paths_of,
    split_outcome,
};
use crate::correctness::execute::wide_oracle::{
    bounded_comparison, forward_oracle_rows, gradient_oracle_row,
};

/// Whether the output stores F32: a narrowing cast, or an F32 vector with an F64 scalar (which
/// does not outrank it), which the engine sees as an output of four bytes per element.
fn narrow_output(case: &SeedCase, outputs: &[EncodedTensor]) -> bool {
    case.family == "cast_f64_to_f32"
        || outputs.first().is_some_and(|output| {
            !output.bytes().is_empty()
                && output.bytes().len() == 4 * output.shape().iter().product::<u64>() as usize
        })
}

fn forward_policy(case: &SeedCase) -> WidePolicy {
    match case.family.as_str() {
        family if family.starts_with("cast_") => WidePolicy::EXACT_PAYLOAD,
        "exp_f64" | "exp2_f64" | "expm1_f64" | "log_f64" | "log2_f64" | "log10_f64"
        | "log1p_f64" | "sqrt_f64" | "rsqrt_f64" | "reciprocal_f64" | "sin_f64" | "cos_f64"
        | "tan_f64" | "asin_f64" | "acos_f64" | "atan_f64" | "sinh_f64" | "cosh_f64"
        | "tanh_f64" | "asinh_f64" | "acosh_f64" | "atanh_f64" | "erf_f64" | "erfc_f64"
        | "sigmoid_f64" | "silu_f64" | "gelu_f64" | "pow_f64" | "pow_scalar_f64" | "atan2_f64"
        | "logaddexp_f64" => WidePolicy::MATH,
        _ => WidePolicy::EXACT,
    }
}

/// Policy and element width of each gradient slot (the slot's storage dtype).
fn grad_policy(case: &SeedCase, slot: usize) -> (WidePolicy, bool) {
    wide_gradient_policy(&case.family, &case.fixture, slot)
}

pub(crate) fn wide_gradient_policy(
    family: &str,
    fixture: &Fixture,
    slot: usize,
) -> (WidePolicy, bool) {
    let narrow = fixture
        .tensors()
        .get(slot)
        .and_then(|tensor| {
            fixture
                .bases()
                .iter()
                .find(|base| base.id() == tensor.base_id())
        })
        .is_some_and(|base| base.dtype() == "f32");
    let expands = fixture
        .tensors()
        .iter()
        .any(|tensor| matches!(tensor.view_recipe(), crate::ViewRecipe::Expand { .. }));

    // A rank-zero F64 operand against a dimensioned F32 one is computed in F32: both gradients
    // carry F32 rounding, the scalar's is widened afterwards.
    let f32_math = crate::correctness::dtype_f64::narrows_scalar(fixture);

    // A cast gradient is elementwise unless an expanded view sums it over the broadcast axis.
    let policy = if family.starts_with("cast_") && !expands {
        WidePolicy::EXACT_PAYLOAD
    } else if narrow || f32_math {
        WidePolicy::NARROW_REDUCTION
    } else {
        WidePolicy::REDUCTION
    };

    (policy, narrow)
}

fn seed_tensor(case: &SeedCase, output: &EncodedTensor) -> Option<EncodedTensor> {
    let seed = case.seed_wide.as_ref()?;
    let bytes: Vec<u8> = if narrow_output(case, std::slice::from_ref(output)) {
        seed.iter()
            .flat_map(|value| (*value as f32).to_le_bytes())
            .collect()
    } else {
        seed.iter().flat_map(|value| value.to_le_bytes()).collect()
    };

    Some(EncodedTensor::new(output.shape().to_vec(), bytes))
}

pub(super) fn row(
    kind: CheckKind,
    status: CheckStatus,
    reason: Option<String>,
    paths: &[PathId],
    evidence: &str,
) -> CheckRow {
    CheckRow::new(kind, status, evidence.as_bytes().to_vec())
        .with_paths(paths.to_vec())
        .with_reason(reason)
}

fn comparison_row(
    kind: CheckKind,
    outcome: ComparisonOutcome,
    paths: &[PathId],
    dump: Vec<u8>,
) -> CheckRow {
    CheckRow::new(kind, outcome.status(), dump)
        .with_paths(paths.to_vec())
        .with_reason(outcome.reason().map(str::to_string))
        .with_comparison(Some(outcome))
}

pub(super) fn oracle_status(status: OracleStatus) -> CheckStatus {
    match status {
        OracleStatus::Pass => CheckStatus::Pass,
        OracleStatus::Fail => CheckStatus::Fail,
        OracleStatus::Inconclusive => CheckStatus::Inconclusive,
    }
}

/// An F64-matrix case must reach wide-capable kernels, including shared floating scalar power.
fn dispatch_rows(case: &SeedCase, paths: &[PathId]) -> Vec<CheckRow> {
    // The scalar that does not outrank an F32 vector runs the F32 kernel after the narrowing cast.
    let f32_call = crate::correctness::dtype_f64::narrows_scalar(&case.fixture);

    let stray: Vec<String> = paths
        .iter()
        .filter(|path| {
            if f32_call {
                path.name().contains("_f64_") && !path.name().starts_with("cast_f64_to_f32")
            } else {
                !path.name().contains("_f64_")
                    && !(case.family == "pow_scalar_f64"
                        && path.name().starts_with("pow_scalar_float_cpu_"))
                    && !(case.family == "scaled_dot_product_attention_f64"
                        && (path.name().starts_with("attention_softmax_cpu_")
                            || path.name() == "attention_mask_scores_cpu_scalar"
                            || path.name().starts_with("bmm_cpu_")))
                    && !(case.family == "cross_entropy_f64"
                        && path.name().starts_with("cross_entropy_cpu_"))
                    && !(case.family == "bmm_f64" && path.name().starts_with("bmm_cpu_"))
                    && !(case.family == "linear_f64" && path.name().starts_with("linear_cpu_"))
                    && !(case.family == "layer_norm_f64"
                        && (path.name() == "layer_norm_cpu_typed"
                            || (path.name().starts_with("layer_norm_cpu_typed_")
                                && crate::correctness::training_paths::force_schedule(
                                    path.name(),
                                )
                                .is_some())))
                    && !(case.family == "rms_norm_f64"
                        && (path.name() == "rms_norm_cpu_typed"
                            || (path.name().starts_with("rms_norm_cpu_typed_")
                                && crate::correctness::training_paths::force_schedule(
                                    path.name(),
                                )
                                .is_some())))
                    && !(case.family == "var_f64" && path.name().starts_with("var_cpu_"))
                    && !(case.family == "std_f64" && path.name().starts_with("std_cpu_"))
                    && !(case.family == "norm_f64" && path.name().starts_with("norm_cpu_"))
                    && !(case.family == "logsumexp_f64"
                        && path.name().starts_with("logsumexp_cpu_"))
                    && !(case.family == "softmax_f64"
                        && matches!(
                            path.name(),
                            "softmax_cpu_scalar"
                                | "softmax_cpu_sse"
                                | "softmax_cpu_avx2"
                                | "softmax_cpu_avx512"
                        ))
                    && !(case.family == "log_softmax_f64"
                        && matches!(
                            path.name(),
                            "log_softmax_cpu_scalar"
                                | "log_softmax_cpu_sse"
                                | "log_softmax_cpu_avx2"
                                | "log_softmax_cpu_avx512"
                        ))
            }
        })
        .map(|path| path.name().to_string())
        .collect();

    let (mut status, mut reason) = dispatch_status(case.force_path.as_ref(), paths);
    if !stray.is_empty() {
        status = CheckStatus::Fail;
        reason = Some(format!(
            "an F64 case reached F32 kernels: {}",
            stray.join(", ")
        ));
    }

    let wanted = case.checks.contains(&CheckKind::Dispatch);
    if !wanted && status == CheckStatus::Pass {
        return Vec::new();
    }

    vec![row(
        CheckKind::Dispatch,
        status,
        reason.clone(),
        paths,
        &reason.unwrap_or_else(|| "dispatch observed".to_string()),
    )]
}

pub(super) fn run_wide_case(
    workers: (&mut IsolatedWorker, &mut Option<IsolatedWorker>),
    case: &SeedCase,
    oracle: bool,
) -> Result<Vec<CheckRow>, ValidationError> {
    let (candidate, reference) = workers;
    if case.gap {
        return Ok(gap_rows(case));
    }

    let fixture_bytes = case.fixture.encode()?;
    let name = (case.contract.name(), case.contract.semantic_version());
    let mut forward = CaseRequest::new(
        &case.case_id,
        name,
        (case.attributes.clone(), fixture_bytes.clone()),
    );

    if let Some((kernel, version)) = &case.force_path {
        forward = crate::correctness::training_paths::force_request(forward, kernel, version);
    }

    let candidate_outcome = candidate.execute(&forward)?;
    if case.expected_error {
        return expected_error_rows(reference, case, (oracle, &forward, &candidate_outcome));
    }

    let candidate_out = split_outcome(candidate_outcome)?;

    let reference_out = if oracle {
        let reference_outcome = reference
            .as_mut()
            .ok_or_else(|| ValidationError::setup("reference worker missing"))?
            .execute(&forward)?;
        Some(split_outcome(reference_outcome)?)
    } else {
        None
    };

    let mut rows = dispatch_rows(case, &candidate_out.paths);

    if let Some(reference_out) = &reference_out {
        rows.extend(forward_comparison_rows(
            case,
            &candidate_out,
            &reference_out.outputs,
        )?);
    }

    let wants_oracle = case.checks.iter().any(|kind| {
        matches!(
            kind,
            CheckKind::AccuracyOracle | CheckKind::CanonicalInvariance
        )
    });

    let wants_vjp = case.seed_wide.is_some()
        && case.checks.iter().any(|kind| {
            matches!(
                kind,
                CheckKind::Vjp
                    | CheckKind::GradientState
                    | CheckKind::GradientOracle
                    | CheckKind::CanonicalInvariance
            )
        });

    let logical = logical_operands(&case.fixture)?;
    let output = candidate_out
        .outputs
        .first()
        .ok_or_else(|| ValidationError::setup("candidate produced no output"))?;
    let seed = seed_tensor(case, output);
    let mut vjp_candidate = None;

    if wants_vjp {
        let seed = seed
            .clone()
            .ok_or_else(|| ValidationError::setup("vjp case without a seed"))?;
        let (vjp_rows, candidate_vjp) = wide_vjp_rows(
            (&mut *candidate, &mut *reference),
            case,
            (oracle, &fixture_bytes, seed, &logical),
        )?;
        rows.extend(vjp_rows);
        vjp_candidate = Some(candidate_vjp);
    }

    if wants_oracle {
        rows.extend(forward_oracle_rows(
            candidate,
            case,
            (&logical, output, &forward),
            seed.as_ref().zip(vjp_candidate.as_ref()),
        )?);
    }

    Ok(rows)
}

/// An expected-error case: the single row judging the candidate failure against the reference.
fn expected_error_rows(
    reference: &mut Option<IsolatedWorker>,
    case: &SeedCase,
    forward: (bool, &CaseRequest, &WorkerOutcome),
) -> Result<Vec<CheckRow>, ValidationError> {
    let (oracle, request, candidate_outcome) = forward;
    if !oracle {
        return Ok(vec![row(
            CheckKind::ExpectedError,
            CheckStatus::Inconclusive,
            Some("reference oracle unavailable".to_string()),
            &paths_of(candidate_outcome),
            "oracle-missing\n",
        )]);
    }

    let reference_outcome = reference
        .as_mut()
        .ok_or_else(|| ValidationError::setup("reference worker missing"))?
        .execute(request)?;
    Ok(vec![expected_error_row(
        case,
        candidate_outcome,
        &reference_outcome,
    )])
}

/// The LibTorch structure and value comparisons of the forward outputs.
fn forward_comparison_rows(
    case: &SeedCase,
    candidate: &SplitOutcome,
    reference_outputs: &[EncodedTensor],
) -> Result<Vec<CheckRow>, ValidationError> {
    let mut rows = Vec::new();
    let dump = dump_outputs(&candidate.outputs, reference_outputs);

    if case.checks.contains(&CheckKind::ForwardStructure) {
        let structure = compare_structure(&candidate.outputs, reference_outputs);
        rows.push(comparison_row(
            CheckKind::ForwardStructure,
            structure,
            &candidate.paths,
            dump.clone(),
        ));
    }

    if case.checks.contains(&CheckKind::ForwardValues) {
        let values = if case.family == "logaddexp_f64" {
            crate::correctness::oracle::pointwise_reference::compare_logaddexp_f64(
                &logical_operands(&case.fixture)?,
                (&candidate.outputs, reference_outputs),
            )
        } else if matches!(
            case.family.as_str(),
            "sum_f64"
                | "matmul_f64"
                | "bmm_f64"
                | "linear_f64"
                | "var_f64"
                | "std_f64"
                | "norm_f64"
                | "logsumexp_f64"
                | "softmax_f64"
                | "log_softmax_f64"
                | "layer_norm_f64"
                | "rms_norm_f64"
                | "cross_entropy_f64"
                | "scaled_dot_product_attention_f64"
        ) {
            bounded_comparison(case, &candidate.outputs, reference_outputs)?
        } else {
            compare_wide_values(
                &candidate.outputs,
                reference_outputs,
                forward_policy(case),
                narrow_output(case, &candidate.outputs),
            )
        };

        let mut dump = dump;
        if case.family == "logaddexp_f64" {
            dump.extend_from_slice(b"\nnative_relation=f64-logaddexp-conditioned-depth16-v1 candidate_oracle=unchanged-certified-output-relative\n");
            dump.extend_from_slice(
                format!("raw_native_metrics={:?}\n", values.metrics()).as_bytes(),
            );
        }

        let comparison = comparison_row(CheckKind::ForwardValues, values, &candidate.paths, dump);
        rows.push(if case.family == "logaddexp_f64" {
            comparison.with_comparison(None)
        } else {
            comparison
        });
    }

    Ok(rows)
}

/// The seeded VJP run: LibTorch gradient rows when a reference ran and the double-double
/// gradient row when the case asks for it. Returns the rows and the candidate's VJP outcome.
fn wide_vjp_rows(
    workers: (&mut IsolatedWorker, &mut Option<IsolatedWorker>),
    case: &SeedCase,
    vjp: (bool, &[u8], EncodedTensor, &[WideOperand]),
) -> Result<(Vec<CheckRow>, SplitOutcome), ValidationError> {
    let (candidate, reference) = workers;
    let (oracle, fixture_bytes, seed, logical) = vjp;

    let name = (case.contract.name(), case.contract.semantic_version());
    let mut request = CaseRequest::new(
        format!("{}-vjp", case.case_id),
        name,
        (case.attributes.clone(), fixture_bytes.to_vec()),
    )
    .with_run_kind(RunKind::Vjp)
    .with_seed(seed);

    if let Some((kernel, version)) = &case.force_path {
        request = crate::correctness::training_paths::force_request(request, kernel, version);
    }

    let mut rows = Vec::new();
    let candidate_vjp = split_outcome(candidate.execute(&request)?)?;
    if let Some(reference) = reference.as_mut().filter(|_| oracle) {
        let reference_vjp = split_outcome(reference.execute(&request)?)?;
        rows.extend(vjp_reference_rows(case, &candidate_vjp, &reference_vjp));
    }

    let rows_oracle = gradient_oracle_row(case, logical, &candidate_vjp.grads)?;
    if case.checks.contains(&CheckKind::GradientOracle) {
        rows.push(rows_oracle);
    }

    Ok((rows, candidate_vjp))
}

fn vjp_reference_rows(
    case: &SeedCase,
    candidate: &SplitOutcome,
    reference: &SplitOutcome,
) -> Vec<CheckRow> {
    if candidate.grads.len() != case.fixture.tensors().len()
        || reference.grads.len() != candidate.grads.len()
    {
        return vec![row(
            CheckKind::Vjp,
            CheckStatus::Fail,
            Some("VJP response must include every requested input gradient slot".to_string()),
            &candidate.paths,
            "gradient arity",
        )];
    }

    let dump = dump_grads(&candidate.grads, &reference.grads);
    let mut rows = Vec::new();

    if case.checks.contains(&CheckKind::Vjp) {
        let outcome = compare_wide_grads(&candidate.grads, &reference.grads, |slot| {
            grad_policy(case, slot)
        });
        rows.push(comparison_row(
            CheckKind::Vjp,
            outcome,
            &candidate.paths,
            dump.clone(),
        ));
    }

    if case.checks.contains(&CheckKind::GradientState) {
        let state =
            gradient_state::compare_state(&case.fixture, &candidate.grads, &reference.grads);
        rows.push(comparison_row(
            CheckKind::GradientState,
            state,
            &candidate.paths,
            dump,
        ));
    }

    rows
}

#[cfg(test)]
mod tests;
