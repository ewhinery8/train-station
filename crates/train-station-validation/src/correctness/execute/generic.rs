//! The generic worker path of one case: executor selection, forward rows and the VJP comparison.

use crate::ValidationError;
use crate::correctness::alias::{alias_row, gap_rows, negative_stride_row};
use crate::correctness::cases::SeedCase;
use crate::correctness::certificates::{CertificateAuthority, CertificateCase};
use crate::correctness::execute::helpers::{
    SplitOutcome, case_value_policy, dispatch_status, dump_grads, dump_outputs, expected_error_row,
    independent_fd, paths_of, split_outcome,
};
use crate::correctness::execute::select::select_executor;
use crate::correctness::execute::{CheckRow, accuracy, gradient_state};
use crate::correctness::fused_training::exclusion;
use crate::correctness::{
    CheckKind, CheckStatus, EquivalenceKind, compare, compare_grads, compare_structure,
    compare_values, f32_bytes,
};
use crate::worker::{CaseRequest, EncodedTensor, GradSlot, IsolatedWorker, RunKind};

pub(in crate::correctness) fn run_case(
    workers: (&mut IsolatedWorker, &mut Option<IsolatedWorker>),
    case: &SeedCase,
    authority: (bool, Option<&CertificateAuthority>),
) -> Result<Vec<CheckRow>, ValidationError> {
    let (oracle, certificates) = authority;
    let (candidate, reference) = workers;

    if case
        .scenario
        .starts_with(crate::correctness::seed_families::pow_mixed::PREFIX)
    {
        return super::pow_mixed::execute((candidate, reference.as_mut()), case);
    }
    if crate::correctness::parity_rows::routes(case) {
        return crate::correctness::parity_rows::execute(
            (candidate, reference.as_mut()),
            case,
            oracle,
        );
    }
    if case.scenario.starts_with("dtype_arg_") {
        return super::dtype_arg::execute((candidate, reference.as_mut()), case);
    }
    if case.scenario.starts_with("typed_scatter_") {
        return super::scatter_typed::execute((candidate, reference.as_mut()), case);
    }
    if case.scenario.starts_with("typed_where_") {
        return super::where_typed::execute((candidate, reference.as_mut()), case);
    }
    if case.scenario.starts_with("typed_mask_") || case.scenario.starts_with("density_mask_") {
        return super::masked_typed::execute((candidate, reference.as_mut()), case);
    }
    if case.scenario.starts_with("tracked_view_") {
        return super::tracked_views::execute((candidate, reference.as_mut()), case);
    }
    if case
        .scenario
        .starts_with(crate::correctness::cases::set_index_typed::PREFIX)
    {
        return super::set_index_typed::execute((candidate, reference.as_mut()), case);
    }
    if case.scenario.starts_with("typed_selection_") {
        return super::selection_typed::execute((candidate, reference.as_mut()), case);
    }
    if case.derivative_order == 1
        && matches!(
            case.family.as_str(),
            "stack_host" | "concatenate_host" | "compact_host"
        )
    {
        return super::join_typed::execute((candidate, reference.as_mut()), case);
    }
    if case.family == "rms_norm"
        && case
            .fixture
            .bases()
            .first()
            .is_some_and(|base| matches!(base.dtype(), "c64" | "c128"))
        && case.scenario.starts_with("complex_")
    {
        if case.gap {
            return Ok(gap_rows(case));
        }
        return crate::correctness::conv_edges::execute_complex(
            (candidate, reference.as_mut()),
            case,
            oracle,
        );
    }

    if let Some(rows) = select_executor((&mut *candidate, &mut *reference), case, oracle) {
        return rows.map(|mut rows| {
            if let Some(authority) = certificates {
                for row in &mut rows {
                    if row.kind == CheckKind::Vjp
                        && row.status == CheckStatus::Fail
                        && row.certified.is_none()
                    {
                        row.certified = authority.classify_projection_case(case, &row.evidence);
                    }
                }
            }
            rows
        });
    }

    if case.gap {
        if case.force_path.is_some() {
            return Ok(gap_rows(case));
        }
        let request = CaseRequest::new(
            &case.case_id,
            (case.contract.name(), case.contract.semantic_version()),
            (case.attributes.clone(), case.fixture.encode()?),
        );
        let outcome = candidate.execute(&request)?;
        return Ok(vec![negative_stride_row(case, &paths_of(&outcome))]);
    }

    let fixture = case.fixture.encode()?;
    let mut forward = CaseRequest::new(
        &case.case_id,
        (case.contract.name(), case.contract.semantic_version()),
        (case.attributes.clone(), fixture.clone()),
    );

    if let Some((name, version)) = &case.force_path {
        forward = forward.with_force_path(name, version);
    }

    let candidate_outcome = candidate.execute(&forward)?;
    if case.expected_error {
        if !oracle {
            return Ok(vec![
                CheckRow::new(
                    CheckKind::ExpectedError,
                    CheckStatus::Inconclusive,
                    b"oracle-missing\n".to_vec(),
                )
                .with_paths(paths_of(&candidate_outcome))
                .with_reason(Some("reference oracle unavailable".to_string())),
            ]);
        }
        let reference_outcome = reference
            .as_mut()
            .ok_or_else(|| ValidationError::setup("reference worker missing"))?
            .execute(&forward)?;
        return Ok(vec![expected_error_row(
            case,
            &candidate_outcome,
            &reference_outcome,
        )]);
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

    if case.checks.contains(&CheckKind::HigherOrder) {
        return gradient_state::higher_rows(
            case,
            &candidate_out.outputs,
            reference_out
                .as_ref()
                .map(|output| output.outputs.as_slice()),
        );
    }

    let mut rows = forward_rows(case, &candidate_out, reference_out.as_ref());
    let mut grads_for_oracle = None;
    if let Some(seed) = &case.seed {
        if oracle {
            rows.extend(vjp_rows(
                (candidate, reference),
                (case, certificates),
                (fixture.clone(), seed, &candidate_out.outputs),
            )?);
        }
        grads_for_oracle = Some(accuracy_gradients(
            candidate,
            case,
            (&fixture, seed, &candidate_out.outputs),
        )?);
    }

    let reference_slice = reference_out.as_ref().map(|out| out.outputs.as_slice());
    rows.extend(accuracy::accuracy_rows(
        candidate,
        case,
        &candidate_out.outputs,
        reference_slice,
        grads_for_oracle.as_deref(),
        &forward,
    )?);

    Ok(rows)
}

/// Candidate gradients for the accuracy oracle: one seeded VJP run of the forward case.
fn accuracy_gradients(
    candidate: &mut IsolatedWorker,
    case: &SeedCase,
    body: (&[u8], &[f32], &[EncodedTensor]),
) -> Result<Vec<GradSlot>, ValidationError> {
    let (fixture, seed, outputs) = body;
    let seed_tensor = EncodedTensor::new(
        outputs
            .first()
            .map(|item| item.shape().to_vec())
            .unwrap_or_default(),
        f32_bytes(seed),
    );

    let mut vjp = CaseRequest::new(
        format!("{}-vjp-acc", case.case_id),
        (case.contract.name(), case.contract.semantic_version()),
        (case.attributes.clone(), fixture.to_vec()),
    )
    .with_run_kind(RunKind::Vjp)
    .with_seed(seed_tensor);

    if let Some((name, version)) = &case.force_path {
        vjp = vjp.with_force_path(name, version);
    }
    let candidate_vjp = split_outcome(candidate.execute(&vjp)?)?;

    Ok(candidate_vjp.grads)
}

/// Forward structure, forward value, alias and dispatch rows of one case, in report order.
fn forward_rows(
    case: &SeedCase,
    candidate_out: &SplitOutcome,
    reference_out: Option<&SplitOutcome>,
) -> Vec<CheckRow> {
    let mut rows = Vec::new();
    if let Some(reference_out) = reference_out {
        let dump = dump_outputs(&candidate_out.outputs, &reference_out.outputs);
        if case.checks.contains(&CheckKind::ForwardStructure)
            || case.checks.contains(&CheckKind::ForwardValues)
        {
            let structure = compare_structure(&candidate_out.outputs, &reference_out.outputs);
            if case.checks.contains(&CheckKind::ForwardStructure) {
                rows.push(
                    CheckRow::new(
                        CheckKind::ForwardStructure,
                        structure.status(),
                        dump.clone(),
                    )
                    .with_paths(candidate_out.paths.clone())
                    .with_reason(structure.reason().map(str::to_string))
                    .with_comparison(Some(structure.clone())),
                );
            }
            if case.checks.contains(&CheckKind::ForwardValues) {
                let excluded = exclusion::applies(case);
                let raw = if excluded {
                    exclusion::compare_outputs(
                        case,
                        (&candidate_out.outputs, &reference_out.outputs),
                        case_value_policy(case),
                    )
                } else {
                    compare_values(
                        &candidate_out.outputs,
                        &reference_out.outputs,
                        case_value_policy(case),
                    )
                };
                let raw_status = raw.status();
                let native = crate::correctness::oracle::extrema::native_lane_outputs(case);
                let values = if let Some(expected) = &native {
                    crate::correctness::oracle::extrema::compare_outputs(
                        &reference_out.outputs,
                        expected,
                        &["f32"],
                    )
                } else {
                    raw
                };

                let mut evidence = dump.clone();
                if native.is_some() {
                    evidence.extend_from_slice(format!("DIV-S17.30-amin-amax-zero-sign native_raw_parity={raw_status:?} independent_candidate_check_retained=true\n").as_bytes());
                }
                if excluded {
                    evidence.extend_from_slice(exclusion::EVIDENCE.as_bytes());
                }

                rows.push(
                    CheckRow::new(CheckKind::ForwardValues, values.status(), evidence)
                        .with_paths(candidate_out.paths.clone())
                        .with_reason(values.reason().map(str::to_string))
                        .with_comparison(Some(values)),
                );
            }
        }
    }

    if case.checks.contains(&CheckKind::Alias) {
        rows.push(alias_row(case, &candidate_out.paths));
    }

    if case.checks.contains(&CheckKind::Dispatch) {
        if matches!(case.family.as_str(), "select" | "index" | "unfold") {
            rows.push(super::view_dispatch::row(case, candidate_out));
            return rows;
        }

        let (status, reason) = dispatch_status(case.force_path.as_ref(), &candidate_out.paths);
        let evidence = reason
            .as_deref()
            .unwrap_or("dispatch observed")
            .as_bytes()
            .to_vec();
        rows.push(
            CheckRow::new(CheckKind::Dispatch, status, evidence)
                .with_paths(candidate_out.paths.clone())
                .with_reason(reason),
        );
    }

    rows
}

pub(super) fn vjp_rows(
    workers: (&mut IsolatedWorker, &mut Option<IsolatedWorker>),
    authority: (&SeedCase, Option<&CertificateAuthority>),
    body: (Vec<u8>, &[f32], &[EncodedTensor]),
) -> Result<Vec<CheckRow>, ValidationError> {
    let (case, certificates) = authority;
    let (candidate, reference) = workers;
    let (fixture, seed, outputs) = body;

    let seed_tensor = EncodedTensor::new(
        outputs
            .first()
            .map(|item| item.shape().to_vec())
            .unwrap_or_default(),
        f32_bytes(seed),
    );

    let mut vjp = CaseRequest::new(
        format!("{}-vjp", case.case_id),
        (case.contract.name(), case.contract.semantic_version()),
        (case.attributes.clone(), fixture),
    )
    .with_run_kind(RunKind::Vjp)
    .with_seed(seed_tensor);

    if let Some((name, version)) = &case.force_path {
        vjp = vjp.with_force_path(name, version);
    }

    let candidate_vjp = split_outcome(candidate.execute(&vjp)?)?;
    let reference_vjp = split_outcome(
        reference
            .as_mut()
            .ok_or_else(|| ValidationError::setup("reference worker missing"))?
            .execute(&vjp)?,
    )?;

    if candidate_vjp.grads.len() != case.fixture.tensors().len()
        || reference_vjp.grads.len() != candidate_vjp.grads.len()
    {
        return Err(ValidationError::setup(
            "VJP response must include every requested input gradient slot",
        ));
    }

    let dump = dump_grads(&candidate_vjp.grads, &reference_vjp.grads);
    // A workspace divergence names the gradient slots whose routing is deliberately not
    // the reference's; the independent gradient oracle decides those, so the reference
    // comparison sees the reference's own value in them.
    let mut judged = candidate_vjp.grads.clone();
    if case.equivalence == EquivalenceKind::WorkspaceDivergence.as_str() {
        for &slot in compare::divergent_slots(&case.family) {
            if let (Some(own), Some(theirs)) = (judged.get_mut(slot), reference_vjp.grads.get(slot))
            {
                own.clone_from(theirs);
            }
        }
    }

    let excluded = exclusion::applies(case);
    let vjp = if excluded {
        exclusion::compare_gradients(
            case,
            (&judged, &reference_vjp.grads),
            compare::vjp_policy(&case.family),
        )
    } else {
        compare_grads(
            &judged,
            &reference_vjp.grads,
            compare::vjp_policy(&case.family),
        )
    };

    let certified = certificates.and_then(|authority| {
        authority.classify(
            CertificateCase {
                id: &case.case_id,
                family: &case.family,
                version: case.contract.semantic_version(),
                fixture: &case.fixture,
                attributes: &case.attributes,
                seed,
            },
            (&candidate_vjp.grads, &reference_vjp.grads),
        )
    });

    let vjp_status = vjp.status();
    let vjp_reason = vjp.reason().map(str::to_string);

    let mut evidence = dump.clone();
    if excluded {
        evidence.extend_from_slice(exclusion::EVIDENCE.as_bytes());
    }

    let mut rows = vec![
        CheckRow::new(CheckKind::Vjp, vjp_status, evidence)
            .with_paths(candidate_vjp.paths.clone())
            .with_reason(vjp_reason.clone())
            .with_comparison(Some(vjp))
            .with_certified(certified),
    ];

    rows.extend(gradient_check_rows(
        (case, seed),
        (&candidate_vjp, &reference_vjp),
        dump,
    )?);

    Ok(rows)
}

/// The gradient-state and independent finite-difference rows that follow the VJP row.
fn gradient_check_rows(
    body: (&SeedCase, &[f32]),
    vjps: (&SplitOutcome, &SplitOutcome),
    dump: Vec<u8>,
) -> Result<Vec<CheckRow>, ValidationError> {
    let (case, seed) = body;
    let (candidate_vjp, reference_vjp) = vjps;

    let mut rows = Vec::new();

    if case.checks.contains(&CheckKind::GradientState) {
        let state = gradient_state::compare_state(
            &case.fixture,
            &candidate_vjp.grads,
            &reference_vjp.grads,
        );
        rows.push(
            CheckRow::new(CheckKind::GradientState, state.status(), dump)
                .with_paths(candidate_vjp.paths.clone())
                .with_reason(state.reason().map(str::to_string)),
        );
    }

    if case.checks.contains(&CheckKind::FiniteDifference) {
        let fd = independent_fd(case, &candidate_vjp.grads, seed)?;
        rows.push(
            CheckRow::new(
                CheckKind::FiniteDifference,
                fd,
                b"independent-directions\n".to_vec(),
            )
            .with_reason(
                (fd != CheckStatus::Pass)
                    .then(|| "independent finite-difference directions disagreed".to_string()),
            ),
        );
    }

    Ok(rows)
}

#[cfg(test)]
mod tests;
