//! Typed structural parity bypasses the generic F32 seed and value codecs.

use crate::ValidationError;
use crate::correctness::cases::{SeedCase, tracked_views::scenarios};
use crate::correctness::execute::CheckRow;
use crate::correctness::execute::copy_public::{judge_grads, judge_outputs};
use crate::correctness::execute::helpers::split_outcome;
use crate::correctness::oracle::tracked_views;
use crate::correctness::{CheckKind, CheckStatus};
use crate::worker::{CaseRequest, GradSlot, IsolatedWorker, RunKind};

#[cfg(test)]
mod tests;

pub(super) fn execute(
    workers: (&mut IsolatedWorker, Option<&mut IsolatedWorker>),
    case: &SeedCase,
) -> Result<Vec<CheckRow>, ValidationError> {
    let (candidate, reference) = workers;
    let scenario = scenarios(&case.family)
        .into_iter()
        .find(|scenario| scenario.name == case.scenario)
        .ok_or_else(|| ValidationError::setup("unknown tracked-view scenario"))?;

    if case.fixture != scenario.fixture()
        || case.attributes != scenario.attributes()
        || case.force_path.is_some()
    {
        return Err(ValidationError::setup(
            "tracked-view case differs from its scenario",
        ));
    }

    let gradient = case.derivative_order == 1;
    let seed = scenario.seed();

    let mut request = CaseRequest::new(
        &case.case_id,
        (case.contract.name(), case.contract.semantic_version()),
        (case.attributes.clone(), case.fixture.encode()?),
    );

    if gradient {
        request = request.with_run_kind(RunKind::Vjp).with_seed(seed.clone());
    }

    let actual = split_outcome(candidate.execute(&request)?)?;
    // I128 and U128 have no LibTorch scalar type: the exact oracle answers alone.
    let native = reference
        .filter(|_| scenario.has_reference())
        .map(|worker| worker.execute(&request))
        .transpose()?
        .map(split_outcome)
        .transpose()?;

    let output = tracked_views::output(&case.fixture, scenario.oracle_family(), &case.attributes);
    let gradients = if gradient {
        tracked_views::gradients(
            &case.fixture,
            scenario.oracle_family(),
            (&case.attributes, &seed),
        )
    } else {
        Vec::new()
    };

    let forward_exact = judge_outputs(&actual.outputs, &output);
    let gradient_exact = gradient && judge_grads(&actual.grads, &gradients);

    let state = matches!((actual.grads.as_slice(), gradients.as_slice()), ([GradSlot::Defined(actual)], [GradSlot::Defined(expected)]) if actual.shape() == expected.shape() && actual.bytes().len() == expected.bytes().len());

    let evidence = format!("{} dtype={} forward_exact={forward_exact} gradient_exact={gradient_exact} half_staged_add_fixture={}\n", scenario.name, scenario.dtype, scenario.cancellation).into_bytes();

    Ok(case.checks.iter().map(|&kind| {
        let verdict = match kind {
            CheckKind::ForwardStructure => Some(matches!(actual.outputs.as_slice(), [actual] if actual.shape() == output.shape() && actual.bytes().len() == output.bytes().len())),
            CheckKind::ForwardValues => native.as_ref().map(|native| actual.outputs == native.outputs),
            CheckKind::AccuracyOracle => Some(forward_exact),
            CheckKind::Vjp => native.as_ref().map(|native| judge_grads(&actual.grads, &native.grads)),
            CheckKind::GradientState => Some(state),
            CheckKind::GradientOracle => Some(gradient_exact),
            _ => unreachable!("tracked-view checks"),
        };
        let status = match verdict {Some(true) => CheckStatus::Pass, Some(false) => CheckStatus::Fail, None => CheckStatus::Inconclusive};
        CheckRow::new(kind, status, evidence.clone()).with_paths(actual.paths.clone()).with_reason((status != CheckStatus::Pass).then(|| {
            if scenario.cancellation && kind == CheckKind::Vjp {"half unfold differs from the stable pinned staged-add adjoint".into()}
            else {"typed view shape/value/gradient mismatch or missing native reference".into()}
        }))
    }).collect())
}
