//! Typed snapshot-assignment parity against LibTorch and the marker-map oracle.

use crate::ValidationError;
use crate::correctness::cases::SeedCase;
use crate::correctness::cases::set_index_typed::scenarios;
use crate::correctness::execute::CheckRow;
use crate::correctness::execute::copy_public::{judge_grads, judge_outputs};
use crate::correctness::execute::helpers::split_outcome;
use crate::correctness::{CheckKind, CheckStatus};
use crate::worker::{CaseRequest, GradSlot, IsolatedWorker, RunKind};

pub(super) fn execute(
    (candidate, reference): (&mut IsolatedWorker, Option<&mut IsolatedWorker>),
    case: &SeedCase,
) -> Result<Vec<CheckRow>, ValidationError> {
    let scenario = scenarios()
        .into_iter()
        .find(|scenario| scenario.name == case.scenario)
        .ok_or_else(|| ValidationError::setup("unknown typed set_index scenario"))?;

    if case.fixture != scenario.fixture()
        || case.attributes != scenario.attributes()
        || case.force_path.is_some()
    {
        return Err(ValidationError::setup(
            "typed set_index case differs from its scenario",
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
        request = request.with_run_kind(RunKind::Vjp).with_seed(seed);
    }

    let actual = split_outcome(candidate.execute(&request)?)?;
    let native = reference
        .map(|worker| worker.execute(&request))
        .transpose()?
        .map(split_outcome)
        .transpose()?;

    let output = scenario.expected_output();
    let grads = scenario.expected_grads();
    let forward_exact = judge_outputs(&actual.outputs, &output);
    let gradient_exact = gradient && judge_grads(&actual.grads, &grads);

    let state = matches!(
        (actual.grads.as_slice(), grads.as_slice()),
        ([GradSlot::Defined(dest), GradSlot::Defined(value)],
         [GradSlot::Defined(want_dest), GradSlot::Defined(want_value)])
            if dest.shape() == want_dest.shape()
                && dest.bytes().len() == want_dest.bytes().len()
                && value.shape() == want_value.shape()
                && value.bytes().len() == want_value.bytes().len()
    );

    let evidence = format!(
        "{} dtype={} forward_exact={forward_exact} gradient_exact={gradient_exact}\n",
        scenario.name, scenario.dtype
    )
    .into_bytes();

    Ok(case
        .checks
        .iter()
        .map(|&kind| {
            let verdict = match kind {
                CheckKind::ForwardStructure => Some(matches!(actual.outputs.as_slice(), [actual]
                    if actual.shape() == output.shape()
                        && actual.bytes().len() == output.bytes().len())),
                CheckKind::ForwardValues => native
                    .as_ref()
                    .map(|native| actual.outputs == native.outputs),
                CheckKind::AccuracyOracle => Some(forward_exact),
                CheckKind::Vjp => native
                    .as_ref()
                    .map(|native| judge_grads(&actual.grads, &native.grads)),
                CheckKind::GradientState => Some(state),
                CheckKind::GradientOracle => Some(gradient_exact),
                _ => unreachable!("typed set_index checks"),
            };
            let status = match verdict {
                Some(true) => CheckStatus::Pass,
                Some(false) => CheckStatus::Fail,
                None => CheckStatus::Inconclusive,
            };
            CheckRow::new(kind, status, evidence.clone())
                .with_paths(actual.paths.clone())
                .with_reason((status != CheckStatus::Pass).then(|| {
                    "typed set_index byte/gradient mismatch or missing native reference".into()
                }))
        })
        .collect())
}
