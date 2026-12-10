//! `dtype=` argument parity, independent oracle and forced dtype-kernel invariance (S17.33).

use crate::ValidationError;
use crate::correctness::cases::SeedCase;
use crate::correctness::cases::dtype_arg::{DtypeArg, close, close_grads, decode, scenarios};
use crate::correctness::execute::CheckRow;
use crate::correctness::execute::helpers::split_outcome;
use crate::correctness::oracle::{ForceConfig, GradBaseline, OracleStatus, run_with_configs};
use crate::correctness::{CheckKind, CheckStatus};
use crate::worker::{CaseRequest, EncodedTensor, IsolatedWorker, RunKind};

/// Whether `outputs` is one tensor of the scenario's shape within its stated tolerance of `expected`.
fn values_close(scenario: &DtypeArg, outputs: &[EncodedTensor], expected: &[f64]) -> bool {
    let [output] = outputs else {
        return false;
    };
    output.shape() == scenario.output_shape()
        && close(
            scenario.result_dtype(),
            (&decode(scenario.result_dtype(), output.bytes()), expected),
            scenario.tolerance(),
        )
}

pub(super) fn execute(
    (candidate, reference): (&mut IsolatedWorker, Option<&mut IsolatedWorker>),
    case: &SeedCase,
) -> Result<Vec<CheckRow>, ValidationError> {
    let scenario = scenarios(&case.family)
        .into_iter()
        .find(|scenario| scenario.name() == case.scenario)
        .ok_or_else(|| ValidationError::setup("unknown dtype argument scenario"))?;

    if scenario.fixture() != case.fixture
        || case.attributes != scenario.attributes()
        || case.force_path.is_some()
    {
        return Err(ValidationError::setup(
            "dtype argument case differs from its scenario",
        ));
    }

    let mut request = CaseRequest::new(
        &case.case_id,
        (case.contract.name(), case.contract.semantic_version()),
        (case.attributes.clone(), case.fixture.encode()?),
    );
    let seed = scenario.seed();

    if scenario.gradient {
        request = request.with_run_kind(RunKind::Vjp).with_seed(seed.clone());
    }

    let actual = split_outcome(candidate.execute(&request)?)?;
    let native = reference
        .map(|worker| worker.execute(&request))
        .transpose()?
        .map(split_outcome)
        .transpose()?;

    let expected = scenario.expected();
    // LibTorch reduces in its own tree: parity allows two epsilons beyond the family tolerance.
    let independent = values_close(&scenario, &actual.outputs, &expected);

    let parity = native.as_ref().map(|native| {
        let [output] = native.outputs.as_slice() else {
            return false;
        };
        output.shape() == scenario.output_shape()
            && close(
                scenario.result_dtype(),
                (
                    &decode(scenario.result_dtype(), output.bytes()),
                    &decode(scenario.result_dtype(), actual_bytes(&actual.outputs)),
                ),
                scenario.tolerance().max(2.0),
            )
    });

    let expected_grads = scenario.gradients();
    let gradient = !scenario.gradient || close_grads(&scenario, &actual.grads, &expected_grads);
    let gradient_parity = native
        .as_ref()
        .map(|native| !scenario.gradient || close_grads(&scenario, &actual.grads, &native.grads));

    let invariance = run_with_configs(
        candidate,
        &actual.outputs,
        &request,
        vec![ForceConfig::path(scenario.path(), "1.0.0", true)],
        scenario.gradient.then_some(GradBaseline {
            slots: &actual.grads,
            seed: &seed,
        }),
    )?;

    let structure = matches!(actual.outputs.as_slice(), [output]
        if output.shape() == scenario.output_shape()
            && output.bytes().len() == scenario.forward().bytes().len());
    let dispatch = actual
        .paths
        .iter()
        .any(|path| path.name() == scenario.path());

    let evidence = format!(
        "{} oracle={independent} parity={parity:?} gradient_oracle={gradient} gradient_parity={gradient_parity:?} configs={}\n",
        scenario.name(),
        invariance.configs_compared()
    )
    .into_bytes();

    Ok(case
        .checks
        .iter()
        .map(|&kind| {
            let verdict = match kind {
                CheckKind::ForwardStructure => Some(structure),
                CheckKind::ForwardValues => parity,
                CheckKind::AccuracyOracle => Some(independent),
                CheckKind::Vjp => gradient_parity,
                CheckKind::GradientState | CheckKind::GradientOracle => Some(gradient),
                CheckKind::CanonicalInvariance => Some(
                    invariance.configs_compared() == 1 && invariance.status() == OracleStatus::Pass,
                ),
                CheckKind::Dispatch => Some(dispatch),
                _ => unreachable!("dtype argument check set"),
            };
            let status = match verdict {
                Some(true) => CheckStatus::Pass,
                Some(false) => CheckStatus::Fail,
                None => CheckStatus::Inconclusive,
            };
            CheckRow::new(kind, status, evidence.clone())
                .with_paths(actual.paths.clone())
                .with_reason((status != CheckStatus::Pass).then(|| {
                    "dtype argument value, gradient or dispatch mismatch, or missing reference"
                        .into()
                }))
        })
        .collect())
}

fn actual_bytes(outputs: &[EncodedTensor]) -> &[u8] {
    outputs.first().map_or(&[], EncodedTensor::bytes)
}
