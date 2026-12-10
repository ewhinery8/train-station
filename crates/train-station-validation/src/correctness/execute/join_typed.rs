//! Native parity, exact index-map VJP and configuration checks for typed joins.

use crate::ValidationError;
use crate::correctness::cases::SeedCase;
use crate::correctness::cases::join_typed::scenarios;
use crate::correctness::execute::CheckRow;
use crate::correctness::execute::copy_public::{judge_grads, judge_outputs};
use crate::correctness::execute::helpers::split_outcome;
use crate::correctness::oracle::{
    GradBaseline, OracleStatus, enumerate_force_configs_with, run_with_configs,
};
use crate::correctness::{CheckKind, CheckStatus};
use crate::worker::{CaseRequest, IsolatedWorker, RunKind};

pub(super) fn execute(
    workers: (&mut IsolatedWorker, Option<&mut IsolatedWorker>),
    case: &SeedCase,
) -> Result<Vec<CheckRow>, ValidationError> {
    let (candidate, reference) = workers;
    let scenario = scenarios(&case.family)
        .into_iter()
        .find(|scenario| scenario.name == case.scenario)
        .ok_or_else(|| ValidationError::setup("unknown typed join scenario"))?;

    if case.fixture != scenario.fixture()
        || case.attributes != scenario.attributes()
        || case.force_path.is_some()
    {
        return Err(ValidationError::setup(
            "typed join case differs from its scenario",
        ));
    }

    let seed = scenario.seed();
    let request = CaseRequest::new(
        &case.case_id,
        (case.contract.name(), case.contract.semantic_version()),
        (case.attributes.clone(), case.fixture.encode()?),
    )
    .with_run_kind(RunKind::Vjp)
    .with_seed(seed.clone());

    let actual = split_outcome(candidate.execute(&request)?)?;
    let native = reference
        .map(|worker| worker.execute(&request))
        .transpose()?
        .map(split_outcome)
        .transpose()?;

    let expected = scenario.expected_grads();
    let independent = judge_grads(&actual.grads, &expected);
    let expected_output = scenario.expected_output();
    let forward_independent = judge_outputs(&actual.outputs, &expected_output);
    let structure = matches!(actual.outputs.as_slice(), [output]
        if output.shape() == expected_output.shape()
            && output.bytes().len() == expected_output.bytes().len());
    let forward_parity = native
        .as_ref()
        .map(|native| actual.outputs == native.outputs);
    let parity = native
        .as_ref()
        .map(|native| judge_grads(&actual.grads, &native.grads));

    let configs = enumerate_force_configs_with(&case.family, 4, &case.fixture, &case.attributes)?;
    let expected_configs = configs.iter().filter(|config| config.available).count() as u32;
    let invariance = run_with_configs(
        candidate,
        &actual.outputs,
        &request,
        configs,
        Some(GradBaseline {
            slots: &actual.grads,
            seed: &seed,
        }),
    )?;

    let dispatch = actual.paths.iter().any(|path| {
        (path.name() == scenario.path()
            || path.name().starts_with(&format!("{}_", scenario.path())))
            && path.version() == "1.0.0"
    });

    let evidence = format!(
        "{} forward_exact={forward_independent} forward_parity={forward_parity:?} gradient_exact={independent} gradient_parity={parity:?} configs={}\n",
        scenario.name, invariance.configs_compared()
    ).into_bytes();

    Ok(case
        .checks
        .iter()
        .map(|&kind| {
            let verdict = match kind {
                CheckKind::ForwardStructure => Some(structure),
                CheckKind::ForwardValues => forward_parity,
                CheckKind::AccuracyOracle => Some(forward_independent),
                CheckKind::Vjp => parity,
                CheckKind::GradientState | CheckKind::GradientOracle => Some(independent),
                CheckKind::CanonicalInvariance => Some(
                    expected_configs > 0
                        && invariance.configs_compared() == expected_configs
                        && invariance.status() == OracleStatus::Pass,
                ),
                CheckKind::Dispatch => Some(dispatch),
                _ => unreachable!("typed join checks"),
            };
            let status = match verdict {
                Some(true) => CheckStatus::Pass,
                Some(false) => CheckStatus::Fail,
                None => CheckStatus::Inconclusive,
            };
            CheckRow::new(kind, status, evidence.clone())
                .with_paths(actual.paths.clone())
                .with_reason((status != CheckStatus::Pass).then(|| {
                    "typed join output, gradient, dispatch mismatch or missing reference".into()
                }))
        })
        .collect())
}
