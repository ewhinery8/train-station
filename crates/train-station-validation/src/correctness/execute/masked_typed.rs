//! Typed masked selection, assignment and scatter: native and independent byte checks.

use crate::ValidationError;
use crate::correctness::cases::SeedCase;
use crate::correctness::execute::CheckRow;
use crate::correctness::execute::copy_public::{judge_grads, judge_outputs};
use crate::correctness::execute::helpers::split_outcome;
use crate::correctness::gather_mask_matrix::masked_scenarios;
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
    let scenario = masked_scenarios(&case.family)
        .into_iter()
        .find(|scenario| scenario.name() == case.scenario)
        .ok_or_else(|| ValidationError::setup("unknown typed masked scenario"))?;

    if case.fixture != scenario.fixture()
        || case.attributes != scenario.attributes()
        || case.force_path.is_some()
    {
        return Err(ValidationError::setup(
            "typed masked case differs from its scenario",
        ));
    }

    let mut request = CaseRequest::new(
        &case.case_id,
        (case.contract.name(), case.contract.semantic_version()),
        (case.attributes.clone(), case.fixture.encode()?),
    );

    let seed = scenario.gradient().then(|| scenario.seed());
    if let Some(seed) = &seed {
        request = request.with_run_kind(RunKind::Vjp).with_seed(seed.clone());
    }

    let actual = split_outcome(candidate.execute(&request)?)?;
    let native = if scenario.has_reference() {
        reference
            .map(|worker| worker.execute(&request))
            .transpose()?
            .map(split_outcome)
            .transpose()?
    } else {
        None
    };

    let expected_output = scenario.expected_output();
    let forward_independent = judge_outputs(&actual.outputs, &expected_output);
    let independent =
        !scenario.gradient() || judge_grads(&actual.grads, &scenario.expected_grads());
    let structure = matches!(actual.outputs.as_slice(), [output]
        if output.shape() == expected_output.shape() && output.bytes().len() == expected_output.bytes().len());
    let forward_parity = native
        .as_ref()
        .map(|native| actual.outputs == native.outputs);
    let parity = native
        .as_ref()
        .map(|native| judge_grads(&actual.grads, &native.grads));

    let configurations = enumerate_force_configs_with(
        &case.family,
        if cfg!(feature = "parallel") { 4 } else { 1 },
        &case.fixture,
        &case.attributes,
    )?;
    let required_configurations = configurations
        .iter()
        .filter(|configuration| configuration.available)
        .count() as u32;

    let invariance = run_with_configs(
        candidate,
        &actual.outputs,
        &request,
        configurations,
        seed.as_ref().map(|seed| GradBaseline {
            slots: &actual.grads,
            seed,
        }),
    )?;

    // The default dispatch may select a specialist registered beside the scalar body.
    let dispatch = scenario.expected_output().bytes().is_empty()
        || actual.paths.iter().any(|path| {
            path.version() == "1.0.0"
                && path
                    .name()
                    .strip_prefix(scenario.path())
                    .is_some_and(|rest| rest.is_empty() || rest.starts_with('_'))
        });

    let evidence = format!("{} byte_exact={forward_independent} gradient_exact={independent} native={forward_parity:?}/{parity:?} configs={}\n", scenario.name(), invariance.configs_compared()).into_bytes();
    Ok(case
        .checks
        .iter()
        .map(|&kind| {
            let verdict = match kind {
                CheckKind::ForwardStructure => Some(structure),
                CheckKind::ForwardValues => {
                    if scenario.has_reference() {
                        forward_parity
                    } else {
                        Some(forward_independent)
                    }
                }
                CheckKind::AccuracyOracle => Some(forward_independent),
                CheckKind::Vjp => parity,
                CheckKind::GradientState | CheckKind::GradientOracle => Some(independent),
                CheckKind::CanonicalInvariance => Some(
                    required_configurations > 0
                        && invariance.configs_compared() == required_configurations
                        && invariance.status() == OracleStatus::Pass,
                ),
                CheckKind::Dispatch => Some(dispatch),
                _ => unreachable!("typed masked checks"),
            };
            let status = match verdict {
                Some(true) => CheckStatus::Pass,
                Some(false) => CheckStatus::Fail,
                None => CheckStatus::Inconclusive,
            };
            CheckRow::new(kind, status, evidence.clone())
                .with_paths(actual.paths.clone())
                .with_reason(
                    (status != CheckStatus::Pass)
                        .then(|| "typed masked mismatch or missing native reference".into()),
                )
        })
        .collect())
}

#[test]
fn typed_masked_gradient_checker_rejects_an_injected_fault() {
    use crate::correctness::gather_mask_matrix::masked_dtype_scenarios;
    use crate::worker::{EncodedTensor, GradSlot};

    for scenario in masked_dtype_scenarios("")
        .into_iter()
        .filter(|scenario| scenario.gradient() && scenario.count == 17)
    {
        let expected = scenario.expected_grads();
        assert!(judge_grads(&expected, &expected));
        let mut altered = expected.clone();
        let GradSlot::Defined(first) = &expected[0] else {
            panic!("target gradient expected")
        };
        let mut bytes = first.bytes().to_vec();
        bytes[0] ^= 1;
        altered[0] = GradSlot::Defined(EncodedTensor::new(first.shape().to_vec(), bytes));
        assert!(!judge_grads(&altered, &expected));
    }
}
