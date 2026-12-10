//! Typed scatter parity, source-map oracle and forced default-body invariance.

use crate::ValidationError;
use crate::correctness::cases::SeedCase;
use crate::correctness::cases::scatter_typed::typed_scenarios;
use crate::correctness::execute::CheckRow;
use crate::correctness::execute::copy_public::{judge_grads, judge_outputs};
use crate::correctness::execute::helpers::split_outcome;
use crate::correctness::oracle::{ForceConfig, GradBaseline, OracleStatus, run_with_configs};
use crate::correctness::{CheckKind, CheckStatus};
use crate::worker::{CaseRequest, IsolatedWorker, RunKind};

pub(super) fn execute(
    (candidate, reference): (&mut IsolatedWorker, Option<&mut IsolatedWorker>),
    case: &SeedCase,
) -> Result<Vec<CheckRow>, ValidationError> {
    let scenario = typed_scenarios(&case.family)
        .into_iter()
        .find(|scenario| scenario.name() == case.scenario)
        .ok_or_else(|| ValidationError::setup("unknown typed scatter scenario"))?;

    if scenario.fixture() != case.fixture
        || case.attributes != 0i64.to_le_bytes()
        || case.force_path.is_some()
    {
        return Err(ValidationError::setup(
            "typed scatter differs from its scenario",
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

    let actual = candidate.execute(&request)?;
    let native = if scenario.has_reference() {
        reference
            .map(|worker| worker.execute(&request))
            .transpose()?
    } else {
        None
    };

    let actual = split_outcome(actual)?;
    let native = native.map(split_outcome).transpose()?;

    let output = scenario.forward();
    let independent = judge_outputs(&actual.outputs, &output);
    let expected_grads = scenario.gradient.then(|| scenario.gradients());
    let gradient = expected_grads
        .as_ref()
        .is_none_or(|expected| judge_grads(&actual.grads, expected));
    let recopy_divergence = scenario.has_bfloat16_recopy_divergence();
    let parity = native.as_ref().map(|native| {
        if recopy_divergence {
            independent && scenario.judge_native_outputs(&native.outputs, &output)
        } else {
            actual.outputs == native.outputs
        }
    });
    let gradient_parity = native
        .as_ref()
        .map(|native| judge_grads(&actual.grads, &native.grads));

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

    let structure = matches!(actual.outputs.as_slice(), [actual]
        if actual.shape() == output.shape() && actual.bytes().len() == output.bytes().len());

    let dispatch = actual
        .paths
        .iter()
        .any(|path| path.name() == scenario.path());

    let evidence = format!("{} exact={independent} parity={parity:?} gradient_exact={gradient} gradient_parity={gradient_parity:?} DIV-scatter-last-writer={} DIV-scatter-bfloat16-recopy={recopy_divergence} configs={}\n",
        scenario.name(), scenario.gradient && scenario.family == "scatter" && scenario.layout == "duplicates", invariance.configs_compared()).into_bytes();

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
                _ => unreachable!("typed scatter check set"),
            };
            let status = match verdict {
                Some(true) => CheckStatus::Pass,
                Some(false) => CheckStatus::Fail,
                None => CheckStatus::Inconclusive,
            };
            CheckRow::new(kind, status, evidence.clone())
                .with_paths(actual.paths.clone())
                .with_reason(
                    (status != CheckStatus::Pass).then(|| {
                        "typed scatter byte/gradient mismatch or missing reference".into()
                    }),
                )
        })
        .collect())
}
