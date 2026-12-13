//! Typed fused arithmetic native parity, independent dyadic adjoints and configuration checks.

use crate::ValidationError;
use crate::correctness::execute::CheckRow;
use crate::correctness::execute::helpers::{SplitOutcome, split_outcome};
use crate::correctness::oracle::{GradBaseline, InvarianceReport, OracleStatus, run_invariance};
use crate::correctness::ternary_typed::{Scenario, same, same_gradients, scenario_for};
use crate::correctness::{CheckKind, CheckStatus, SeedCase};
use crate::worker::{CaseRequest, IsolatedWorker, RunKind};

pub(super) fn execute(
    (candidate, reference): (&mut IsolatedWorker, Option<&mut IsolatedWorker>),
    case: &SeedCase,
    oracle: bool,
) -> Result<Vec<CheckRow>, ValidationError> {
    let scenario =
        scenario_for(case).ok_or_else(|| ValidationError::setup("unknown typed optimizer case"))?;

    if scenario.fixture() != case.fixture
        || !case.attributes.is_empty()
        || case.force_path.is_some()
        || case.expected_error
        || case.gap
        || case.seed.is_some()
        || case.seed_wide.is_some()
    {
        return Err(ValidationError::setup(
            "typed optimizer case differs from its scenario",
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
    let native = if oracle {
        reference
            .map(|worker| worker.execute(&request))
            .transpose()?
            .map(split_outcome)
            .transpose()?
    } else {
        None
    };

    let invariance = run_invariance(
        candidate,
        &actual.outputs,
        &request,
        &case.family,
        std::thread::available_parallelism()
            .map(|count| count.get() as u32)
            .unwrap_or(1),
        scenario.gradient.then_some(GradBaseline {
            slots: &actual.grads,
            seed: &seed,
        }),
    )?;

    Ok(rows((case, scenario), (actual, native), invariance))
}

fn rows(
    (case, scenario): (&SeedCase, Scenario),
    (actual, native): (SplitOutcome, Option<SplitOutcome>),
    invariance: InvarianceReport,
) -> Vec<CheckRow> {
    let expected = scenario.expected();
    let independent =
        matches!(actual.outputs.as_slice(), [output] if same(scenario.dtype, output, &expected));
    let gradients =
        !scenario.gradient || same_gradients(scenario.dtype, &actual.grads, &scenario.gradients());
    let raw_parity = native
        .as_ref()
        .map(|native| compare_outputs(scenario, &actual, native));
    let parity = native.as_ref().map(|native| {
        if scenario.native_lerp_path_conflict() {
            matches!(native.outputs.as_slice(), [output] if scenario.native_output_matches(output))
        } else {
            compare_outputs(scenario, &actual, native)
        }
    });

    let gradient_parity = native
        .as_ref()
        .map(|native| same_gradients(scenario.dtype, &actual.grads, &native.grads));
    let structure = matches!(actual.outputs.as_slice(), [output] if output.shape() == expected.shape()
        && output.bytes().len() == expected.bytes().len());

    let evidence = format!("typed_optimizer={} dtype={} layout={} order={} independent={independent} gradients={gradients} native={parity:?} native_raw_parity={raw_parity:?} native_path_divergence={} native_gradients={gradient_parity:?} configurations={} hardware_deferred={}\n",
        scenario.family, scenario.dtype, scenario.layout, u8::from(scenario.gradient), scenario.native_lerp_path_conflict(), invariance.configs_compared(), invariance.hardware_deferred()).into_bytes();

    case.checks
        .iter()
        .map(|&kind| {
            let valid = match kind {
                CheckKind::ForwardStructure => Some(structure),
                CheckKind::ForwardValues => parity,
                CheckKind::AccuracyOracle => Some(independent),
                CheckKind::Vjp => gradient_parity,
                CheckKind::GradientState | CheckKind::GradientOracle => Some(gradients),
                CheckKind::CanonicalInvariance => Some(
                    invariance.configs_compared() > 0 && invariance.status() == OracleStatus::Pass,
                ),
                _ => unreachable!("typed optimizer check set"),
            };
            let status = match valid {
                Some(true) => CheckStatus::Pass,
                Some(false) => CheckStatus::Fail,
                None => CheckStatus::Inconclusive,
            };
            CheckRow::new(kind, status, evidence.clone())
                .with_paths(actual.paths.clone())
                .with_reason((status != CheckStatus::Pass).then(|| {
                    "typed optimizer native, independent oracle or configuration check failed"
                        .into()
                }))
        })
        .collect()
}

fn compare_outputs(scenario: Scenario, actual: &SplitOutcome, native: &SplitOutcome) -> bool {
    matches!((actual.outputs.as_slice(), native.outputs.as_slice()), ([ours], [theirs]) if same(scenario.dtype, ours, theirs))
}
