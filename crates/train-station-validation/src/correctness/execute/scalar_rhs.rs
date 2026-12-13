//! Exact typed scalar-overload parity, seeded adjoints and available dispatch configurations.

use crate::ValidationError;
use crate::correctness::execute::CheckRow;
use crate::correctness::execute::helpers::{SplitOutcome, expected_error_row, split_outcome};
use crate::correctness::oracle::{GradBaseline, InvarianceReport, OracleStatus, run_with_configs};
use crate::correctness::scalar_rhs::{Scenario, same, scenarios};
use crate::correctness::{CheckKind, CheckStatus, SeedCase};
use crate::worker::{CaseRequest, GradSlot, IsolatedWorker, RunKind, WorkerOutcome};

pub(super) fn execute(
    (candidate, reference): (&mut IsolatedWorker, Option<&mut IsolatedWorker>),
    case: &SeedCase,
    oracle: bool,
) -> Result<Vec<CheckRow>, ValidationError> {
    let scenario = scenarios(&case.family)
        .into_iter()
        .find(|scenario| scenario.name() == case.scenario)
        .ok_or_else(|| ValidationError::setup("unknown scalar-overload case"))?;

    if scenario.fixture() != case.fixture
        || case.attributes != scenario.attributes()
        || case.derivative_order != u32::from(scenario.gradient)
        || case.force_path.is_some()
    {
        return Err(ValidationError::setup(
            "scalar overload differs from its scenario",
        ));
    }

    let mut request = CaseRequest::new(
        &case.case_id,
        (case.contract.name(), case.contract.semantic_version()),
        (case.attributes.clone(), case.fixture.encode()?),
    );
    let seed = scenario.gradient.then(|| scenario.seed());
    if let Some(seed) = &seed {
        request = request.with_run_kind(RunKind::Vjp).with_seed(seed.clone());
    }

    let actual = candidate.execute(&request)?;
    let native = if scenario.has_reference() && oracle {
        reference
            .map(|worker| worker.execute(&request))
            .transpose()?
    } else {
        None
    };

    if scenario.error().is_some() {
        if let Some(native) = native {
            return Ok(vec![expected_error_row(case, &actual, &native)]);
        }
        let holds = matches!(&actual, WorkerOutcome::Failure { kind: crate::ValidationErrorKind::Operation, operation_kind, mutation_atomic: true, .. } if *operation_kind == scenario.error());
        return Ok(vec![CheckRow::new(
            CheckKind::ExpectedError,
            if holds {
                CheckStatus::Pass
            } else {
                CheckStatus::Fail
            },
            b"scalar typed error\n".to_vec(),
        )]);
    }

    let actual = split_outcome(actual)?;
    let native = native.map(split_outcome).transpose()?;

    let invariance = run_with_configs(
        candidate,
        &actual.outputs,
        &request,
        scenario.configs(),
        seed.as_ref().map(|seed| GradBaseline {
            slots: &actual.grads,
            seed,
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
    let independent = matches!(actual.outputs.as_slice(), [output] if same(scenario.result_dtype(), output, &expected));

    let expected_gradients = if scenario.gradient {
        scenario.gradients()
    } else {
        Vec::new()
    };
    let gradient =
        !scenario.gradient || same_gradients(scenario.dtype, &actual.grads, &expected_gradients);
    let parity = native.as_ref().map(|native| matches!((actual.outputs.as_slice(), native.outputs.as_slice()), ([ours], [theirs]) if same(scenario.result_dtype(), ours, theirs)));

    let gradient_parity = native
        .as_ref()
        .map(|native| same_gradients(scenario.dtype, &actual.grads, &native.grads));
    let structure = matches!(actual.outputs.as_slice(), [output] if output.shape() == expected.shape() && output.bytes().len() == expected.bytes().len());

    let evidence = format!("scalar={} dtype={} layout={} rhs={:?} independent={independent} parity={parity:?} gradient={gradient} gradient_parity={gradient_parity:?} configs={} hardware_deferred={}\n", scenario.family, scenario.dtype, scenario.layout, scenario.typed_scalar(), invariance.configs_compared(), invariance.hardware_deferred()).into_bytes();

    case.checks.iter().map(|&kind| {
        let verdict = match kind {
            CheckKind::ForwardStructure => Some(structure), CheckKind::ForwardValues => parity,
            CheckKind::AccuracyOracle => Some(independent), CheckKind::Vjp => gradient_parity,
            CheckKind::GradientState | CheckKind::GradientOracle => Some(gradient),
            CheckKind::CanonicalInvariance => Some(invariance.configs_compared() > 0 && invariance.status() == OracleStatus::Pass),
            _ => unreachable!("scalar-overload check set"),
        };
        let status = match verdict { Some(true) => CheckStatus::Pass, Some(false) => CheckStatus::Fail, None => CheckStatus::Inconclusive };
        CheckRow::new(kind, status, evidence.clone()).with_paths(actual.paths.clone()).with_reason((status != CheckStatus::Pass).then(|| "scalar-overload value/gradient/configuration mismatch or missing native evidence".into()))
    }).collect()
}

fn same_gradients(dtype: &str, actual: &[GradSlot], expected: &[GradSlot]) -> bool {
    actual.len() == expected.len()
        && actual
            .iter()
            .zip(expected)
            .all(|(left, right)| match (left, right) {
                (GradSlot::Unused, GradSlot::Unused) => true,
                (GradSlot::Defined(left), GradSlot::Defined(right)) => same(dtype, left, right),
                _ => false,
            })
}
