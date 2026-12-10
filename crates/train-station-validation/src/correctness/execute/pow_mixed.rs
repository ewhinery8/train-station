//! The existing tensor-power recipe with typed mixed operands and seeded cast adjoints.

use crate::ValidationError;
use crate::correctness::execute::CheckRow;
use crate::correctness::execute::helpers::split_outcome;
use crate::correctness::oracle::{ForceConfig, GradBaseline, OracleStatus, run_with_configs};
use crate::correctness::seed_families::pow_mixed::scenarios;
use crate::correctness::{CheckKind, CheckStatus, SeedCase};
use crate::worker::{CaseRequest, IsolatedWorker, RunKind};

pub(super) fn execute(
    (candidate, reference): (&mut IsolatedWorker, Option<&mut IsolatedWorker>),
    case: &SeedCase,
) -> Result<Vec<CheckRow>, ValidationError> {
    let scenario = scenarios()
        .into_iter()
        .find(|scenario| scenario.case().case_id == case.case_id)
        .ok_or_else(|| ValidationError::setup("unknown mixed pow fixture"))?;
    let intended = scenario.case();

    if case.fixture != intended.fixture
        || case.attributes != intended.attributes
        || case.obligation_ids != intended.obligation_ids
        || case.force_path.is_some()
    {
        return Err(ValidationError::setup(
            "mixed pow case differs from its fixture",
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
    let independent =
        matches!(actual.outputs.as_slice(), [output] if scenario.output_valid(output));
    let gradient = !scenario.gradient || scenario.gradients_valid(&actual.grads);
    let parity = native.as_ref().map(|native| {
        matches!((actual.outputs.as_slice(), native.outputs.as_slice()), ([actual], [native]) if same(scenario.dtype(), (actual, native), false))
    });
    let native_gradient =
        native.as_ref().map(|native| {
            actual.grads.len() == native.grads.len()
                && actual.grads.iter().zip(&native.grads).enumerate().all(
                    |(slot, (actual, native))| match (actual, native) {
                        (crate::worker::GradSlot::Unused, crate::worker::GradSlot::Unused) => true,
                        (
                            crate::worker::GradSlot::Defined(actual),
                            crate::worker::GradSlot::Defined(native),
                        ) => same(scenario.dtypes[slot], (actual, native), true),
                        _ => false,
                    },
                )
        });

    let configs = [1, if cfg!(feature = "parallel") { 4 } else { 1 }]
        .into_iter()
        .map(|workers| {
            let mut config = ForceConfig::path("pow_mixed_cpu_portable", "1.0.0", true);
            config.workers = Some(workers);
            config
        })
        .collect();

    let invariance = run_with_configs(
        candidate,
        &actual.outputs,
        &request,
        configs,
        scenario.gradient.then_some(GradBaseline {
            slots: &actual.grads,
            seed: &seed,
        }),
    )?;

    let evidence = format!("mixed_pow={} output={} independent={independent} gradient={gradient} native={parity:?} native_gradient={native_gradient:?} configurations={} mismatches={}\n",
        scenario.name(), scenario.dtype(), invariance.configs_compared(), invariance.bitwise_mismatches()).into_bytes();

    Ok(case.checks.iter().map(|&kind| {
        let valid = match kind {
            CheckKind::ForwardStructure => Some(matches!(actual.outputs.as_slice(), [output] if output.shape() == scenario.output_shape()
                && output.bytes().len() == scenario.seed().bytes().len())),
            CheckKind::ForwardValues => parity,
            CheckKind::AccuracyOracle => Some(independent),
            CheckKind::Vjp => native_gradient,
            CheckKind::GradientState | CheckKind::GradientOracle => Some(gradient),
            CheckKind::CanonicalInvariance => Some(invariance.configs_compared() > 0 && invariance.status() == OracleStatus::Pass),
            _ => unreachable!("mixed pow checks"),
        };
        let status = match valid { Some(true) => CheckStatus::Pass, Some(false) => CheckStatus::Fail, None => CheckStatus::Inconclusive };
        CheckRow::new(kind, status, evidence.clone()).with_paths(actual.paths.clone())
            .with_reason((status != CheckStatus::Pass).then(|| "mixed pow typed native/oracle/configuration gate".into()))
    }).collect())
}

fn same(
    dtype: &str,
    (actual, native): (&crate::worker::EncodedTensor, &crate::worker::EncodedTensor),
    gradient: bool,
) -> bool {
    if actual.shape() != native.shape() || actual.bytes().len() != native.bytes().len() {
        return false;
    }

    if dtype == "f32" {
        return actual
            .bytes()
            .as_chunks::<4>()
            .0
            .iter()
            .zip(native.bytes().as_chunks::<4>().0)
            .all(|(&actual, &native)| {
                crate::correctness::oracle::ulp_distance(
                    f32::from_le_bytes(actual),
                    f32::from_le_bytes(native),
                    crate::correctness::oracle::SignedZeroRule::Exact,
                )
                .is_some_and(|distance| distance <= 3)
            });
    }

    crate::correctness::compare_wide::compare_wide_values(
        std::slice::from_ref(actual),
        std::slice::from_ref(native),
        if gradient {
            crate::correctness::compare_wide::WidePolicy::REDUCTION
        } else {
            crate::correctness::compare_wide::WidePolicy::EXACT
        },
        false,
    )
    .status
        == CheckStatus::Pass
}
