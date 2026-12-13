//! Public-copy parity and independent byte/gradient checks, separate from materializer recipes.

use crate::ValidationError;
use crate::correctness::cases::copy_public::scenarios;
use crate::correctness::execute::helpers::split_outcome;
use crate::correctness::execute::{CheckRow, SeedCase};
use crate::correctness::{CheckKind, CheckStatus};
use crate::worker::{CaseRequest, EncodedTensor, GradSlot, IsolatedWorker, RunKind};

pub(super) fn execute(
    (candidate, reference): (&mut IsolatedWorker, Option<&mut IsolatedWorker>),
    case: &SeedCase,
) -> Result<Vec<CheckRow>, ValidationError> {
    let scenario = scenarios()
        .into_iter()
        .find(|scenario| scenario.name == case.scenario)
        .ok_or_else(|| ValidationError::setup("unknown public-copy scenario"))?;

    if scenario.fixture() != case.fixture
        || !case.attributes.is_empty()
        || case.force_path.is_some()
    {
        return Err(ValidationError::setup(
            "public-copy case differs from its scenario",
        ));
    }

    let mut request = CaseRequest::new(
        &case.case_id,
        (case.contract.name(), case.contract.semantic_version()),
        (Vec::new(), case.fixture.encode()?),
    );

    if scenario.gradient {
        request = request
            .with_run_kind(RunKind::Vjp)
            .with_seed(scenario.seed());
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

    let expected = scenario.expected();
    let expected_grads = scenario.expected_grads();
    let independent = if scenario.gradient {
        judge_grads(&actual.grads, &expected_grads)
    } else {
        judge_outputs(&actual.outputs, &expected)
    };
    let state = !scenario.gradient
        || matches!(
            (actual.grads.as_slice(), expected_grads.as_slice()),
            ([GradSlot::Unused, GradSlot::Defined(actual)], [GradSlot::Unused, GradSlot::Defined(expected)])
                if actual.shape() == expected.shape() && actual.bytes().len() == expected.bytes().len()
        );
    let parity = native.as_ref().map(|native| {
        if scenario.gradient {
            judge_grads(&actual.grads, &native.grads)
        } else {
            native.outputs == actual.outputs
        }
    });

    let configs = force_configs(&scenario);
    let seed = scenario.seed();
    let invariance = crate::correctness::oracle::run_with_configs(
        candidate,
        &actual.outputs,
        &request,
        configs,
        scenario
            .gradient
            .then_some(crate::correctness::oracle::GradBaseline {
                slots: &actual.grads,
                seed: &seed,
            }),
    )?;

    let evidence = format!(
        "{} source={} destination={} independent={} parity={parity:?}\n",
        scenario.name, scenario.source, scenario.target, independent
    )
    .into_bytes();

    Ok(case
        .checks
        .iter()
        .map(|&kind| {
            let verdict = match kind {
                CheckKind::ForwardStructure => native.as_ref().map(|native| {
                    actual
                        .outputs
                        .iter()
                        .map(|tensor| (tensor.shape(), tensor.bytes().len()))
                        .eq(native
                            .outputs
                            .iter()
                            .map(|tensor| (tensor.shape(), tensor.bytes().len())))
                }),
                CheckKind::ForwardValues | CheckKind::Vjp => parity,
                CheckKind::GradientState => Some(state),
                CheckKind::CanonicalInvariance => {
                    Some(invariance.status() == crate::correctness::oracle::OracleStatus::Pass)
                }
                CheckKind::AccuracyOracle | CheckKind::GradientOracle => Some(independent),
                _ => unreachable!("public-copy check set"),
            };
            let status = match verdict {
                Some(true) => CheckStatus::Pass,
                Some(false) => CheckStatus::Fail,
                None => CheckStatus::Inconclusive,
            };
            CheckRow::new(kind, status, evidence.clone())
                .with_paths(actual.paths.clone())
                .with_reason((status != CheckStatus::Pass).then(|| {
                    if verdict.is_none() {
                        "reference oracle unavailable".into()
                    } else {
                        "public-copy byte, shape or source-gradient mismatch".into()
                    }
                }))
        })
        .collect())
}

pub(in crate::correctness) fn judge_outputs(
    actual: &[EncodedTensor],
    expected: &EncodedTensor,
) -> bool {
    actual == std::slice::from_ref(expected)
}

pub(in crate::correctness) fn judge_grads(actual: &[GradSlot], expected: &[GradSlot]) -> bool {
    actual == expected
}

fn force_configs(
    scenario: &crate::correctness::cases::copy_public::CopyScenario,
) -> Vec<crate::correctness::oracle::ForceConfig> {
    use crate::correctness::oracle::ForceConfig;

    let prefix = match (scenario.source, scenario.target) {
        ("f32", "f64") => Some("cast_f32_to_f64"),
        ("f64", "f32") => Some("cast_f64_to_f32"),
        _ => None,
    };

    if let Some(prefix) = prefix {
        let host = train_station::runtime::CpuFeatures::detect();
        return [
            ("scalar", true),
            ("sse", host.sse2()),
            ("avx2", host.avx2() && host.fma()),
            ("avx512", host.avx512f()),
        ]
        .into_iter()
        .map(|(suffix, available)| {
            ForceConfig::path(&format!("{prefix}_cpu_{suffix}"), "1.0.0", available)
        })
        .collect();
    }

    if scenario.source != scenario.target {
        let tensors = scenario.fixture().import().expect("public-copy fixture");
        let source = tensors[1]
            .expand(tensors[0].shape())
            .expect("copy broadcast");
        return crate::correctness::dtype_int::cast_configs(
            scenario.source,
            scenario.target,
            source.layout(),
        );
    }

    let path = match scenario.target {
        "f32" => "copy_f32_cpu",
        "f64" => "copy_f64_cpu",
        _ => "copy_host_cpu",
    };

    vec![ForceConfig::path(path, "1.0.0", true)]
}

#[cfg(test)]
mod tests;
