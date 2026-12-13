//! Complex matrix execution through the ordinary isolated candidate/native workers.
use super::{CheckRow, SeedCase};
use crate::ValidationError;
use crate::correctness::compare_wide::{WidePolicy, compare_wide_values};
use crate::correctness::dtype_complex;
use crate::correctness::execute::helpers::{dispatch_status, split_outcome};
use crate::correctness::execute::wide::row;
use crate::correctness::{CheckKind, CheckStatus};
use crate::worker::{CaseRequest, EncodedTensor, GradSlot, IsolatedWorker, RunKind};

pub(super) fn execute(
    (candidate, mut reference): (&mut IsolatedWorker, Option<&mut IsolatedWorker>),
    case: &SeedCase,
    oracle: bool,
) -> Result<Vec<CheckRow>, ValidationError> {
    let scenario = dtype_complex::scenarios(&case.family)
        .into_iter()
        .find(|scenario| scenario.name == case.scenario)
        .expect("complex scenario");

    let mut request = CaseRequest::new(
        &case.case_id,
        (case.contract.name(), case.contract.semantic_version()),
        (case.attributes.clone(), case.fixture.encode()?),
    );

    if let Some((name, version)) = &case.force_path {
        request = if name.starts_with("matmul_complex_packed_") {
            matmul::force_request(request, case, (name, version))?
        } else {
            request.with_force_path(name, version)
        };
    }

    if case.derivative_order != 0 {
        request = request
            .with_run_kind(RunKind::Vjp)
            .with_seed(scenario.seed.clone());
    }

    let mut actual = split_outcome(candidate.execute(&request)?)?;
    let mut native = if oracle {
        Some(split_outcome(
            reference
                .as_mut()
                .expect("available reference")
                .execute(&request)?,
        )?)
    } else {
        None
    };

    if case.family == dtype_complex::COPY_FAMILY {
        // The materializer's destination operand is untracked and unused: it has no gradient
        // slot to judge, while a missing gradient of the source still fails the slot count.
        let tracked = |grads: &mut Vec<GradSlot>| grads.retain(|slot| *slot != GradSlot::Unused);
        tracked(&mut actual.grads);
        if let Some(native) = native.as_mut() {
            tracked(&mut native.grads);
        }
    }

    let judging = |reference| Judging {
        case,
        scenario: &scenario,
        reference,
    };
    let mut rows = vec![];
    for &kind in &case.checks {
        if kind == CheckKind::CanonicalInvariance {
            rows.push(matmul::invariance_row(candidate, &actual, &request)?);
            continue;
        }

        let (status, reason) = match kind {
            CheckKind::Dispatch => dispatch_status(case.force_path.as_ref(), &actual.paths),
            CheckKind::AccuracyOracle => {
                judging(false).compare(&actual.outputs, std::slice::from_ref(&scenario.output))
            }
            CheckKind::GradientOracle | CheckKind::GradientState => {
                let expected: Vec<_> = scenario
                    .gradients
                    .iter()
                    .cloned()
                    .map(GradSlot::Defined)
                    .collect();
                gradients_with(&actual.grads, &expected, |actual, expected| {
                    judging(false)
                        .compare(std::slice::from_ref(actual), std::slice::from_ref(expected))
                })
            }
            CheckKind::ForwardStructure | CheckKind::ForwardValues => {
                if let Some(native) = &native {
                    judging(true).compare(&actual.outputs, &native.outputs)
                } else {
                    (
                        CheckStatus::Inconclusive,
                        Some("LibTorch reference unavailable".into()),
                    )
                }
            }
            CheckKind::Vjp => {
                if let Some(native) = &native {
                    gradients_with(&actual.grads, &native.grads, |actual, expected| {
                        judging(true)
                            .compare(std::slice::from_ref(actual), std::slice::from_ref(expected))
                    })
                } else {
                    (
                        CheckStatus::Inconclusive,
                        Some("LibTorch reference unavailable".into()),
                    )
                }
            }
            _ => unreachable!("complex declared check"),
        };

        let evidence = format!(
            "complex case={} derivative_order={} narrow={} outputs={} grads={}\n",
            case.case_id,
            case.derivative_order,
            scenario.narrow,
            actual.outputs.len(),
            actual.grads.len()
        );
        rows.push(row(kind, status, reason, &actual.paths, &evidence));
    }

    Ok(rows)
}

/// Tolerances fixed before observing results: ordinary component IEEE F32 and F64
/// reduction tolerances, including exact zero signs and nonfinite classes.
pub(super) fn judge(
    actual: &[EncodedTensor],
    expected: &[EncodedTensor],
    narrow: bool,
) -> (CheckStatus, Option<String>) {
    let policy = if narrow {
        WidePolicy::NARROW_REDUCTION
    } else {
        WidePolicy::REDUCTION
    };

    let score = compare_wide_values(actual, expected, policy, narrow);
    (score.status(), score.reason().map(str::to_string))
}

/// The comparison of one case: the libm oracle's tolerance for the unary math rows, otherwise the
/// component reduction tolerance. `reference` marks LibTorch's output as the expectation.
struct Judging<'a> {
    case: &'a SeedCase,
    scenario: &'a dtype_complex::Scenario,
    reference: bool,
}

impl Judging<'_> {
    fn compare(
        &self,
        actual: &[EncodedTensor],
        expected: &[EncodedTensor],
    ) -> (CheckStatus, Option<String>) {
        let (case, scenario) = (self.case, self.scenario);
        if !dtype_complex::is_math(&case.family) {
            return judge(actual, expected, scenario.narrow);
        }
        if actual.len() != expected.len() {
            return (CheckStatus::Fail, Some("complex math arity".into()));
        }

        let rule = dtype_complex::math_rule(
            &case.family,
            case.derivative_order,
            scenario,
            self.reference,
        );

        for (actual, expected) in actual.iter().zip(expected) {
            let result = dtype_complex::judge_math(rule, actual, expected, scenario.narrow);
            if result.0 != CheckStatus::Pass {
                return result;
            }
        }

        (CheckStatus::Pass, None)
    }
}

#[cfg(test)]
fn gradients(
    actual: &[GradSlot],
    expected: &[GradSlot],
    narrow: bool,
) -> (CheckStatus, Option<String>) {
    gradients_with(actual, expected, |actual, expected| {
        judge(
            std::slice::from_ref(actual),
            std::slice::from_ref(expected),
            narrow,
        )
    })
}

fn gradients_with(
    actual: &[GradSlot],
    expected: &[GradSlot],
    judge: impl Fn(&EncodedTensor, &EncodedTensor) -> (CheckStatus, Option<String>),
) -> (CheckStatus, Option<String>) {
    if actual.len() != expected.len() {
        return (CheckStatus::Fail, Some("complex gradient arity".into()));
    }

    for (actual, expected) in actual.iter().zip(expected) {
        match (actual, expected) {
            (GradSlot::Defined(actual), GradSlot::Defined(expected)) => {
                let result = judge(actual, expected);
                if result.0 != CheckStatus::Pass {
                    return result;
                }
            }
            (GradSlot::Unused, GradSlot::Unused) => {}
            _ => return (CheckStatus::Fail, Some("complex gradient state".into())),
        }
    }

    (CheckStatus::Pass, None)
}

#[cfg(test)]
mod tests;

mod matmul;
