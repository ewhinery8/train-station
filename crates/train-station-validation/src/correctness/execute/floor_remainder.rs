//! F32/F64 `remainder` and `div_floor`: exact forward bytes against the independent expectation
//! and `at::remainder` or `at::div(..., "floor")`, and every requested seeded VJP against the independent cotangent
//! and native gradient, each in the operand's dtype.

use super::{CheckRow, SeedCase};
use crate::ValidationError;
use crate::correctness::dtype_half::{self, floor_remainder, fmod::Cotangent};
use crate::correctness::execute::half_fmod::{gradient_native, gradient_oracle, gradient_state};
use crate::correctness::execute::half_quotient::{fail, summary, unavailable};
use crate::correctness::execute::helpers::{dispatch_status, split_outcome};
use crate::correctness::execute::wide::row;
use crate::correctness::{CheckKind, CheckStatus, compare_structure};
use crate::worker::{CaseRequest, EncodedTensor, IsolatedWorker, RunKind};

/// The result dtype of the bytes: eight bytes per element is an F64 result, anything else the
/// F32 (an empty output has no bytes to tell apart and takes the expected dtype).
fn dtype_of(tensor: &EncodedTensor, expected: &'static str) -> &'static str {
    let elements = tensor.shape().iter().product::<u64>() as usize;
    match tensor.bytes().len().checked_div(elements) {
        Some(8) => "f64",
        Some(_) => "f32",
        None => expected,
    }
}

pub(super) fn exact(
    expected: &EncodedTensor,
    dtype: &'static str,
    outputs: &[EncodedTensor],
) -> (CheckStatus, Option<String>) {
    let [actual] = outputs else {
        return fail("output arity mismatch");
    };
    if floor_remainder::matches(expected, (dtype, dtype_of(actual, dtype)), actual) {
        return (CheckStatus::Pass, None);
    }

    fail("rounded binary output differs from the expected tensor")
}

/// Run `case` on the candidate (and, when the oracle is available and a check needs it, the
/// native reference) and judge every declared check against its fixture.
pub(super) fn execute(
    workers: (&mut IsolatedWorker, Option<&mut IsolatedWorker>),
    case: &SeedCase,
    oracle: bool,
) -> Result<Vec<CheckRow>, ValidationError> {
    let (candidate, reference) = workers;

    let (expected, dtype, vjp) = if case.family == "div_floor" {
        let (fixture, vjp) = dtype_half::div_floor_cases::named(&case.scenario)
            .expect("a registered floor division fixture");
        (&fixture.expected, fixture.dtype, vjp)
    } else {
        let (fixture, vjp) = dtype_half::remainder_fixture(&case.scenario)
            .expect("a registered floor remainder fixture");
        (&fixture.expected, fixture.dtype, vjp)
    };

    let mut request = CaseRequest::new(
        &case.case_id,
        (case.contract.name(), case.contract.semantic_version()),
        (case.attributes.clone(), case.fixture.encode()?),
    );

    if let Some((name, version)) = &case.force_path {
        request = request.with_force_path(name, version);
    }

    if let Some(vjp) = vjp {
        request = request
            .with_run_kind(RunKind::Vjp)
            .with_seed(vjp.seed.clone());
    }
    let actual = split_outcome(candidate.execute(&request)?)?;

    let needs_native = case.checks.iter().any(|kind| {
        matches!(
            kind,
            CheckKind::ForwardStructure | CheckKind::ForwardValues | CheckKind::Vjp
        )
    });
    let native = match reference {
        Some(reference) if oracle && needs_native => {
            Some(split_outcome(reference.execute(&request)?)?)
        }
        _ => None,
    };

    let cotangents: Option<[&Option<Cotangent>; 2]> = vjp.map(|vjp| {
        std::array::from_fn(|slot| {
            if case.fixture.tensors()[slot].leaf_id().is_some() {
                [&vjp.dividend, &vjp.divisor][slot]
            } else {
                &None
            }
        })
    });
    let mut results = Vec::new();
    for &kind in &case.checks {
        let (status, reason) = match kind {
            CheckKind::Dispatch => dispatch_status(case.force_path.as_ref(), &actual.paths),
            CheckKind::AccuracyOracle => exact(expected, dtype, &actual.outputs),
            CheckKind::ForwardStructure => match &native {
                Some(native) => {
                    let score = compare_structure(&actual.outputs, &native.outputs);
                    (score.status(), score.reason().map(str::to_string))
                }
                None => unavailable(),
            },
            CheckKind::ForwardValues => match &native {
                Some(native) => match native.outputs.as_slice() {
                    [native] => exact(native, dtype, &actual.outputs),
                    _ => fail("native output arity mismatch"),
                },
                None => unavailable(),
            },
            CheckKind::GradientState => gradient_state(&actual, cotangents),
            CheckKind::GradientOracle => gradient_oracle(&actual, cotangents),
            CheckKind::Vjp => match &native {
                Some(native) => gradient_native(&actual, native, cotangents),
                None => unavailable(),
            },
            _ => unreachable!("rounded binary cases declare only checks this engine executes"),
        };

        let evidence = format!(
            "{} case={} expected={} actual={} gradient_slots={}\n",
            case.family,
            case.scenario,
            summary(std::slice::from_ref(expected)),
            summary(&actual.outputs),
            actual.grads.len(),
        );
        results.push(row(kind, status, reason, &actual.paths, &evidence));
    }

    Ok(results)
}

#[cfg(test)]
mod tests;
