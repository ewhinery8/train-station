//! Half `fmod` rows and the shared half-binary engine: the exact forward bytes against the
//! capability's accepted tensor and, for a seeded VJP case, every operand gradient against the
//! independent cotangent and the native gradient, each in the operand's dtype.

use super::floor_remainder;
use super::{CheckRow, SeedCase};
use crate::ValidationError;
use crate::correctness::dtype_half::{self, fmod::Cotangent};
use crate::correctness::execute::half_quotient::{exact, fail, summary, unavailable};
use crate::correctness::execute::helpers::{SplitOutcome, dispatch_status, split_outcome};
use crate::correctness::execute::wide::row;
use crate::correctness::{CheckKind, CheckStatus, compare_structure};
use crate::worker::{CaseRequest, EncodedTensor, GradSlot, IsolatedWorker, RunKind};

/// What one half binary case is judged against.
pub(super) struct Subject<'a> {
    /// The operation name in the evidence text.
    pub operation: &'static str,
    pub half: &'static str,
    /// The forward tensor the capability returns.
    pub accepted: &'a EncodedTensor,
    /// The seed and the cotangents of the two operand slots, for a seeded VJP case.
    pub gradient: Option<(&'a EncodedTensor, [&'a Option<Cotangent>; 2])>,
}

pub(super) fn execute(
    workers: (&mut IsolatedWorker, Option<&mut IsolatedWorker>),
    case: &SeedCase,
    oracle: bool,
) -> Result<Vec<CheckRow>, ValidationError> {
    let (fixture, vjp) = dtype_half::fmod_fixture(&case.scenario).expect("registered fmod fixture");
    let requested = |slot: usize, cotangent| {
        if case.fixture.tensors()[slot].leaf_id().is_some() {
            cotangent
        } else {
            &None
        }
    };

    run(
        workers,
        (case, oracle),
        Subject {
            operation: "fmod",
            half: fixture.half,
            accepted: dtype_half::fmod_accepted(fixture),
            gradient: vjp.map(|vjp| {
                (
                    &vjp.seed,
                    [requested(0, &vjp.dividend), requested(1, &vjp.divisor)],
                )
            }),
        },
    )
}

/// A seeded F32/F64 `fmod` case: every requested input receives its truncating-quotient cotangent in
/// its own dtype (judged against the independent cotangent and LibTorch) and every other slot
/// stays undefined.
pub(super) fn execute_float_gradient(
    workers: (&mut IsolatedWorker, Option<&mut IsolatedWorker>),
    case: &SeedCase,
    oracle: bool,
) -> Result<Vec<CheckRow>, ValidationError> {
    let (fixture, vjp) = dtype_half::fmod_float_gradient_fixture(&case.scenario)
        .expect("registered F32/F64 fmod gradient fixture");
    let requested = |slot: usize, cotangent| {
        if case.fixture.tensors()[slot].leaf_id().is_some() {
            cotangent
        } else {
            &None
        }
    };

    run(
        workers,
        (case, oracle),
        Subject {
            operation: "fmod",
            half: fixture.dtype,
            accepted: &fixture.expected,
            gradient: Some((
                &vjp.seed,
                [requested(0, &vjp.dividend), requested(1, &vjp.divisor)],
            )),
        },
    )
}

/// Run `case` on the candidate (and, when the oracle is available and a check needs it, the
/// native reference) and judge every declared check against `subject`.
pub(super) fn run(
    workers: (&mut IsolatedWorker, Option<&mut IsolatedWorker>),
    authority: (&SeedCase, bool),
    subject: Subject<'_>,
) -> Result<Vec<CheckRow>, ValidationError> {
    let (candidate, reference) = workers;
    let (case, oracle) = authority;
    let mut request = CaseRequest::new(
        &case.case_id,
        (case.contract.name(), case.contract.semantic_version()),
        (case.attributes.clone(), case.fixture.encode()?),
    );

    if let Some((name, version)) = &case.force_path {
        request = request.with_force_path(name, version);
    }

    // The seed travels as F64 for an F64 result and otherwise as F32.
    let seed_bytes: Option<Vec<u8>> = match (&case.seed, &case.seed_wide) {
        (Some(seed), _) => Some(seed.iter().flat_map(|value| value.to_le_bytes()).collect()),
        (None, Some(seed)) => Some(seed.iter().flat_map(|value| value.to_le_bytes()).collect()),
        (None, None) => None,
    };

    if let (Some((seed_tensor, _)), Some(bytes)) = (&subject.gradient, seed_bytes) {
        request = request
            .with_run_kind(RunKind::Vjp)
            .with_seed(EncodedTensor::new(seed_tensor.shape().to_vec(), bytes));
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

    let cotangents = subject.gradient.map(|(_, cotangents)| cotangents);
    let mut results = Vec::new();
    for &kind in &case.checks {
        let (status, reason) = match kind {
            CheckKind::Dispatch => dispatch_status(case.force_path.as_ref(), &actual.paths),
            CheckKind::AccuracyOracle => {
                exact_result(subject.accepted, subject.half, &actual.outputs)
            }
            CheckKind::ForwardStructure => match &native {
                Some(native) => {
                    let score = compare_structure(&actual.outputs, &native.outputs);
                    (score.status(), score.reason().map(str::to_string))
                }
                None => unavailable(),
            },
            CheckKind::ForwardValues => match &native {
                Some(native) => match native.outputs.as_slice() {
                    [native] => exact_result(native, subject.half, &actual.outputs),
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
            _ => unreachable!("half binary cases declare only checks this engine executes"),
        };

        let evidence = format!(
            "half {} case={} accepted={} actual={} gradient_slots={}\n",
            subject.operation,
            case.scenario,
            summary(std::slice::from_ref(subject.accepted)),
            summary(&actual.outputs),
            actual.grads.len(),
        );
        results.push(row(kind, status, reason, &actual.paths, &evidence));
    }

    Ok(results)
}

/// The exact judge of a result dtype: a half as the half quotients are judged, and the F32 or
/// F64 result of a mixed `div_floor` pair as the wide floor quotients are.
pub(super) fn exact_result(
    expected: &EncodedTensor,
    dtype: &'static str,
    outputs: &[EncodedTensor],
) -> (CheckStatus, Option<String>) {
    if matches!(dtype, "f32" | "f64") {
        return floor_remainder::exact(expected, dtype, outputs);
    }

    exact(expected, dtype, outputs)
}

/// The cotangents of the two operand slots (`None` where the operand is not floating); a
/// gradient check belongs to a VJP case.
fn slots(cotangents: Option<[&Option<Cotangent>; 2]>) -> [&Option<Cotangent>; 2] {
    cotangents.expect("a gradient check belongs to a VJP case")
}

/// A floating operand receives a gradient and an integer or Bool operand does not.
pub(super) fn gradient_state(
    actual: &SplitOutcome,
    cotangents: Option<[&Option<Cotangent>; 2]>,
) -> (CheckStatus, Option<String>) {
    let expected = slots(cotangents);

    if actual.grads.len() != expected.len() {
        return fail("gradient slot count differs");
    }

    for (slot, (grad, cotangent)) in actual.grads.iter().zip(expected).enumerate() {
        let defined = matches!(grad, GradSlot::Defined(_));
        if defined != cotangent.is_some() {
            return fail(&format!("gradient {slot} state differs"));
        }
    }

    (CheckStatus::Pass, None)
}

/// Each gradient against the independent cotangent, in the operand's dtype.
pub(super) fn gradient_oracle(
    actual: &SplitOutcome,
    cotangents: Option<[&Option<Cotangent>; 2]>,
) -> (CheckStatus, Option<String>) {
    let expected = slots(cotangents);

    if actual.grads.len() != expected.len() {
        return fail("gradient slot count differs");
    }

    for (slot, (grad, cotangent)) in actual.grads.iter().zip(expected).enumerate() {
        let Some(cotangent) = cotangent else { continue };
        let GradSlot::Defined(grad) = grad else {
            return fail(&format!("gradient {slot} is missing"));
        };
        if !dtype_half::fmod::matches_cotangent(cotangent, cotangent.dtype, grad) {
            return fail(&format!(
                "gradient {slot} differs from the independent cotangent"
            ));
        }
    }

    (CheckStatus::Pass, None)
}

/// Each gradient against the gradient LibTorch computes for the same seed.
pub(super) fn gradient_native(
    actual: &SplitOutcome,
    native: &SplitOutcome,
    cotangents: Option<[&Option<Cotangent>; 2]>,
) -> (CheckStatus, Option<String>) {
    let expected = slots(cotangents);

    if actual.grads.len() != expected.len() || native.grads.len() != expected.len() {
        return fail("gradient slot count differs");
    }

    for (slot, cotangent) in expected.into_iter().enumerate() {
        let Some(cotangent) = cotangent else { continue };
        let (GradSlot::Defined(grad), GradSlot::Defined(reference)) =
            (&actual.grads[slot], &native.grads[slot])
        else {
            return fail(&format!("gradient {slot} is missing"));
        };
        let reference = Cotangent {
            dtype: cotangent.dtype,
            expected: reference.clone(),
            native: None,
        };
        if !dtype_half::fmod::matches_cotangent(&reference, cotangent.dtype, grad) {
            return fail(&format!("gradient {slot} differs from LibTorch"));
        }
    }

    (CheckStatus::Pass, None)
}

#[cfg(test)]
mod tests;
