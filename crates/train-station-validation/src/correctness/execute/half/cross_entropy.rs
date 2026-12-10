//! Half class-loss gradient checks preserve the untracked I64 target slot.

use crate::correctness::CheckStatus;
use crate::correctness::dtype_half;
use crate::worker::GradSlot;

pub(super) fn gradients(
    scenario: &dtype_half::Scenario,
    actual: &[GradSlot],
) -> (CheckStatus, Option<String>) {
    if actual.len() != scenario.fixture.tensors().len() {
        return (CheckStatus::Fail, Some("class loss gradient arity".into()));
    }

    for (slot, (tensor, gradient)) in scenario.fixture.tensors().iter().zip(actual).enumerate() {
        match (tensor.leaf_id().is_some(), gradient) {
            (true, GradSlot::Defined(value)) => {
                let score = dtype_half::cross_entropy::compare(
                    scenario,
                    std::slice::from_ref(value),
                    Some(slot),
                );
                if score.status() != CheckStatus::Pass {
                    return (score.status(), score.reason().map(str::to_string));
                }
            }
            (false, GradSlot::Unused) => {}
            _ => {
                return (
                    CheckStatus::Fail,
                    Some("class loss requested gradient state".into()),
                );
            }
        }
    }

    (CheckStatus::Pass, None)
}

pub(super) fn native(
    actual: &[GradSlot],
    native: &[GradSlot],
    brain: bool,
) -> (CheckStatus, Option<String>) {
    if actual.len() != native.len() {
        return (
            CheckStatus::Fail,
            Some("class loss native gradient arity".into()),
        );
    }

    for (actual, native) in actual.iter().zip(native) {
        match (actual, native) {
            (GradSlot::Defined(actual), GradSlot::Defined(native)) => {
                let score = super::compare_outputs(
                    std::slice::from_ref(actual),
                    std::slice::from_ref(native),
                    Some(brain),
                );
                if score.status() != CheckStatus::Pass {
                    return (score.status(), score.reason().map(str::to_string));
                }
            }
            (GradSlot::Unused, GradSlot::Unused) => {}
            _ => {
                return (
                    CheckStatus::Fail,
                    Some("class loss native gradient state".into()),
                );
            }
        }
    }

    (CheckStatus::Pass, None)
}
