//! The second output of a paired extremum (the I64 indices) beside the first output's verdict.

use super::{CheckStatus, EncodedTensor, Expect, comparison, first_difference, first_disagreement};
use crate::correctness::dtype_int::companion;
use crate::correctness::{ComparisonOutcome, SeedCase};

/// The second output of a paired call (the I64 indices) must match the first comparison's
/// verdict: the same shape and the exact same bytes. A single-output case keeps its verdict.
pub(super) fn require_second_output(
    first: ComparisonOutcome,
    outputs: (&[EncodedTensor], &[EncodedTensor]),
    paired: bool,
) -> ComparisonOutcome {
    if !paired || first.status() != CheckStatus::Pass {
        return first;
    }
    match (outputs.0.get(1), outputs.1.get(1)) {
        (Some(ours), Some(theirs)) if ours.shape() == theirs.shape() => {
            match first_disagreement(None, ours.bytes(), theirs.bytes()) {
                None => first,
                Some(at) => comparison(
                    CheckStatus::Fail,
                    Some(format!(
                        "index at byte {at}: {}",
                        first_difference(&theirs.bytes()[at..], &ours.bytes()[at..])
                    )),
                ),
            }
        }
        (Some(_), Some(_)) => comparison(
            CheckStatus::Fail,
            Some("second output shape differs from the reference".to_string()),
        ),
        _ => comparison(
            CheckStatus::Fail,
            Some("a second output is missing".to_string()),
        ),
    }
}

/// The oracle's verdict on the second output of a paired call, after the first passed.
pub(super) fn judge_second_output(
    verdict: (CheckStatus, Option<String>),
    expectation: (&SeedCase, &Expect),
    outputs: &[EncodedTensor],
) -> (CheckStatus, Option<String>) {
    let (case, expected) = expectation;
    let (Some(indices), Expect::Value { shape, .. }, (CheckStatus::Pass, _)) =
        (companion(case), expected, &verdict)
    else {
        return verdict;
    };

    let Some(output) = outputs.get(1) else {
        return (
            CheckStatus::Fail,
            Some("the second output is missing".to_string()),
        );
    };

    let want: Vec<u64> = shape.iter().map(|dim| *dim as u64).collect();

    if output.shape() != want || first_disagreement(None, output.bytes(), &indices).is_some() {
        return (
            CheckStatus::Fail,
            Some(format!(
                "index output differs: {}",
                first_difference(&indices, output.bytes())
            )),
        );
    }

    verdict
}
