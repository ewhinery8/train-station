//! Half and promoted-pair floor `remainder` rows: the exact result bytes against the independent
//! result (and LibTorch where the obligation requires it) and, for a seeded case, every requested
//! operand's gradient against the independent cotangent and LibTorch, each in the operand's own
//! dtype and shape.

use super::{CheckRow, SeedCase};
use crate::ValidationError;
use crate::correctness::dtype_half;
use crate::correctness::execute::half_fmod::{self, Subject};
use crate::worker::IsolatedWorker;

pub(super) fn execute(
    workers: (&mut IsolatedWorker, Option<&mut IsolatedWorker>),
    case: &SeedCase,
    oracle: bool,
) -> Result<Vec<CheckRow>, ValidationError> {
    if case.derivative_order == 1 {
        return execute_gradient(workers, case, oracle);
    }

    let fixture = dtype_half::remainder_half_fixture(&case.scenario)
        .expect("registered half remainder forward fixture");

    half_fmod::run(
        workers,
        (case, oracle),
        Subject {
            operation: "remainder",
            half: fixture.dtype(),
            accepted: fixture.expected(),
            gradient: None,
        },
    )
}

/// A seeded `remainder` case: every requested input receives its own cotangent (judged against
/// the independent expectation and LibTorch) and every other slot stays undefined.
fn execute_gradient(
    workers: (&mut IsolatedWorker, Option<&mut IsolatedWorker>),
    case: &SeedCase,
    oracle: bool,
) -> Result<Vec<CheckRow>, ValidationError> {
    let (fixture, vjp) = dtype_half::remainder_half_gradient_fixture(&case.scenario)
        .expect("registered half remainder gradient fixture");

    let requested = |slot: usize, cotangent| {
        if case.fixture.tensors()[slot].leaf_id().is_some() {
            cotangent
        } else {
            &None
        }
    };

    half_fmod::run(
        workers,
        (case, oracle),
        Subject {
            operation: "remainder",
            half: fixture.forward.half,
            accepted: &fixture.forward.expected,
            gradient: Some((
                &vjp.seed,
                [requested(0, &vjp.dividend), requested(1, &vjp.divisor)],
            )),
        },
    )
}

#[cfg(test)]
mod tests;
