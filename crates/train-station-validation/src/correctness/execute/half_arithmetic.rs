//! Half `add`, `sub`, `mul` and true `div` rows: the shared half-binary engine over the
//! arithmetic fixtures. A pair the operation refuses (a Bool subtraction) is an expected-error
//! case and runs the generic path.

use super::{CheckRow, SeedCase};
use crate::ValidationError;
use crate::correctness::dtype_half;
use crate::correctness::execute::half_fmod::{Subject, run};
use crate::worker::IsolatedWorker;

pub(super) fn execute(
    workers: (&mut IsolatedWorker, Option<&mut IsolatedWorker>),
    case: &SeedCase,
    oracle: bool,
) -> Result<Vec<CheckRow>, ValidationError> {
    let (fixture, vjp) =
        dtype_half::arithmetic_fixture(&case.scenario).expect("registered arithmetic fixture");
    let accepted = dtype_half::arithmetic_accepted(fixture);

    run(
        workers,
        (case, oracle),
        Subject {
            operation: fixture.operation.name(),
            half: fixture.half,
            accepted,
            gradient: vjp.map(|vjp| (&vjp.seed, [&vjp.first, &vjp.second])),
        },
    )
}

#[cfg(test)]
mod tests;
