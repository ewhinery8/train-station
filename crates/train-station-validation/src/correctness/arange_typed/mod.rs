//! Typed `arange` scenarios: a name that carries the whole request and its expected outcome, an
//! exact oracle, a judge that decodes the output by the requested dtype, and the shipped scenario
//! set with the recorded disposition of the native `at::arange` result for each scenario.
pub(in crate::correctness) mod format;
mod oracle;
mod scenarios;
mod seeds;
#[cfg(test)]
mod tests;

use train_station::ErrorKind;

use crate::contract::{RangePlacement, TypedArange};
use crate::worker::{CaseRequest, WorkerOutcome};
use crate::{Fixture, ValidationError, ValidationErrorKind};
pub(in crate::correctness) use oracle::Expected;
pub(in crate::correctness) use scenarios::NativeOutcome;
pub(in crate::correctness) use scenarios::native_of;
#[cfg(test)]
pub(in crate::correctness) use seeds::seed_case;
pub(in crate::correctness) use seeds::{cases, checks, ledger_rows, native_check, obligation};

/// Scenario names of the typed wire start with this; the legacy names are `construction_{count}`.
pub(crate) const SCENARIO_PREFIX: &str = "arange_typed_";

/// One typed request with the outcome the oracle prescribes for it.
#[derive(Clone, Debug, Eq, PartialEq)]
pub(crate) struct ArangeScenario {
    pub(in crate::correctness) request: TypedArange,
    pub(in crate::correctness) expected: Expected,
}

impl ArangeScenario {
    /// Pairs a request with its oracle outcome; a request whose count the oracle does not
    /// materialize is refused.
    pub(crate) fn new(request: TypedArange) -> Result<Self, ValidationError> {
        let expected = oracle::expected(&request)?;

        Ok(Self { request, expected })
    }

    /// The error kind the request must fail with, if any.
    pub(crate) const fn expected_error(&self) -> Option<ErrorKind> {
        match self.expected {
            Expected::Error(kind) => Some(kind),
            Expected::Values { .. } => None,
        }
    }

    /// Identity: source, target, placement, the three exact bound payloads and the outcome.
    pub(crate) fn name(&self) -> String {
        let [start, end, step] = self.request.bounds();
        let target = self
            .request
            .target()
            .map_or("native", |kind| kind.dtype().name());
        let placement = match self.request.placement() {
            RangePlacement::Unplaced => "unplaced",
            RangePlacement::RegisteredCpu => "cpu",
            RangePlacement::UnregisteredDevice => "foreign",
        };
        let outcome = match self.expected {
            Expected::Values { count, .. } => format!("count{count}"),
            Expected::Error(kind) => format!("error{kind:?}").to_lowercase(),
        };

        format!(
            "{SCENARIO_PREFIX}{}_{target}_{placement}_{start:x}_{end:x}_{step:x}_{outcome}",
            self.request.source().dtype().name(),
        )
    }

    /// True when `outcome` is exactly what the oracle prescribes: the shape and the bytes of
    /// the requested dtype, or a typed operation error of the expected kind.
    pub(crate) fn judge(&self, outcome: &WorkerOutcome) -> bool {
        judge_expected(&self.expected, outcome)
    }

    /// Wire request of the typed `arange` version for the isolated worker.
    pub(crate) fn case_request(&self, case_id: &str) -> Result<CaseRequest, ValidationError> {
        Ok(CaseRequest::new(
            case_id,
            ("arange", "typed-1.0.0"),
            (
                self.request.encode(),
                Fixture::new(vec![], vec![]).encode()?,
            ),
        ))
    }
}

/// True when `outcome` is exactly `expected`: a rank-1 output with the oracle's element count and
/// bytes, or an atomic typed operation failure of the expected kind. Shared by the typed
/// constructor scenarios, which all prescribe their outcome as an [`Expected`].
pub(in crate::correctness) fn judge_expected(expected: &Expected, outcome: &WorkerOutcome) -> bool {
    match (expected, outcome) {
        (
            Expected::Values { count, bytes },
            WorkerOutcome::Checked { outputs, .. } | WorkerOutcome::Outputs(outputs),
        ) => {
            outputs.len() == 1
                && outputs[0].shape() == [*count as u64]
                && outputs[0].bytes() == bytes
        }
        (
            Expected::Error(kind),
            WorkerOutcome::Failure {
                kind: ValidationErrorKind::Operation,
                operation_kind,
                mutation_atomic: true,
                ..
            },
        ) => operation_kind == &Some(*kind),
        _ => false,
    }
}
