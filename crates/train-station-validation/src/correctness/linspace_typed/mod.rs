//! Typed `linspace` scenarios on the unchanged 48-byte construction wire: a name that carries the
//! count, both endpoint bit patterns and the expected outcome, an exact bit oracle, and a judge
//! that compares bytes (never a tolerance) or the typed error kind, plus the shipped scenario set
//! with the recorded disposition of the native `at::linspace` result for each scenario.
pub(crate) mod extended;
mod oracle;
mod scenarios;
mod seeds;
#[cfg(test)]
mod tests;

use train_station::ErrorKind;

use crate::contract::ConstructionWords;
use crate::correctness::arange_typed::{Expected, judge_expected};
use crate::worker::{CaseRequest, WorkerOutcome};
use crate::{Fixture, ValidationError, ValidationErrorKind};
pub(in crate::correctness) use oracle::{narrowed, widened};
pub(in crate::correctness) use scenarios::native_of;
#[cfg(test)]
pub(in crate::correctness) use seeds::seed_case;
pub(in crate::correctness) use seeds::{cases, ledger_rows};

/// Scenario names of the typed linspace start with this; the legacy names are
/// `construction_{count}`.
pub(crate) const SCENARIO_PREFIX: &str = "linspace_typed_";

/// One count and pair of F32 endpoint patterns with the outcome the oracle prescribes for them.
#[derive(Clone, Debug, Eq, PartialEq)]
pub(crate) struct LinspaceScenario {
    endpoints: (u32, u32),
    count: u64,
    pub(in crate::correctness) expected: Expected,
}

impl LinspaceScenario {
    /// Pairs a request with its oracle outcome; a count the oracle neither materializes nor
    /// classes as a layout refusal is refused.
    pub(crate) fn new(endpoints: (u32, u32), count: u64) -> Result<Self, ValidationError> {
        let expected = oracle::expected(endpoints, count)?;

        Ok(Self {
            endpoints,
            count,
            expected,
        })
    }

    /// Recovers the scenario a construction wire carries; the wire must be a linspace request
    /// whose endpoint words fit F32 patterns and whose unused words are the fixed constants.
    pub(crate) fn decode(attributes: &[u8]) -> Result<Self, ValidationError> {
        let ConstructionWords([count, 23, 7, start, end, 0]) =
            ConstructionWords::decode(attributes)?
        else {
            return Err(ValidationError::new(
                ValidationErrorKind::Setup,
                "typed linspace attributes carry fixed seed words and no step word",
            ));
        };
        let (Ok(start), Ok(end)) = (u32::try_from(start), u32::try_from(end)) else {
            return Err(ValidationError::new(
                ValidationErrorKind::Setup,
                "typed linspace endpoint words exceed 32 bits",
            ));
        };

        Self::new((start, end), count)
    }

    /// The error kind the request must fail with, if any.
    pub(crate) const fn expected_error(&self) -> Option<ErrorKind> {
        match self.expected {
            Expected::Error(kind) => Some(kind),
            Expected::Values { .. } => None,
        }
    }

    /// Identity: both endpoint patterns, the count and the outcome.
    pub(crate) fn name(&self) -> String {
        let outcome = match self.expected {
            Expected::Values { .. } => "values".to_string(),
            Expected::Error(kind) => format!("error{kind:?}").to_lowercase(),
        };

        format!(
            "{SCENARIO_PREFIX}{:08x}_{:08x}_n{}_{outcome}",
            self.endpoints.0, self.endpoints.1, self.count,
        )
    }

    /// True when `outcome` is exactly what the oracle prescribes: shape `[count]` and the exact
    /// F32 bytes, or an atomic typed operation error of the expected kind.
    pub(crate) fn judge(&self, outcome: &WorkerOutcome) -> bool {
        judge_expected(&self.expected, outcome)
    }

    /// The 48-byte wire request: the count in word 0, the endpoint patterns in words 3 and 4.
    /// Words 1 and 2 are the constants of the legacy request and word 5 is unused by linspace.
    pub(crate) fn case_request(&self, case_id: &str) -> Result<CaseRequest, ValidationError> {
        Ok(CaseRequest::new(
            case_id,
            ("linspace", "1.0.0"),
            (self.wire().encode(), Fixture::new(vec![], vec![]).encode()?),
        ))
    }

    pub(crate) fn wire(&self) -> ConstructionWords {
        ConstructionWords([
            self.count,
            23,
            7,
            u64::from(self.endpoints.0),
            u64::from(self.endpoints.1),
            0,
        ])
    }
}
