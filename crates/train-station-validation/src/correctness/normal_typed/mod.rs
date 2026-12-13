//! Typed `normal` scenarios on the unchanged 48-byte construction wire: a name that carries the
//! seed, counter, count, both parameter bit patterns and the expected outcome, an exact stream
//! oracle, a judge that compares bytes (never a tolerance) or the typed error kind, and a
//! separate libm-independent distribution judge for outcomes whose payload legitimately differs
//! (a native sampler's), which checks the declared `(loc, scale)`, the standard-value bound,
//! overflow and moments instead of the unit normal, plus the shipped scenario set with the
//! recorded disposition of the native sampler for each. Exact bytes hold for one target/libm
//! build.
mod judge;
mod oracle;
#[cfg(test)]
mod tests;
pub(in crate::correctness) use oracle::standard;
mod scenarios;
mod seeds;

use train_station::ErrorKind;

use crate::contract::ConstructionWords;
use crate::correctness::arange_typed::{Expected, judge_expected};
use crate::worker::{CaseRequest, WorkerOutcome};
use crate::{Fixture, ValidationError, ValidationErrorKind};
pub(in crate::correctness) use scenarios::native_of;
#[cfg(test)]
pub(in crate::correctness) use seeds::seed_case;
pub(in crate::correctness) use seeds::{cases, ledger_rows};

/// Scenario names of the typed normal start with this; the legacy names are
/// `construction_{count}`.
pub(crate) const SCENARIO_PREFIX: &str = "normal_typed_";

/// One key, parameters and count with the outcome the oracle prescribes for them.
#[derive(Clone, Debug, Eq, PartialEq)]
pub(crate) struct NormalScenario {
    key: (u64, u64),
    parameters: (u32, u32),
    count: u64,
    pub(in crate::correctness) expected: Expected,
}

impl NormalScenario {
    /// Pairs a request with its oracle outcome; a count the oracle neither materializes nor
    /// refuses before any value exists is refused.
    pub(crate) fn new(
        key: (u64, u64),
        parameters: (u32, u32),
        count: u64,
    ) -> Result<Self, ValidationError> {
        let expected = oracle::expected(key, parameters, count)?;

        Ok(Self {
            key,
            parameters,
            count,
            expected,
        })
    }

    /// Recovers the scenario a construction wire carries: count, seed, counter, then the `loc`
    /// and `scale` patterns, which must fit 32 bits, and an unused zero word.
    pub(crate) fn decode(attributes: &[u8]) -> Result<Self, ValidationError> {
        let ConstructionWords([count, seed, counter, loc, scale, 0]) =
            ConstructionWords::decode(attributes)?
        else {
            return Err(ValidationError::new(
                ValidationErrorKind::Setup,
                "typed normal attributes carry no sixth word",
            ));
        };

        let (Ok(loc), Ok(scale)) = (u32::try_from(loc), u32::try_from(scale)) else {
            return Err(ValidationError::new(
                ValidationErrorKind::Setup,
                "typed normal parameter words exceed 32 bits",
            ));
        };

        Self::new((seed, counter), (loc, scale), count)
    }

    /// The error kind the request must fail with, if any.
    pub(crate) const fn expected_error(&self) -> Option<ErrorKind> {
        match self.expected {
            Expected::Error(kind) => Some(kind),
            Expected::Values { .. } => None,
        }
    }

    /// Identity: both parameter patterns, the key, the count and the outcome.
    pub(crate) fn name(&self) -> String {
        let outcome = match self.expected {
            Expected::Values { .. } => "values".to_string(),
            Expected::Error(kind) => format!("error{kind:?}").to_lowercase(),
        };

        format!(
            "{SCENARIO_PREFIX}{:08x}_{:08x}_s{:x}_c{:x}_n{}_{outcome}",
            self.parameters.0, self.parameters.1, self.key.0, self.key.1, self.count,
        )
    }

    /// True when `outcome` is exactly what the oracle prescribes: shape `[count]` and the exact
    /// F32 bytes, or an atomic typed operation error of the expected kind.
    pub(crate) fn judge(&self, outcome: &WorkerOutcome) -> bool {
        judge_expected(&self.expected, outcome)
    }

    /// True when `outcome` holds `count` samples within the declared `(loc, scale)`'s reach with
    /// its moments, tails and overflow behavior. Payloads are not compared and no `ln`, `sqrt` or
    /// `cos` is called, so this is the check for another library's sampler; an error scenario has
    /// no distribution to judge.
    pub(crate) fn judge_distribution(&self, outcome: &WorkerOutcome) -> bool {
        match self.expected {
            Expected::Values { .. } => judge::holds(self.parameters, self.count, outcome),
            Expected::Error(_) => false,
        }
    }

    /// The 48-byte wire request: the count in word 0, the key in words 1 and 2, the parameter
    /// patterns in words 3 and 4. Word 5 is unused by normal.
    pub(crate) fn case_request(&self, case_id: &str) -> Result<CaseRequest, ValidationError> {
        Ok(CaseRequest::new(
            case_id,
            ("normal", "splitmix-substreams-v1"),
            (self.wire().encode(), Fixture::new(vec![], vec![]).encode()?),
        ))
    }

    pub(crate) fn wire(&self) -> ConstructionWords {
        ConstructionWords([
            self.count,
            self.key.0,
            self.key.1,
            u64::from(self.parameters.0),
            u64::from(self.parameters.1),
            0,
        ])
    }
}
