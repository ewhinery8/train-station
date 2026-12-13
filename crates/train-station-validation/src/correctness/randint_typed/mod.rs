//! Typed `randint` scenarios on the unchanged 48-byte construction wire: a name that carries the
//! seed, counter, count, both range endpoints (full I64 bit patterns) and the expected outcome,
//! an exact integer stream oracle, a judge that compares bytes (never a tolerance) or the typed
//! error kind, and a separate width-derived distribution judge for outcomes whose payload
//! legitimately differs (a native sampler's, which reduces a word by a plain `%`). Integer bytes
//! do not depend on the target or the math library. The shipped scenario set records the native
//! class of each scenario.
pub(crate) mod dtypes;
mod judge;
mod oracle;
mod scenarios;
mod seeds;
#[cfg(test)]
mod tests;

use train_station::ErrorKind;

use crate::contract::{ConstructionWords, RangeKind};
use crate::correctness::arange_typed::{Expected, judge_expected};
use crate::correctness::randint_typed::dtypes::SampleDtype;
use crate::worker::{CaseRequest, WorkerOutcome};
use crate::{Fixture, ValidationError};
pub(in crate::correctness) use scenarios::native_of;
#[cfg(test)]
pub(in crate::correctness) use seeds::seed_case;
pub(in crate::correctness) use seeds::{cases, ledger_rows};

/// Scenario names of the typed randint start with this; the legacy names are
/// `construction_{count}`.
pub(crate) const SCENARIO_PREFIX: &str = "randint_typed_";

/// One key, range and count with the outcome the oracle prescribes for them.
#[derive(Clone, Debug, Eq, PartialEq)]
pub(crate) struct RandintScenario {
    key: (u64, u64),
    range: (i64, i64),
    kind: SampleDtype,
    count: u64,
    pub(in crate::correctness) expected: Expected,
}

impl RandintScenario {
    /// Pairs a request with its oracle outcome; a count the oracle neither materializes nor
    /// refuses before any value exists is refused.
    pub(crate) fn new(
        key: (u64, u64),
        range: (i64, i64),
        count: u64,
    ) -> Result<Self, ValidationError> {
        Self::with_dtype(key, range, (count, RangeKind::I64.into()))
    }

    fn with_dtype(
        key: (u64, u64),
        range: (i64, i64),
        (count, kind): (u64, SampleDtype),
    ) -> Result<Self, ValidationError> {
        let expected = oracle::expected_with(key, range, (count, kind))?;

        Ok(Self {
            key,
            kind,
            range,
            count,
            expected,
        })
    }

    /// Recovers the scenario a construction wire carries: count, seed, counter, then `low` and
    /// `high` as two's-complement words, and a dtype code (zero keeps I64).
    pub(crate) fn decode(attributes: &[u8]) -> Result<Self, ValidationError> {
        let ConstructionWords([count, seed, counter, low, high, code]) =
            ConstructionWords::decode(attributes)?;
        let kind = SampleDtype::decode(code)?;
        Self::with_dtype((seed, counter), (low as i64, high as i64), (count, kind))
    }

    /// The error kind the request must fail with, if any.
    pub(crate) const fn expected_error(&self) -> Option<ErrorKind> {
        match self.expected {
            Expected::Error(kind) => Some(kind),
            Expected::Values { .. } => None,
        }
    }

    /// Identity: both endpoint patterns, the key, the count and the outcome.
    pub(crate) fn name(&self) -> String {
        let outcome = match self.expected {
            Expected::Values { .. } => "values".to_string(),
            Expected::Error(kind) => format!("error{kind:?}").to_lowercase(),
        };

        let legacy = format!(
            "{SCENARIO_PREFIX}{:016x}_{:016x}_s{:x}_c{:x}_n{}_{outcome}",
            self.range.0 as u64, self.range.1 as u64, self.key.0, self.key.1, self.count,
        );
        if self.kind == SampleDtype::Numeric(RangeKind::I64) {
            legacy
        } else {
            format!("{legacy}_{}", self.kind.dtype().name())
        }
    }

    /// True when `outcome` is exactly what the oracle prescribes: shape `[count]` and the exact
    /// requested integer bytes, or an atomic typed operation error of the expected kind.
    pub(crate) fn judge(&self, outcome: &WorkerOutcome) -> bool {
        judge_expected(&self.expected, outcome)
    }

    /// True when `outcome` holds `count` integer values in `[low, high)` whose bucket fractions are
    /// inside the width-derived window. Payloads are not compared, so this is the check for
    /// another library's sampler; an error scenario has no distribution to judge.
    pub(crate) fn judge_distribution(&self, outcome: &WorkerOutcome) -> bool {
        match self.expected {
            Expected::Values { .. } => dtypes::widen_samples(outcome, self.kind)
                .is_some_and(|wide| judge::holds(self.range, self.count, &wide)),
            Expected::Error(_) => false,
        }
    }

    /// The 48-byte wire request: the count in word 0, the key in words 1 and 2, `low` and `high`
    /// in words 3 and 4. Word 5 is the dtype code (zero keeps I64).
    pub(crate) fn case_request(&self, case_id: &str) -> Result<CaseRequest, ValidationError> {
        Ok(CaseRequest::new(
            case_id,
            ("randint", "splitmix-substreams-v1"),
            (self.wire().encode(), Fixture::new(vec![], vec![]).encode()?),
        ))
    }

    pub(crate) fn wire(&self) -> ConstructionWords {
        ConstructionWords([
            self.count,
            self.key.0,
            self.key.1,
            self.range.0 as u64,
            self.range.1 as u64,
            self.kind.code(),
        ])
    }
}
