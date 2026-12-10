//! Typed `randperm` scenarios on the unchanged 48-byte construction wire: a name that carries the
//! seed, counter, count and the expected outcome, an exact permutation oracle, a judge that
//! compares bytes (never a tolerance) or the typed error kind, and a separate permutation-law
//! judge for outcomes whose payload legitimately differs (another library's shuffle). Integer
//! bytes do not depend on the target or the math library. Dtype cells retain the I64 wire and
//! names and add I32 in word 5; shipped scenarios feed the construction cases and support ledger.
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
use crate::worker::{CaseRequest, WorkerOutcome};
use crate::{Fixture, ValidationError};
pub(in crate::correctness) use scenarios::native_of;
#[cfg(test)]
pub(in crate::correctness) use seeds::seed_case;
pub(in crate::correctness) use seeds::{cases, ledger_rows};

/// Scenario names of the typed randperm start with this; the legacy names are
/// `construction_{count}`.
pub(crate) const SCENARIO_PREFIX: &str = "randperm_typed_";

fn index_kind(kind: RangeKind) -> bool {
    matches!(
        kind,
        RangeKind::I8
            | RangeKind::U8
            | RangeKind::I16
            | RangeKind::I32
            | RangeKind::I64
            | RangeKind::F16
            | RangeKind::Bf16
            | RangeKind::F32
            | RangeKind::F64
    )
}

/// One key and count with the outcome the oracle prescribes for them.
#[derive(Clone, Debug, Eq, PartialEq)]
pub(crate) struct RandpermScenario {
    key: (u64, u64),
    kind: RangeKind,
    count: u64,
    pub(in crate::correctness) expected: Expected,
}

impl RandpermScenario {
    /// Pairs a request with its oracle outcome; a count the oracle neither materializes nor
    /// refuses before any value exists is refused.
    pub(crate) fn new(key: (u64, u64), count: u64) -> Result<Self, ValidationError> {
        Self::with_dtype(key, count, RangeKind::I64)
    }

    pub(crate) fn with_dtype(
        key: (u64, u64),
        count: u64,
        kind: RangeKind,
    ) -> Result<Self, ValidationError> {
        if !index_kind(kind) {
            return Err(ValidationError::setup("randperm output dtype"));
        }
        let expected = oracle::expected_with(key, count, kind)?;

        Ok(Self {
            key,
            kind,
            count,
            expected,
        })
    }

    /// Recovers the scenario a construction wire carries: count, seed, counter, two zero words and
    /// a dtype code (zero keeps I64).
    pub(crate) fn decode(attributes: &[u8]) -> Result<Self, ValidationError> {
        let ConstructionWords([count, seed, counter, 0, 0, code]) =
            ConstructionWords::decode(attributes)?
        else {
            return Err(ValidationError::setup(
                "typed randperm has unused range words",
            ));
        };

        let kind = crate::correctness::randint_typed::dtypes::decode(code)?;
        Self::with_dtype((seed, counter), count, kind)
    }

    /// The error kind the request must fail with, if any.
    pub(crate) const fn expected_error(&self) -> Option<ErrorKind> {
        match self.expected {
            Expected::Error(kind) => Some(kind),
            Expected::Values { .. } => None,
        }
    }

    /// Identity: the key, the count and the outcome.
    pub(crate) fn name(&self) -> String {
        let outcome = match self.expected {
            Expected::Values { .. } => "values".to_string(),
            Expected::Error(kind) => format!("error{kind:?}").to_lowercase(),
        };

        let legacy = format!(
            "{SCENARIO_PREFIX}s{:x}_c{:x}_n{}_{outcome}",
            self.key.0, self.key.1, self.count,
        );
        if self.kind == RangeKind::I64 {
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

    /// True when `outcome` is a bijection of `0..count` whose position/value cell counts are
    /// inside the uniform permutation law's window. Payloads are not compared, so this is the
    /// check for another library's shuffle; an error scenario has no permutation to judge.
    pub(crate) fn judge_distribution(&self, outcome: &WorkerOutcome) -> bool {
        match self.expected {
            Expected::Values { .. } => {
                crate::correctness::randint_typed::dtypes::widen(outcome, self.kind)
                    .is_some_and(|wide| judge::holds(self.count, &wide))
            }
            Expected::Error(_) => false,
        }
    }

    /// The 48-byte wire request: the count in word 0 and the key in words 1 and 2. Words 3-4
    /// are unused; word 5 is the dtype code (zero keeps I64).
    pub(crate) fn case_request(&self, case_id: &str) -> Result<CaseRequest, ValidationError> {
        Ok(CaseRequest::new(
            case_id,
            ("randperm", "splitmix-substreams-v1"),
            (self.wire().encode(), Fixture::new(vec![], vec![]).encode()?),
        ))
    }

    pub(crate) fn wire(&self) -> ConstructionWords {
        ConstructionWords([
            self.count,
            self.key.0,
            self.key.1,
            0,
            0,
            crate::correctness::randint_typed::dtypes::code(self.kind),
        ])
    }
}
