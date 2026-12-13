//! A bounded result of one explicit preparation, independent of production traces.

use std::cell::Cell;

use crate::runtime::tuning::TuningDecline;

/// What explicit preparation achieved for its representative binding.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
#[non_exhaustive]
pub enum PreparationOutcome {
    /// A compatible measured record was retained, without new trials.
    Reused,
    /// This call measured and retained a choice.
    Measured,
    /// Estimate rigor kept the analytical choice without measurement.
    Estimate,
    /// Trials did not establish a retained measured choice, or tuning was busy.
    Inconclusive,
    /// The binding could not be prepared for this reason.
    Declined(TuningDecline),
}

/// The result of one preparation by [`Runtime::prepare_report`](crate::Runtime::prepare_report).
///
/// It promises neither resident workspace nor a completed production result; changed
/// bindings and resources still recheck eligibility.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
pub struct PreparationReport {
    outcome: PreparationOutcome,
    trial_runs: u64,
}

impl PreparationReport {
    pub(super) const fn new(outcome: PreparationOutcome, trial_runs: u64) -> Self {
        Self {
            outcome,
            trial_runs,
        }
    }

    /// The outcome for the representative binding.
    #[inline]
    pub const fn outcome(&self) -> PreparationOutcome {
        self.outcome
    }

    /// Successful private trial runs for this subject, including its reference.
    #[inline]
    pub const fn trial_runs(&self) -> u64 {
        self.trial_runs
    }

    /// Whether this binding has a retained measured choice at preparation return.
    #[inline]
    pub const fn is_measured(&self) -> bool {
        matches!(
            self.outcome,
            PreparationOutcome::Reused | PreparationOutcome::Measured
        )
    }
}

/// Only explicit reporting installs a capture. Nested preparation and unwind restore
/// its caller's capture; ordinary dispatch never reads or writes this cell.
pub(super) struct Capture<'a> {
    cell: &'a Cell<Option<PreparationReport>>,
    previous: Option<PreparationReport>,
}

impl<'a> Capture<'a> {
    pub(super) fn new(cell: &'a Cell<Option<PreparationReport>>) -> Self {
        let initial =
            PreparationReport::new(PreparationOutcome::Declined(TuningDecline::Unsupported), 0);
        Self {
            cell,
            previous: cell.replace(Some(initial)),
        }
    }

    #[inline]
    pub(super) fn report(&self) -> PreparationReport {
        self.cell.get().expect("explicit preparation capture")
    }
}

impl Drop for Capture<'_> {
    fn drop(&mut self) {
        self.cell.set(self.previous);
    }
}

#[cfg(test)]
mod tests;
