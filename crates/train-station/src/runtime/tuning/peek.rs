//! Looking at a record without using it: inspection that counts and starts nothing.

use crate::kernel::SelectionKind;
use crate::runtime::tuning::record::{Candidate, RecordState};
use crate::runtime::tuning::stats::Payback;
use crate::runtime::tuning::subject::{Residency, Subject};
use crate::runtime::tuning::{TuningMode, TuningState};

/// What the table holds for a subject, as `Explanation` reports it.
pub(crate) struct Peek {
    pub(crate) selection: SelectionKind,
    /// The measured schedule the next call would run, if any.
    pub(crate) winner: Option<Candidate>,
    pub(crate) break_even: Option<u64>,
}

impl Peek {
    const fn analytical() -> Self {
        Self {
            selection: SelectionKind::Analytical,
            winner: None,
            break_even: None,
        }
    }
}

impl TuningState {
    /// Whether any tuning may influence a call.
    #[inline]
    pub(crate) const fn enabled(&self) -> bool {
        !matches!(self.policy.mode(), TuningMode::Disabled)
    }

    /// The selection a call takes when the table is not consulted.
    #[inline]
    pub(crate) const fn plain_selection(&self) -> SelectionKind {
        if self.enabled() {
            SelectionKind::Analytical
        } else {
            SelectionKind::Disabled
        }
    }

    /// True while a trial step or a quiet scope runs on this owner.
    #[inline]
    pub(crate) fn is_busy(&self) -> bool {
        self.busy.get()
    }

    /// The record for `subject` exactly as a call would find it, without a hit count,
    /// a cooldown step, a sketch sighting, a session or a hardware rebind.
    pub(crate) fn peek(&self, subject: &dyn Subject) -> Peek {
        if subject.residency() == Residency::Cold {
            return Peek::analytical();
        }

        let Some(fingerprint) = subject.fingerprint() else {
            return Peek::analytical();
        };

        let table = self.table.borrow();
        if table.hardware() != Some(subject.runtime().cpu_hardware().fingerprint()) {
            return Peek::analytical();
        }
        let Some(found) = table.probe(fingerprint, |bytes| subject.matches(bytes)) else {
            return Peek::analytical();
        };

        let record = found.record;
        let evidence = record.evidence;
        let break_even = Payback::new(
            evidence.extra_cost_nanos,
            u64::from(
                evidence
                    .baseline_nanos
                    .saturating_sub(evidence.winner_nanos),
            ),
            u64::from(evidence.uncertainty_nanos),
        )
        .break_even();

        match record.state.get() {
            RecordState::Measured => Peek {
                selection: SelectionKind::Measured,
                winner: Some(record.winner),
                break_even,
            },
            RecordState::Inconclusive => Peek {
                selection: SelectionKind::Inconclusive,
                winner: None,
                break_even: None,
            },
            RecordState::Stale => Peek {
                selection: SelectionKind::Stale,
                winner: None,
                break_even: None,
            },
            RecordState::Analytical | RecordState::Declined(_) | RecordState::Imported => {
                Peek::analytical()
            }
        }
    }
}
