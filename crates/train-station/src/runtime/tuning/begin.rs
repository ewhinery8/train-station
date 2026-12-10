//! Starting, finding and abandoning the live session of an owner.

use std::cell::Cell;

use crate::runtime::tuning::TuningState;
use crate::runtime::tuning::candidates::{Hint, shortlist_of};
use crate::runtime::tuning::observe::{Carry, Keyed};
use crate::runtime::tuning::session::{Session, Verdict};
use crate::runtime::tuning::stats::{Counter, TuningDecline};
use crate::runtime::tuning::subject::{Barren, Subject};
use crate::runtime::tuning::{Rigor, TuningMode};

/// Calls with other keys after which a live session is abandoned.
const FOREIGN_LIMIT: u32 = 256;

impl TuningState {
    /// Whether a new session may begin: none is live and the owner budget remains.
    pub(super) fn may_start(&self) -> bool {
        if self.active.get().is_some() || self.policy.mode() != TuningMode::Automatic {
            return false;
        }
        if self.owner_spent.get() >= self.owner_nanos() {
            self.counters.bump(Counter::OwnerBudgetExhausted);
            self.counters.decline(TuningDecline::BudgetExhausted);
            return false;
        }

        true
    }

    pub(super) fn owner_nanos(&self) -> u64 {
        u64::try_from(self.policy.owner_budget().as_nanos()).unwrap_or(u64::MAX)
    }

    /// True when the live session belongs to exactly this key. Any other call counts
    /// against the session and eventually abandons it.
    pub(super) fn session_is(&self, fingerprint: u64, subject: &dyn Subject) -> bool {
        let Some(active) = self.active.get() else {
            return false;
        };

        if active == fingerprint
            && self
                .session
                .borrow()
                .as_ref()
                .is_some_and(|session| subject.matches(&session.key))
        {
            self.foreign.set(0);
            return true;
        }

        let foreign = self.foreign.get() + 1;
        self.foreign.set(foreign);
        if foreign >= FOREIGN_LIMIT && !self.busy.get() {
            self.abandon();
        }
        false
    }

    fn abandon(&self) {
        let Some(mut session) = self.session.borrow_mut().take() else {
            return;
        };
        self.counters.bump(Counter::Abandoned);
        let verdict = Verdict::Inconclusive(Default::default());
        self.active.set(None);
        let record = self.build_record(&mut session, verdict);
        self.store(record);
    }

    /// The most schedules a session shortlists.
    pub(super) fn shortlist_limit(&self) -> usize {
        usize::from(match self.policy.rigor() {
            Rigor::Exhaustive => self.policy.exhaustive_candidates(),
            _ => self.policy.candidates(),
        })
    }

    /// The shortlist bound: candidate count, bucket hints and the trial worker ceiling.
    pub(super) fn shortlist_bound<'a>(&self, hints: &'a [Hint]) -> (usize, &'a [Hint], u32) {
        (self.shortlist_limit(), hints, self.trial_limit(u32::MAX))
    }

    /// Schedules neighbouring shape buckets won with, as proposals for this key.
    pub(super) fn bucket_hints(&self, subject: &dyn Subject) -> Vec<Hint> {
        self.table.borrow().hints(subject.bucket_fingerprint())
    }

    /// Builds the shortlist and the live session for a key. False means none began;
    /// a key that can never be tuned gets a declined record so it is not retried.
    pub(super) fn start(&self, keyed: &Keyed<'_>, carry: Option<Carry>) -> bool {
        let Keyed {
            subject, incumbent, ..
        } = *keyed;
        let started = self.now();
        let Some((fingerprint, bytes)) = subject.owned() else {
            self.counters.decline(TuningDecline::KeyTooLarge);
            return false;
        };

        let hints = self.bucket_hints(subject);
        let context = (subject.bucket_fingerprint(), subject.residency());
        let list = match shortlist_of(subject, incumbent, self.shortlist_bound(&hints)) {
            Ok(list) => list,
            Err(barren) => {
                let reason = match barren {
                    Barren::NotReplayable => TuningDecline::NotReplayable,
                    Barren::NoCandidates { omitted } => {
                        self.counters.add(Counter::Omitted, omitted as u64);
                        TuningDecline::NoCandidates
                    }
                };
                let mut empty =
                    Session::new((fingerprint, bytes), vec![incumbent]).with_context(context);
                self.finish(&mut empty, Verdict::Declined(reason));
                return false;
            }
        };

        self.counters.add(Counter::Omitted, list.omitted as u64);
        let mut session = Session::new((fingerprint, bytes), list.candidates).with_context(context);

        if let Some(carry) = carry {
            self.counters.bump(Counter::Retunes);
            let previous = carry.previous.map(|winner| session.adopt(winner));
            session.retune(previous, (carry.quarantine, carry.staleness));
        }

        let elapsed = self.now().saturating_sub(started);
        session.charge_enumeration(elapsed);
        self.counters.add(Counter::EnumerationNanos, elapsed);
        self.counters.bump(Counter::Sessions);
        self.active.set(Some(fingerprint));
        self.foreign.set(0);
        *self.session.borrow_mut() = Some(session);

        true
    }

    /// Runs `body` as a replay: nested tuning is off and nothing is traced, exactly as
    /// in a trial step. Restores whatever the flag was before.
    pub(crate) fn quiet<T>(&self, body: impl FnOnce() -> T) -> T {
        Self::flagged(&self.busy, body)
    }

    /// Runs `body` as production inside a compiled application: nested tuning is off
    /// but the work is traced like any production call.
    pub(crate) fn contained<T>(&self, body: impl FnOnce() -> T) -> T {
        Self::flagged(&self.contained, body)
    }

    fn flagged<T>(flag: &Cell<bool>, body: impl FnOnce() -> T) -> T {
        struct Restore<'a>(&'a Cell<bool>, bool);
        impl Drop for Restore<'_> {
            fn drop(&mut self) {
                self.0.set(self.1);
            }
        }

        let _restore = Restore(flag, flag.replace(true));
        body()
    }
}
