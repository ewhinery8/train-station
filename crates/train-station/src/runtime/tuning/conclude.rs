//! Running and concluding sessions: one step per call, the verdict, the stored record.

use std::mem;

use crate::execution::TrialSubject;
use crate::kernel::KernelConfiguration;
use crate::runtime::tuning::TuningState;
use crate::runtime::tuning::record::{Record, RecordState};
use crate::runtime::tuning::session::{Host, Progress, Session, Verdict};
use crate::runtime::tuning::stats::{Counter, Payback};
use crate::runtime::tuning::subject::Subject;
use crate::runtime::tuning::table::Slot;
use crate::runtime::tuning::trial::TrialSlot;

impl TuningState {
    /// Runs at most one trial pair. Never waits: production work, the process slot
    /// cap and the time budgets are checked first.
    pub(super) fn step(&self, subject: &TrialSubject<'_>) {
        if subject.runtime().cpu_executor().production_waiting() {
            self.counters.bump(Counter::Yielded);
            return;
        }

        let allowance = match self.reserve_trial(subject) {
            Ok(allowance) => allowance,
            Err(reason) => {
                let session = self.session.borrow_mut().take();
                if let Some(mut session) = session {
                    self.active.set(None);
                    self.finish(&mut session, Verdict::Declined(reason));
                }
                return;
            }
        };

        let Some(slot) = TrialSlot::try_acquire() else {
            self.counters.bump(Counter::SlotDenied);
            return;
        };

        let Some(referent) = self.quiet(|| subject.referent()) else {
            drop(slot);
            self.skip_step();
            return;
        };

        self.charge(referent.nanos());
        self.counters
            .add(Counter::ValidationNanos, referent.nanos());

        let limit_nanos =
            u64::try_from(self.policy.session_budget().as_nanos()).unwrap_or(u64::MAX);
        let owner_nanos = Some(self.owner_nanos().saturating_sub(self.owner_spent.get()));

        let host = Host {
            state: self,
            subject,
            reference: referent.reference(),
            limit_nanos,
            owner_nanos,
            reference_nanos: referent.nanos(),
        };

        self.advance(&host);
        drop(referent);
        drop(slot);
        drop(allowance);

        if self.active.get().is_none() {
            // The session ended with this step: its private blocks are in the ready
            // cache and the call's own outputs are still live.
            subject.release_residue();
        }
    }

    /// A step that found nothing to compare with: counted, and after enough of them
    /// the session ends without a verdict so it cannot hold the owner's one slot.
    fn skip_step(&self) {
        self.counters.bump(Counter::GrantShort);
        let mut guard = self.session.borrow_mut();
        let Some(session) = guard.as_mut() else {
            return;
        };

        if session.skip() {
            let Some(mut session) = guard.take() else {
                return;
            };
            drop(guard);
            self.active.set(None);
            self.finish(&mut session, Verdict::Inconclusive(Default::default()));
        }
    }

    /// Advances the live session once and stores its record if it concluded.
    fn advance(&self, host: &Host<'_>) {
        let Some(session) = self.session.borrow_mut().take() else {
            return;
        };

        self.busy.set(true);
        let mut running = Running {
            state: self,
            session: Some(session),
        };
        let progress = running
            .session
            .as_mut()
            .expect("session taken above")
            .advance(host);
        match progress {
            Progress::Continue | Progress::Skipped => {}
            Progress::Finished(verdict) => {
                let mut session = running.session.take().expect("session taken above");
                drop(running);
                self.active.set(None);
                self.finish(&mut session, verdict);
            }
        }
    }

    /// Turns a verdict into the stored record of its key.
    pub(crate) fn finish(&self, session: &mut Session, verdict: Verdict) {
        let record = self.build_record(session, verdict);
        self.store(record);
    }

    pub(super) fn build_record(&self, session: &mut Session, verdict: Verdict) -> Record {
        let incumbent = session.incumbent();
        let mut record = Record::new(session.fingerprint, mem::take(&mut session.key), incumbent);
        record.quarantine = session.quarantine;
        record.staleness.set(session.staleness);
        record.residency = session.residency;

        match verdict {
            Verdict::Measured {
                winner,
                evidence,
                ladder,
            } => {
                self.counters.bump(Counter::Measured);
                self.table.borrow_mut().note_bucket(
                    session.bucket,
                    (winner.kernel_index, winner.configuration.parameters()),
                );
                self.note_team_bytes(&winner);
                record.state.set(RecordState::Measured);
                record.winner = winner;
                record.ladder = ladder.into_boxed_slice();
                record.evidence = evidence;
                self.payback.set(Some(Payback::new(
                    evidence.extra_cost_nanos,
                    u64::from(
                        evidence
                            .baseline_nanos
                            .saturating_sub(evidence.winner_nanos),
                    ),
                    u64::from(evidence.uncertainty_nanos),
                )));
            }
            Verdict::Inconclusive(evidence) => {
                self.counters.bump(Counter::Inconclusive);
                record.evidence = evidence;
                record.state.set(RecordState::Inconclusive);
                record.cooldown.set(record.cooldown_for(&self.policy));
                record
                    .staleness
                    .set(record.staleness.get().saturating_add(1).min(8));
            }
            Verdict::Declined(reason) => {
                self.counters.decline(reason);
                record.state.set(RecordState::Declined(reason));
            }
            Verdict::Analytical => record.state.set(RecordState::Analytical),
        }

        record
    }

    pub(super) fn store(&self, record: Record) {
        let inserted = self.table.borrow_mut().insert(record);
        self.counters
            .add(Counter::Evictions, u64::from(inserted.evicted));
    }

    /// The best measured schedule of a smaller worker class for a grant of `team`.
    pub(crate) fn ladder_pick(
        &self,
        slot: Option<Slot>,
        team: usize,
    ) -> Option<KernelConfiguration> {
        let pick = self
            .table
            .borrow()
            .record_at(slot?)?
            .ladder_pick(team)?
            .configuration;
        self.counters.bump(Counter::LadderFallbacks);
        Some(pick)
    }

    pub(crate) fn table_has(&self, fingerprint: u64, subject: &dyn Subject) -> Option<RecordState> {
        self.table
            .borrow()
            .probe(fingerprint, |bytes| subject.matches(bytes))
            .map(|found| found.record.state.get())
    }
}

/// Returns a taken session on unwind and clears the busy flag.
pub(crate) struct Running<'a> {
    pub(crate) state: &'a TuningState,
    pub(crate) session: Option<Session>,
}

impl Drop for Running<'_> {
    fn drop(&mut self) {
        self.state.busy.set(false);
        if let Some(session) = self.session.take() {
            *self.state.session.borrow_mut() = Some(session);
        }
    }
}
