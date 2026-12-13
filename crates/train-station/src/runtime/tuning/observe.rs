//! The dispatch hooks: resolve a call against the record table before it runs, then
//! sample it or advance a session after it has published.

use crate::execution::TrialSubject;
use crate::kernel::{
    CostInput, FallbackReason, KernelConfiguration, SelectedSchedule, SelectionKind, estimate_cost,
};
use crate::operation::OutputAlias;
use crate::runtime::Runtime;
use crate::runtime::tuning::adopt::Adoption;
use crate::runtime::tuning::candidates::Call;
use crate::runtime::tuning::key::{KeyFacts, attribute_key};
use crate::runtime::tuning::operation_case::OperationCase;
use crate::runtime::tuning::record::{Candidate, RecordState};
use crate::runtime::tuning::stats::{Counter, TuningDecline};
use crate::runtime::tuning::subject::{KeyCache, Residency, Subject};
use crate::runtime::tuning::table::{Found, Slot};
use crate::runtime::tuning::{Rigor, TuningMode, TuningState};

/// Multiplier of the byte gate for a call whose analytical choice is serial.
pub(crate) const SERIAL_BYTES_FACTOR: u64 = 8;

/// What the dispatch does with this call after it has published.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
pub(crate) enum Follow {
    Nothing,
    /// Time the production span and judge the winner's confidence.
    Sample(Slot),
    /// Advance the live session by one pair.
    Step,
}

/// What the table said about a call. The schedule itself is rewritten in place.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
pub(crate) struct Resolution {
    pub(crate) selection: SelectionKind,
    pub(crate) follow: Follow,
    /// The record a measured winner came from, for the smaller-grant ladder.
    pub(crate) slot: Option<Slot>,
    /// The measured schedule to run instead of the analytical incumbent.
    pub(crate) winner: Option<Candidate>,
}

impl Resolution {
    #[inline]
    pub(crate) const fn plain(selection: SelectionKind) -> Self {
        Self {
            selection,
            follow: Follow::Nothing,
            slot: None,
            winner: None,
        }
    }

    #[inline]
    const fn following(mut self, follow: Follow) -> Self {
        self.follow = follow;
        self
    }
}

/// A subject with its key: what a hit, a miss or a session start needs.
pub(super) struct Keyed<'c> {
    pub(super) subject: &'c dyn Subject,
    pub(super) fingerprint: u64,
    pub(super) incumbent: Candidate,
}

/// What a stale or inconclusive record carries into its retune.
pub(super) struct Carry {
    pub(super) previous: Option<Candidate>,
    pub(super) quarantine: u64,
    pub(super) staleness: u8,
}

impl TuningState {
    /// The work gate every subject passes first. `Err` is the selection the call takes
    /// without touching the table.
    ///
    /// `work` is the issued bytes, the flops and the workers of the analytical choice.
    /// An analytically serial call can gain no team from tuning: its remaining
    /// alternatives (tail and ISA variants) stream at the same rate, so the byte gate is
    /// [`SERIAL_BYTES_FACTOR`] times higher and the lookup is not paid on calls that are
    /// only a few microseconds long. The flop gate is unchanged: blocking alternatives
    /// matter to a serial matmul.
    ///
    /// Disabled costs a byte read and a branch; a call below the work gate costs two
    /// compares more.
    #[inline]
    pub(crate) fn gate(&self, work: (u64, u64, u32)) -> Result<(), SelectionKind> {
        let (issued_bytes, flops, workers) = work;
        let policy = &self.policy;

        if policy.mode() == TuningMode::Disabled {
            return Err(SelectionKind::Disabled);
        }

        let bytes = policy.gate_issued_bytes();
        let bytes = if workers > 1 {
            bytes
        } else {
            bytes.saturating_mul(SERIAL_BYTES_FACTOR)
        };

        if (issued_bytes < bytes && flops < policy.gate_flops())
            || self.busy.get()
            || self.contained.get()
            || policy.rigor() == Rigor::Estimate
        {
            return Err(SelectionKind::Analytical);
        }

        Ok(())
    }

    /// Consults the table for a single-operation call whose analytical choice is
    /// `selected`, replacing it with the record's winner on a measured hit.
    #[inline]
    pub(crate) fn resolve<'a>(
        &self,
        call: impl FnOnce() -> Call<'a>,
        selected: &mut SelectedSchedule<'a>,
    ) -> Resolution {
        let work = selected.configuration.work();
        let workers = selected.configuration.workers();

        if let Err(kind) = self.gate((work.issued_bytes(), work.flops(), workers)) {
            return Resolution::plain(kind);
        }

        let call = call();
        let incumbent = Candidate::incumbent(selected.kernel_index, selected.configuration);
        let resolution = self.resolve_operation(&call, incumbent);

        if let Some(winner) = resolution.winner {
            *selected = install(&call, winner);
        }

        resolution
    }

    pub(super) fn ineligible(
        call: &Call<'_>,
        configuration: KernelConfiguration,
    ) -> Option<TuningDecline> {
        let descriptor = call.descriptor;
        if !call.runtime.dispatch_mode().is_automatic() {
            Some(TuningDecline::ForcedDispatch)
        } else if !call.signature.numerics.is_strict() {
            Some(TuningDecline::Numerics)
        } else if !descriptor.effects().is_pure()
            || !descriptor.failure().is_content_total()
            || !configuration.replay()
        {
            Some(TuningDecline::NotReplayable)
        } else if descriptor
            .aliases()
            .iter()
            .any(|alias| !matches!(alias, OutputAlias::Fresh))
        {
            Some(TuningDecline::NonFreshOutputs)
        } else if call.tracked {
            Some(TuningDecline::TrackedInputs)
        } else {
            None
        }
    }

    #[inline(never)]
    fn resolve_operation(&self, call: &Call<'_>, incumbent: Candidate) -> Resolution {
        let analytical = Resolution::plain(SelectionKind::Analytical);
        #[cfg(feature = "validation")]
        let lookup_existing = self.lookup_existing.get() || self.fixture_capture.get();
        #[cfg(not(feature = "validation"))]
        let lookup_existing = false;

        if let Some(reason) = Self::ineligible(call, incumbent.configuration)
            && (!lookup_existing || reason != TuningDecline::TrackedInputs)
        {
            if !lookup_existing {
                self.counters.decline(reason);
            }
            return analytical;
        }

        let mut shared = None;
        let Some(attributes) = attribute_key(call, &mut shared) else {
            if !lookup_existing {
                self.counters.decline(TuningDecline::NotReplayable);
            }
            return analytical;
        };

        let case = OperationCase {
            call,
            facts: KeyFacts::of(call, attributes),
            key: KeyCache::new(),
        };

        self.resolve_subject(&case, incumbent)
    }

    /// Declines an ineligible subject, counted by reason, and resolves any other.
    pub(crate) fn resolve_eligible(
        &self,
        subject: &dyn Subject,
        incumbent: Candidate,
    ) -> Resolution {
        if let Some(reason) = subject.ineligible(&incumbent) {
            #[cfg(feature = "validation")]
            if self.lookup_existing.get() {
                return Resolution::plain(SelectionKind::Analytical);
            }
            self.counters.decline(reason);
            return Resolution::plain(SelectionKind::Analytical);
        }
        self.resolve_subject(subject, incumbent)
    }

    /// Resolves an eligible subject against the table: a measured winner on a hit, the
    /// analytical incumbent otherwise, a session started once the key has recurred.
    pub(crate) fn resolve_subject(
        &self,
        subject: &dyn Subject,
        incumbent: Candidate,
    ) -> Resolution {
        #[cfg(feature = "validation")]
        if self.fixture_capture.get() {
            if let Some((fingerprint, key)) = subject.owned() {
                let mut table = self.fixture_table.borrow_mut();
                table.bind(subject.runtime().cpu_hardware().fingerprint());
                table.insert(crate::runtime::tuning::record::Record::new(
                    fingerprint,
                    key,
                    incumbent,
                ));
            }
            return Resolution::plain(SelectionKind::Analytical);
        }

        #[cfg(feature = "validation")]
        if self.lookup_existing.get() {
            let record = self.peek(subject);
            return Resolution {
                selection: record.selection,
                follow: Follow::Nothing,
                slot: None,
                winner: record.winner.or_else(|| {
                    (record.selection == SelectionKind::Analytical)
                        .then(|| self.fixture_winner(subject))
                        .flatten()
                }),
            };
        }

        let analytical = Resolution::plain(SelectionKind::Analytical);
        if subject.residency() == Residency::Cold {
            self.counters.decline(TuningDecline::Cold);
            return analytical;
        }
        let Some(fingerprint) = subject.fingerprint() else {
            self.counters.decline(TuningDecline::KeyTooLarge);
            return analytical;
        };

        self.bind_hardware(subject.runtime());
        let keyed = Keyed {
            subject,
            fingerprint,
            incumbent,
        };

        let table = self.table.borrow();
        let Some(found) = table.probe(fingerprint, |bytes| subject.matches(bytes)) else {
            drop(table);
            return self.resolve_miss(&keyed);
        };

        if found.record.state.get() == RecordState::Imported {
            let adoption = Adoption::of(found.record);
            drop(table);
            return self.adopt(&keyed, adoption);
        }

        let (mut resolution, retune) = self.hit(&found);
        let carry = retune.then(|| Carry {
            previous: (found.record.state.get() == RecordState::Stale)
                .then_some(found.record.winner),
            quarantine: found.record.quarantine,
            staleness: found.record.staleness.get(),
        });
        drop(table);

        if self.session_is(fingerprint, subject) {
            resolution.follow = Follow::Step;
        } else if let Some(carry) = carry
            && self.may_start()
            && self.start(&keyed, Some(carry))
        {
            resolution.follow = Follow::Step;
        }

        resolution
    }

    /// The record's verdict for a hit, and whether its cooldown has elapsed.
    fn hit(&self, found: &Found<'_>) -> (Resolution, bool) {
        let record = found.record;
        let hits = record.hit();
        self.counters.bump(Counter::Hits);

        match record.state.get() {
            RecordState::Measured => {
                let follow = if hits.is_multiple_of(self.policy.stale_period()) {
                    Follow::Sample(found.slot)
                } else {
                    Follow::Nothing
                };

                let resolution = Resolution {
                    selection: SelectionKind::Measured,
                    follow,
                    slot: Some(found.slot),
                    winner: Some(record.winner),
                };
                (resolution, false)
            }
            RecordState::Analytical | RecordState::Declined(_) | RecordState::Imported => {
                (Resolution::plain(SelectionKind::Analytical), false)
            }
            RecordState::Inconclusive => (
                Resolution::plain(SelectionKind::Inconclusive),
                record.cool(),
            ),
            RecordState::Stale => (Resolution::plain(SelectionKind::Stale), record.cool()),
        }
    }

    /// A key with no record: count it, and start a session once it has recurred.
    fn resolve_miss(&self, keyed: &Keyed<'_>) -> Resolution {
        let fingerprint = keyed.fingerprint;
        let analytical = Resolution::plain(SelectionKind::Analytical);

        if self.session_is(fingerprint, keyed.subject) {
            return analytical.following(Follow::Step);
        }
        if self.policy.mode() != TuningMode::Automatic {
            return analytical;
        }

        let reuse = self.policy.minimum_reuse();
        let seen = u32::from(self.table.borrow_mut().sight(fingerprint));
        if seen >= reuse && self.may_start() {
            self.table.borrow_mut().forget(fingerprint);
            self.counters.bump(Counter::Promotions);
            if self.start(keyed, None) {
                return analytical.following(Follow::Step);
            }
        }

        analytical
    }

    #[cfg(feature = "validation")]
    fn fixture_winner(&self, subject: &dyn Subject) -> Option<Candidate> {
        let fingerprint = subject.fingerprint()?;
        let table = self.fixture_table.borrow();

        if table.hardware() != Some(subject.runtime().cpu_hardware().fingerprint()) {
            return None;
        }
        let record = table.probe(fingerprint, |key| subject.matches(key))?.record;
        self.fixture_hits
            .set(self.fixture_hits.get().saturating_add(1));
        Some(record.winner)
    }

    /// Flushes the table when the machine fingerprint changed since its records.
    pub(super) fn bind_hardware(&self, runtime: &Runtime) {
        let hardware = runtime.cpu_hardware().fingerprint();
        if self.table.borrow().hardware() != Some(hardware) {
            self.table.borrow_mut().bind(hardware);
        }
    }

    /// Hook after the call published: sample its span or advance the session.
    pub(crate) fn after_publication(
        &self,
        (follow, span): (Follow, Option<u64>),
        subject: &TrialSubject<'_>,
    ) {
        match follow {
            Follow::Nothing => {}
            Follow::Sample(slot) => {
                if let Some(nanos) = span
                    && let Some(record) = self.table.borrow().record_at(slot)
                    && record.observe(nanos, &self.policy)
                {
                    self.counters.bump(Counter::StaleMarks);
                }
            }
            Follow::Step => self.step(subject),
        }
    }
}

/// The measured winner as the schedule a dispatch runs.
fn install<'a>(call: &Call<'a>, winner: Candidate) -> SelectedSchedule<'a> {
    let configuration = winner.configuration;
    let bandwidth = configuration.traversal().elementwise_bandwidth();

    SelectedSchedule {
        kernel: &call.runtime.catalog().kernels()[winner.kernel_index as usize],
        kernel_index: winner.kernel_index,
        configuration,
        cost: estimate_cost(CostInput::from_work(
            configuration.workers(),
            configuration.work(),
            bandwidth,
        )),
        fallback: FallbackReason::Selected,
    }
}
