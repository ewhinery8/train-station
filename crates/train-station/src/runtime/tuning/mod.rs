//! Bounded autotuning state owned by one runtime.
//!
//! A runtime that is allowed to tune keeps, per owner: a validated [`TuningPolicy`], a
//! bounded record table keyed by the exact invocation, one live session, and counters.
//! Production runs and publishes first; trials replay the call afterwards on private
//! outputs under a tuning-priority grant, so a trial can neither change a published
//! result nor delay production work beyond one pair.
//!
//! Ownership and ordering at the dispatch hook, by cell:
//!
//! - `table` (`RefCell`): borrowed shared for a hit and for slot lookups, mutably to
//!   insert, count a sighting or flush. Every borrow is released before extension code
//!   (a kernel, a trial) runs, and none is held across a call that can tune.
//! - `session` (`RefCell<Option<_>>`): taken out for the duration of a step, so the
//!   cell is empty while kernels run; a guard puts it back on unwind.
//! - `busy` (`Cell`): set while a step runs. A dispatch made from inside a trial sees
//!   it and neither resolves nor starts anything: trials never recurse.
//! - `contained` (`Cell`): set while production runs inside a compiled application. The
//!   application is one subject, so nothing inside it starts or serves another and a
//!   variant session never stacks on a tiled or single-operation session.
//! - Production publishes (`ExecState::InTheClear`) before the hook runs, so nothing
//!   a trial does can reach a published output or a failure.
//!
//! Three kinds of subject share the engine through [`Subject`]: one dispatched operation,
//! one tiled region (a schedule of the plan's finite list), and one compiled definition
//! (a variant, or the complete source). A subject streams its exact key and a coarser
//! shape-bucket key, names its residency class and lists its legal candidates; the table,
//! the session and the export format see nothing else. Records are exported and imported
//! as caller-owned bytes (see `transfer`); an imported record is revalidated by the first
//! call that finds it (see `adopt`).

mod adopt;
mod allowance;
mod begin;
mod candidates;
mod conclude;
mod diagnostic;
mod digest;
mod hint;
mod implementations;
mod key;
mod measure;
mod observe;
mod operation_case;
mod peek;
mod policy;
mod preparation_report;
mod prepare;
mod record;
mod session;
mod stats;
mod subject;
mod table;
#[cfg(test)]
mod tests;
mod tiled_case;
mod transfer;
mod trial;
mod wire;

pub use diagnostic::{MAX_DIAGNOSTICS, QuarantineReason, TuningDiagnostic};
pub use digest::{CatalogRevision, HardwareFingerprint};
pub use policy::{MAX_TUNING_CANDIDATES, Rigor, TuningMode, TuningPolicy};
pub use preparation_report::{PreparationOutcome, PreparationReport};
pub use stats::{Payback, TuningDecline, TuningStats};

pub use transfer::{ImportOutcome, ImportReport};

pub(crate) use candidates::Call;
pub(crate) use observe::{Follow, Resolution};
pub(crate) use record::Candidate;
pub(crate) use stats::Counter;
pub(crate) use subject::{Barren, Frame, KeyCache, Kind, Order, Proposed, Residency, Subject};
#[cfg(test)]
pub(crate) use tests::trial_hooks::after_trial;
pub(crate) use tiled_case::TiledCase;

use std::cell::{Cell, RefCell};
use std::sync::OnceLock;
use std::time::Instant;

use crate::runtime::{Runtime, WorkerClasses};
use session::Session;
use stats::Counters;
use table::Timetable;

/// Nanoseconds from a monotonic origin. Injected so tests can drive time.
pub(crate) type Clock = fn() -> u64;

fn monotonic_nanos() -> u64 {
    static ORIGIN: OnceLock<Instant> = OnceLock::new();
    u64::try_from(ORIGIN.get_or_init(Instant::now).elapsed().as_nanos()).unwrap_or(u64::MAX)
}

/// Per-owner tuning state. A fork starts empty with the same policy.
pub(crate) struct TuningState {
    policy: TuningPolicy,
    /// The live trial ceiling; starts as the policy's and is the only field that changes.
    trial_workers: Cell<Option<u32>>,
    clock: Clock,
    table: RefCell<Timetable>,
    session: RefCell<Option<Session>>,
    /// Fingerprint of the live session's key, mirrored so a call needs no borrow.
    active: Cell<Option<u64>>,
    /// Calls with other keys since the live session last advanced.
    foreign: Cell<u32>,
    busy: Cell<bool>,
    /// Installed only for the duration of an explicit reporting call.
    preparation: Cell<Option<PreparationReport>>,
    scratch_held: Cell<u64>,
    #[cfg(test)]
    scratch_peak: Cell<u64>,
    /// Set while production runs inside a compiled application: the application is
    /// one subject, so nothing inside it starts or serves another.
    contained: Cell<bool>,
    #[cfg(feature = "validation")]
    lookup_existing: Cell<bool>,
    #[cfg(feature = "validation")]
    fixture_capture: Cell<bool>,
    #[cfg(feature = "validation")]
    fixture_table: RefCell<Timetable>,
    #[cfg(feature = "validation")]
    fixture_hits: Cell<u64>,
    counters: Counters,
    owner_spent: Cell<u64>,
    payback: Cell<Option<Payback>>,
    diagnostics: RefCell<Vec<TuningDiagnostic>>,
    hint: hint::TeamBytes,
}

impl TuningState {
    pub(crate) fn new(policy: TuningPolicy) -> Self {
        Self::with_clock(policy, monotonic_nanos)
    }

    pub(crate) fn with_clock(policy: TuningPolicy, clock: Clock) -> Self {
        Self {
            policy,
            trial_workers: Cell::new(policy.trial_workers()),
            clock,
            table: RefCell::new(Timetable::new(&policy)),
            session: RefCell::new(None),
            active: Cell::new(None),
            foreign: Cell::new(0),
            busy: Cell::new(false),
            preparation: Cell::new(None),
            scratch_held: Cell::new(0),
            #[cfg(test)]
            scratch_peak: Cell::new(0),
            contained: Cell::new(false),
            #[cfg(feature = "validation")]
            lookup_existing: Cell::new(false),
            #[cfg(feature = "validation")]
            fixture_capture: Cell::new(false),
            #[cfg(feature = "validation")]
            fixture_table: RefCell::new(Timetable::new(&policy)),
            #[cfg(feature = "validation")]
            fixture_hits: Cell::new(0),
            counters: Counters::new(),
            owner_spent: Cell::new(0),
            payback: Cell::new(None),
            diagnostics: RefCell::new(Vec::new()),
            hint: hint::TeamBytes::new(),
        }
    }

    /// An owner that shares nothing but the policy and the clock.
    pub(crate) fn fork(&self) -> Self {
        Self::with_clock(self.policy(), self.clock)
    }

    #[cfg(feature = "validation")]
    pub(crate) fn with_tracked_lookup<T>(&self, body: impl FnOnce() -> T) -> T {
        struct Restore<'a>(&'a Cell<bool>, bool);
        impl Drop for Restore<'_> {
            fn drop(&mut self) {
                self.0.set(self.1);
            }
        }
        let _restore = Restore(&self.lookup_existing, self.lookup_existing.replace(true));
        body()
    }

    #[cfg(feature = "validation")]
    pub(crate) fn with_fixture_capture<T>(&self, body: impl FnOnce() -> T) -> T {
        struct Restore<'a>(&'a Cell<bool>, bool);
        impl Drop for Restore<'_> {
            fn drop(&mut self) {
                self.0.set(self.1);
            }
        }
        let _restore = Restore(&self.fixture_capture, self.fixture_capture.replace(true));
        body()
    }

    #[cfg(feature = "validation")]
    #[inline]
    pub(crate) fn fixture_hits(&self) -> u64 {
        self.fixture_hits.get()
    }

    /// The policy in force: the built one with the live trial ceiling.
    #[inline]
    pub(crate) fn policy(&self) -> TuningPolicy {
        self.policy.with_trial_workers(self.trial_workers.get())
    }

    /// A client's worker limit narrowed by the tuning-trial ceiling.
    #[inline]
    pub(crate) fn trial_limit(&self, limit: u32) -> u32 {
        self.policy().trial_limit(limit)
    }

    /// Replaces the trial ceiling and drops the records the old one shaped: a key
    /// declined because its incumbent sat above a lower ceiling must be tried again.
    pub(crate) fn set_trial_workers(&self, ceiling: Option<u32>) {
        self.trial_workers.set(ceiling);
        self.table.borrow_mut().flush();
    }

    #[inline]
    pub(crate) const fn clock(&self) -> Clock {
        self.clock
    }

    #[inline]
    pub(crate) fn now(&self) -> u64 {
        (self.clock)()
    }

    /// Issued bytes per extra worker proposals are sized with, in KiB.
    #[inline]
    pub(crate) fn team_bytes_kib(&self) -> u32 {
        self.hint.kibibytes()
    }

    #[inline]
    pub(crate) const fn counters(&self) -> &Counters {
        &self.counters
    }

    /// Adds trial time to the owner's lifetime spend.
    #[inline]
    pub(crate) fn charge(&self, nanos: u64) {
        self.owner_spent
            .set(self.owner_spent.get().saturating_add(nanos));
    }

    pub(crate) fn diagnose(&self, diagnostic: TuningDiagnostic) {
        let mut kept = self.diagnostics.borrow_mut();
        if kept.len() < MAX_DIAGNOSTICS {
            kept.push(diagnostic);
        }
    }

    /// True while a session is live. Test builds only.
    #[cfg(test)]
    pub(crate) fn session_live(&self) -> bool {
        self.active.get().is_some()
    }

    /// Records the table can hold. Test builds only.
    #[cfg(test)]
    pub(crate) fn table_capacity(&self) -> usize {
        self.table.borrow().capacity()
    }

    /// True when no call has ever consulted the table. Test builds only.
    #[cfg(test)]
    pub(crate) fn table_untouched(&self) -> bool {
        self.table.borrow().hardware().is_none()
    }

    fn stats(&self) -> TuningStats {
        let table = self.table.borrow();
        TuningStats::collect(
            &self.counters,
            (
                table.entries(),
                table.bytes() as u64,
                table.bucket_count() as u32,
            ),
            (self.payback.get(), self.hint.kibibytes()),
        )
    }
}

impl Runtime {
    /// The validated policy this runtime was built with.
    #[inline]
    pub fn tuning_policy(&self) -> TuningPolicy {
        self.inner.tuning.policy()
    }

    /// Cumulative counters of this owner's tuning: sessions, trial time, declines,
    /// hits, retained records and the payback of the latest winner. A fork counts
    /// separately.
    pub fn tuning_stats(&self) -> TuningStats {
        self.inner.tuning.stats()
    }

    /// Drops this owner's retained tuning records, shape-bucket winners and the
    /// reuse sketch, and releases their storage: `records` and `record_bytes` return
    /// to zero and the next calls start from the analytical choice. Counters stay
    /// cumulative, the policy and the machine binding are unchanged, and a session
    /// already running continues and stores its record when it concludes. A runtime
    /// that never tunes holds no records, so this does nothing there. A fork has its
    /// own table.
    pub fn clear_tuning_records(&self) {
        self.inner.tuning.table.borrow_mut().flush();
    }

    /// The first quarantines this owner recorded, oldest first, at most
    /// [`MAX_DIAGNOSTICS`].
    pub fn tuning_diagnostics(&self) -> Vec<TuningDiagnostic> {
        self.inner.tuning.diagnostics.borrow().clone()
    }

    #[inline]
    pub(crate) fn tuning(&self) -> &TuningState {
        &self.inner.tuning
    }

    /// Worker classes and the byte cap tiled plans extend their schedule list with, or
    /// `None` when this runtime never tunes, which keeps every plan exactly as the
    /// analytical enumeration built it.
    pub(crate) fn tuning_ladder(&self) -> Option<(WorkerClasses, u32)> {
        self.inner.tuning.enabled().then(|| {
            (
                self.cpu_hardware().worker_classes(),
                self.inner.tuning.team_bytes_kib(),
            )
        })
    }

    #[inline]
    pub(crate) fn tuning_clock(&self) -> Clock {
        self.inner.tuning.clock()
    }
}
