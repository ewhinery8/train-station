//! Owner-local tuning counters, decline reasons and payback arithmetic.

use std::array;
use std::cell::Cell;

/// Why tuning declined a key or a call; every decline is counted in [`TuningStats`].
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
#[non_exhaustive]
pub enum TuningDecline {
    /// An effect, RNG, content-fallible operation, a non-replayable schedule or an
    /// operation without a replayable semantic key.
    NotReplayable,
    /// A forward call recorded for gradients is never replayed.
    TrackedInputs,
    /// An output aliases an input or is not published in fresh storage.
    NonFreshOutputs,
    /// Forced dispatch names its own kernel and schedule.
    ForcedDispatch,
    /// Only the strict numerics policy is bitwise comparable.
    Numerics,
    /// The key exceeds the 1 KiB limit.
    KeyTooLarge,
    /// One baseline run exceeds the trial ceiling.
    TooLong,
    /// Private output/reference/staging requirements exceed the scratch budget, their
    /// checked sum overflows, or private storage could not be checked out.
    Memory,
    /// The shortlist holds only the analytical choice.
    NoCandidates,
    /// The owner's lifetime trial budget is spent.
    BudgetExhausted,
    /// The subject kind has no tuning path in this build.
    Unsupported,
    /// The retained data the analytical choice relies on is not resident: a tuned
    /// choice would be measured against a context that no longer exists.
    Cold,
}

pub(crate) const DECLINES: usize = 12;

impl TuningDecline {
    /// Stable diagnostic label for this decline reason.
    #[inline]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::NotReplayable => "not-replayable",
            Self::TrackedInputs => "tracked-inputs",
            Self::NonFreshOutputs => "non-fresh-outputs",
            Self::ForcedDispatch => "forced-dispatch",
            Self::Numerics => "numerics",
            Self::KeyTooLarge => "key-too-large",
            Self::TooLong => "too-long",
            Self::Memory => "memory",
            Self::NoCandidates => "no-candidates",
            Self::BudgetExhausted => "budget-exhausted",
            Self::Unsupported => "unsupported",
            Self::Cold => "residency-cold",
        }
    }
}

/// Counters the engine increments. One slot each.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
#[repr(u8)]
pub(crate) enum Counter {
    Sessions,
    Measured,
    Inconclusive,
    TrialRuns,
    TrialNanos,
    ValidationNanos,
    Quarantined,
    Validated,
    TrialFailures,
    Yielded,
    SlotDenied,
    TimedOut,
    OwnerBudgetExhausted,
    Hits,
    StaleMarks,
    Retunes,
    LadderFallbacks,
    Omitted,
    Abandoned,
    GrantShort,
    Evictions,
    Promotions,
    Imported,
    ImportCorrupt,
    ImportForeign,
    ImportStale,
    ImportIneligible,
    Unlisted,
    EnumerationNanos,
}

const COUNTERS: usize = Counter::EnumerationNanos as usize + 1;

/// The counters of one runtime. Owner-local: a `Cell` per slot, no atomics.
pub(crate) struct Counters {
    counts: [Cell<u64>; COUNTERS],
    declines: [Cell<u64>; DECLINES],
}

impl Counters {
    pub(crate) fn new() -> Self {
        Self {
            counts: array::from_fn(|_| Cell::new(0)),
            declines: array::from_fn(|_| Cell::new(0)),
        }
    }

    #[inline]
    pub(crate) fn get(&self, counter: Counter) -> u64 {
        self.counts[counter as usize].get()
    }

    #[inline]
    pub(crate) fn add(&self, counter: Counter, amount: u64) {
        let slot = &self.counts[counter as usize];
        slot.set(slot.get().saturating_add(amount));
    }

    #[inline]
    pub(crate) fn bump(&self, counter: Counter) {
        self.add(counter, 1);
    }

    #[inline]
    pub(crate) fn decline(&self, reason: TuningDecline) {
        let slot = &self.declines[reason as usize];
        slot.set(slot.get().saturating_add(1));
    }

    fn snapshot(&self) -> ([u64; COUNTERS], [u64; DECLINES]) {
        (
            array::from_fn(|slot| self.counts[slot].get()),
            array::from_fn(|slot| self.declines[slot].get()),
        )
    }
}

macro_rules! stats {
    ($($field:ident: $counter:ident, $doc:literal;)*) => {
        /// Cumulative tuning counters of one runtime, from
        /// [`Runtime::tuning_stats`](crate::Runtime::tuning_stats).
        #[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
        pub struct TuningStats {
            $($field: u64,)*
            declines: [u64; DECLINES],
            records: u32,
            record_bytes: u64,
            buckets: u32,
            payback: Option<Payback>,
            team_bytes_kib: u32,
        }

        impl TuningStats {
            $(
                #[doc = $doc]
                #[inline]
                pub const fn $field(&self) -> u64 {
                    self.$field
                }
            )*

            pub(crate) fn collect(
                counters: &Counters,
                retained: (u32, u64, u32),
                extras: (Option<Payback>, u32),
            ) -> Self {
                let (counts, declines) = counters.snapshot();
                Self {
                    $($field: counts[Counter::$counter as usize],)*
                    declines,
                    records: retained.0,
                    record_bytes: retained.1,
                    buckets: retained.2,
                    payback: extras.0,
                    team_bytes_kib: extras.1,
                }
            }
        }
    };
}

stats! {
    sessions: Sessions, "Sessions started, automatic or prepared.";
    measured: Measured, "Sessions that ended with a measured winner.";
    inconclusive: Inconclusive, "Sessions that ended without evidence beyond the noise.";
    trial_runs: TrialRuns, "Kernel runs made on private outputs by trials.";
    trial_nanos: TrialNanos, "Nanoseconds spent inside timed trial runs.";
    validation_nanos: ValidationNanos, "Nanoseconds spent comparing candidate outputs.";
    quarantined: Quarantined, "Candidates quarantined for wrong bits or a failed run.";
    validated: Validated, "Candidate runs whose outputs equalled the reference bit for bit.";
    trial_failures: TrialFailures, "Trial runs that returned an error or panicked.";
    yielded: Yielded, "Steps skipped because production work was waiting.";
    slot_denied: SlotDenied, "Steps skipped because the process trial-slot cap was reached.";
    timed_out: TimedOut, "Sessions stopped by the session or prepare time budget.";
    owner_budget_exhausted: OwnerBudgetExhausted, "Starts refused by the owner's lifetime budget.";
    hits: Hits, "Calls that found a record for their exact key.";
    stale_marks: StaleMarks, "Records marked stale by sampled production timings.";
    retunes: Retunes, "Sessions that started on an existing record.";
    ladder_fallbacks: LadderFallbacks, "Calls that used a measured smaller-class schedule.";
    omitted: Omitted, "Schedules excluded from a shortlist by replay eligibility or bounds.";
    abandoned: Abandoned, "Sessions dropped after too many foreign calls.";
    grant_short: GrantShort, "Steps skipped because the trial grant was smaller than the schedule.";
    evictions: Evictions, "Records evicted by the entry or byte bounds.";
    promotions: Promotions, "Keys promoted from the admission sketch to a session.";
    imported: Imported, "Records accepted from an import.";
    import_corrupt: ImportCorrupt, "Imports rejected whole: bad magic, length or checksum.";
    import_foreign: ImportForeign, "Imports ignored whole: measured on another hardware profile.";
    import_stale: ImportStale, "Imports ignored whole: incompatible catalog, format or portable implementation identity.";
    import_ineligible: ImportIneligible, "Imported records dropped: no longer a legal candidate.";
    unlisted: Unlisted, "Measured winners that could not run: absent from the plan's schedule list, or a variant whose guards miss.";
    enumeration_nanos: EnumerationNanos, "Nanoseconds spent building shortlists.";
}

impl TuningStats {
    /// Declines of one reason.
    #[inline]
    pub const fn declined(&self, reason: TuningDecline) -> u64 {
        self.declines[reason as usize]
    }

    /// Records currently retained.
    #[inline]
    pub const fn records(&self) -> u32 {
        self.records
    }

    /// Shape-bucket winners currently remembered. They only propose; they are capped
    /// by `bucket_entries` apart from the records.
    #[inline]
    pub const fn buckets(&self) -> u32 {
        self.buckets
    }

    /// Bytes the retained records account for.
    #[inline]
    pub const fn record_bytes(&self) -> u64 {
        self.record_bytes
    }

    /// Issued bytes per extra worker that bandwidth-bound proposals are sized with, in
    /// KiB. Stays at the 64 KiB analytical default until three sessions have inferred
    /// a value, then follows their median within 16 KiB..=4 MiB.
    #[inline]
    pub const fn team_bytes_kib(&self) -> u32 {
        self.team_bytes_kib
    }

    /// Payback of the most recently measured winner.
    #[inline]
    pub const fn payback(&self) -> Option<Payback> {
        self.payback
    }
}

/// Optimization payback of one measured winner: what tuning cost against what each
/// later call saves.
///
/// The saving is the matched per-call difference between the analytical choice and
/// the winner. The break-even count is an estimate: actual reuse is unknown.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
pub struct Payback {
    extra_cost_nanos: u64,
    saving_nanos: u64,
    uncertainty_nanos: u64,
}

impl Payback {
    /// Creates a payback from the tuning overhead and the per-call saving and its uncertainty, all
    /// in nanoseconds.
    #[inline]
    pub const fn new(extra_cost_nanos: u64, saving_nanos: u64, uncertainty_nanos: u64) -> Self {
        Self {
            extra_cost_nanos,
            saving_nanos,
            uncertainty_nanos,
        }
    }

    /// Trial runs, validation and shortlist building, excluding production calls.
    #[inline]
    pub const fn extra_cost_nanos(&self) -> u64 {
        self.extra_cost_nanos
    }

    /// Estimated saving per later call relative to the analytical choice.
    #[inline]
    pub const fn saving_nanos(&self) -> u64 {
        self.saving_nanos
    }

    /// Uncertainty of the per-call saving.
    #[inline]
    pub const fn uncertainty_nanos(&self) -> u64 {
        self.uncertainty_nanos
    }

    /// `ceil(extra / saving)`, reported only when the saving exceeds the recorded
    /// uncertainty. An estimate, not a promise.
    #[inline]
    pub const fn break_even(&self) -> Option<u64> {
        if self.saving_nanos > self.uncertainty_nanos && self.saving_nanos > 0 {
            Some(self.extra_cost_nanos.div_ceil(self.saving_nanos))
        } else {
            None
        }
    }

    /// Net nanoseconds after `calls` reuses: `calls * saving - extra`.
    #[inline]
    pub const fn net_nanos(&self, calls: u64) -> i128 {
        calls as i128 * self.saving_nanos as i128 - self.extra_cost_nanos as i128
    }
}

impl Default for TuningStats {
    #[inline]
    fn default() -> Self {
        Self::collect(&Counters::new(), (0, 0, 0), (None, 64))
    }
}

const fn assert_copy_hash<T: Copy + Eq + core::hash::Hash + core::fmt::Debug>() {}
const _: () = assert_copy_hash::<TuningDecline>();
const _: () = assert_copy_hash::<TuningStats>();
const _: () = assert_copy_hash::<Payback>();
