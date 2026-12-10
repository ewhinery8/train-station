//! One retained tuning record: the decision for one exact key and its evidence.

use std::cell::Cell;
use std::mem::size_of;

use crate::kernel::KernelConfiguration;
use crate::runtime::tuning::stats::TuningDecline;
use crate::runtime::tuning::{Residency, TuningPolicy};

/// A kernel and one complete schedule of it.
///
/// `ordinal` is the position in the deterministic proposal list of the call, so a
/// quarantine bit names the same schedule again for the same key and catalog.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
pub(crate) struct Candidate {
    pub(crate) kernel_index: u32,
    pub(crate) ordinal: u8,
    pub(crate) configuration: KernelConfiguration,
}

/// The `kernel_index` of the compiled definition's complete source fallback. For a
/// compiled definition `kernel_index` names a variant instead of a catalog kernel.
pub(crate) const SOURCE_FALLBACK: u32 = u32::MAX;

impl Candidate {
    /// The entire ordinary definition, run in place of every compiled variant.
    pub(crate) const SOURCE: Self = Self {
        kernel_index: SOURCE_FALLBACK,
        ordinal: u8::MAX,
        configuration: KernelConfiguration::OPAQUE,
    };

    #[inline]
    pub(crate) const fn is_source(&self) -> bool {
        self.kernel_index == SOURCE_FALLBACK
    }

    /// A candidate that is the analytical incumbent, outside any proposal list.
    #[inline]
    pub(crate) const fn incumbent(kernel_index: u32, configuration: KernelConfiguration) -> Self {
        Self {
            kernel_index,
            ordinal: u8::MAX,
            configuration,
        }
    }
}

/// What a record tells the next call with its key to do.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
pub(crate) enum RecordState {
    /// Published without measurement (`Rigor::Estimate`): the analytical incumbent.
    Analytical,
    /// A measured winner is installed.
    Measured,
    /// A session found no improvement beyond its noise: the incumbent stays until the
    /// cooldown ends.
    Inconclusive,
    /// Sampled production timings left the winner's confidence: the incumbent runs
    /// until the cooldown ends and a retune finishes.
    Stale,
    /// This key is not tuned, for the stated reason.
    Declined(TuningDecline),
    /// Read from an export and not yet revalidated against this runtime's
    /// enumeration. The next call with this key revalidates it or drops it.
    Imported,
}

/// What the timings that produced a record showed.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq, Hash)]
pub(crate) struct Evidence {
    pub(crate) baseline_nanos: u32,
    pub(crate) winner_nanos: u32,
    pub(crate) uncertainty_nanos: u32,
    pub(crate) samples: u16,
    pub(crate) extra_cost_nanos: u64,
    /// The winner came from an import and was never timed by this runtime.
    pub(crate) imported: bool,
}

/// The best measured schedule of a smaller worker class.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
pub(crate) struct LadderEntry {
    pub(crate) workers: u32,
    pub(crate) candidate: Candidate,
}

/// A schedule as an export stores it: the numeric position and the parameter bytes.
/// Import first checks the exact portable provider assignments for the entire
/// catalog. Within that installation, equal bytes identify the same parameters.
#[derive(Clone, Debug, Eq, PartialEq)]
pub(crate) struct Wire {
    pub(crate) kernel_index: u32,
    pub(crate) ordinal: u8,
    pub(crate) parameters: Box<[u8]>,
}

impl Wire {
    pub(crate) fn of(candidate: &Candidate) -> Self {
        let mut parameters = Vec::new();
        candidate
            .configuration
            .parameters()
            .write_wire(&mut parameters);

        Self {
            kernel_index: candidate.kernel_index,
            ordinal: candidate.ordinal,
            parameters: parameters.into_boxed_slice(),
        }
    }

    /// True when `candidate` is the schedule this wire form was made from.
    pub(crate) fn names(&self, candidate: &Candidate) -> bool {
        candidate.kernel_index == self.kernel_index && {
            let mut parameters = Vec::new();
            candidate
                .configuration
                .parameters()
                .write_wire(&mut parameters);
            *self.parameters == *parameters
        }
    }

    fn bytes(&self) -> usize {
        size_of::<Self>() + self.parameters.len()
    }
}

/// What an imported record knows before revalidation.
#[derive(Clone, Debug, Eq, PartialEq)]
pub(crate) struct Foreign {
    pub(crate) winner: Wire,
    /// Smaller-team schedules, descending by workers.
    pub(crate) ladder: Box<[(u32, Wire)]>,
}

pub(crate) struct Record {
    pub(crate) fingerprint: u64,
    pub(crate) sequence: u64,
    pub(crate) key: Box<[u8]>,
    pub(crate) state: Cell<RecordState>,
    pub(crate) winner: Candidate,
    /// Descending by workers, every entry smaller than the winner's team.
    pub(crate) ladder: Box<[LadderEntry]>,
    pub(crate) evidence: Evidence,
    pub(crate) quarantine: u64,
    pub(crate) cooldown: Cell<u32>,
    pub(crate) hits: Cell<u32>,
    pub(crate) streak: Cell<u16>,
    pub(crate) staleness: Cell<u8>,
    /// Whether the key's retained data was resident when this record was measured.
    pub(crate) residency: Residency,
    /// Present only while the record is `Imported`.
    pub(crate) foreign: Option<Box<Foreign>>,
}

/// Largest cooldown doubling: `cooldown_calls << 8`.
const MAX_STALENESS: u8 = 8;

impl Record {
    pub(crate) fn new(fingerprint: u64, key: Box<[u8]>, winner: Candidate) -> Self {
        Self {
            fingerprint,
            sequence: 0,
            key,
            state: Cell::new(RecordState::Analytical),
            winner,
            ladder: Box::new([]),
            evidence: Evidence::default(),
            quarantine: 0,
            cooldown: Cell::new(0),
            hits: Cell::new(0),
            streak: Cell::new(0),
            staleness: Cell::new(0),
            residency: Residency::NotApplicable,
            foreign: None,
        }
    }

    /// Bytes this record retains, rounded to words.
    pub(crate) fn bytes(&self) -> usize {
        let foreign = self.foreign.as_ref().map_or(0, |foreign| {
            size_of::<Foreign>()
                + foreign.winner.bytes()
                + foreign
                    .ladder
                    .iter()
                    .map(|(_, wire)| size_of::<u32>() + wire.bytes())
                    .sum::<usize>()
        });
        let owned = size_of::<Self>() + self.key.len() + size_of_val(&*self.ladder) + foreign;
        owned.next_multiple_of(8)
    }

    /// Counts a call that found this record; returns the new count.
    #[inline]
    pub(crate) fn hit(&self) -> u32 {
        let count = self.hits.get().wrapping_add(1);
        self.hits.set(count);
        count
    }

    /// Calls to wait before a retune may start, doubling per stale mark.
    pub(crate) fn cooldown_for(&self, policy: &TuningPolicy) -> u32 {
        let shift = self.staleness.get().min(MAX_STALENESS);
        policy.cooldown_calls().saturating_mul(1 << shift)
    }

    /// Feeds one sampled production timing of the measured winner. Returns true when
    /// `stale_window` consecutive samples exceeded the confidence band and the record
    /// was marked stale.
    pub(crate) fn observe(&self, nanos: u64, policy: &TuningPolicy) -> bool {
        let band = u64::from(self.evidence.winner_nanos)
            * (1000 + u64::from(policy.stale_margin_permille()))
            / 1000;

        if nanos <= band {
            self.streak.set(0);
            return false;
        }

        let streak = self.streak.get().saturating_add(1);
        self.streak.set(streak);
        if streak < policy.stale_window() {
            return false;
        }

        self.state.set(RecordState::Stale);
        self.cooldown.set(self.cooldown_for(policy));
        self.staleness
            .set(self.staleness.get().saturating_add(1).min(MAX_STALENESS));
        self.streak.set(0);
        true
    }

    /// Counts one call against the cooldown of a stale or inconclusive record. True
    /// once the cooldown has elapsed and a retune is due.
    #[inline]
    pub(crate) fn cool(&self) -> bool {
        let remaining = self.cooldown.get().saturating_sub(1);
        self.cooldown.set(remaining);
        remaining == 0
    }

    /// The best measured schedule that fits a team of `team` workers.
    pub(crate) fn ladder_pick(&self, team: usize) -> Option<Candidate> {
        self.ladder
            .iter()
            .find(|entry| entry.workers as usize <= team)
            .map(|entry| entry.candidate)
    }
}
