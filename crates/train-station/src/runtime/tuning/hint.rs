//! The bandwidth-bound team byte cap as a measured parameter.
//!
//! The analytical cap grants an extra worker per 64 KiB of issued traffic. Each
//! measured session that settles on a bandwidth-bound schedule infers how many bytes
//! each of its workers actually moved. After three such sessions the median of the
//! last three becomes the cap proposals are sized with, so later shortlists reach the
//! teams that cap admits. Before that, and for the analytical enumeration always, the
//! default stands.

use std::cell::Cell;

use crate::runtime::tuning::TuningState;
use crate::runtime::tuning::record::Candidate;

/// The analytical cap, in KiB.
pub(super) const DEFAULT_KIB: u32 = 64;
/// Smallest cap a hint may set, in KiB.
pub(super) const MINIMUM_KIB: u32 = 16;
/// Largest cap a hint may set, in KiB.
pub(super) const MAXIMUM_KIB: u32 = 4096;
/// Sessions the hint waits for, and the window its median covers.
pub(super) const WINDOW: usize = 3;

/// The last three inferred per-worker byte counts and how many sessions produced one.
pub(super) struct TeamBytes {
    recent: Cell<[u32; WINDOW]>,
    seen: Cell<u32>,
}

impl TeamBytes {
    pub(super) const fn new() -> Self {
        Self {
            recent: Cell::new([0; WINDOW]),
            seen: Cell::new(0),
        }
    }

    /// The cap proposals use, in KiB: the default until [`WINDOW`] sessions are in,
    /// then their median within the allowed range.
    pub(super) fn kibibytes(&self) -> u32 {
        if (self.seen.get() as usize) < WINDOW {
            return DEFAULT_KIB;
        }

        let mut window = self.recent.get();
        window.sort_unstable();
        window[WINDOW / 2].clamp(MINIMUM_KIB, MAXIMUM_KIB)
    }

    /// Records one session's inferred issued KiB per worker.
    pub(super) fn note(&self, kibibytes: u32) {
        let mut window = self.recent.get();
        window[self.seen.get() as usize % WINDOW] = kibibytes;
        self.recent.set(window);
        self.seen.set(self.seen.get().saturating_add(1));
    }
}

impl TuningState {
    /// Infers the issued bytes per worker a bandwidth-bound winner moved.
    pub(super) fn note_team_bytes(&self, winner: &Candidate) {
        let configuration = winner.configuration;
        if winner.is_source() || !configuration.traversal().elementwise_bandwidth() {
            return;
        }

        let issued = configuration.work().issued_bytes();
        let per_worker = issued / u64::from(configuration.workers().max(1));

        if per_worker > 0 {
            self.hint
                .note(u32::try_from(per_worker / 1024).unwrap_or(u32::MAX));
        }
    }
}
