//! The process-wide cap on concurrent trials.
//!
//! Every runtime in the process shares one counter, so many owners tuning at once
//! cannot together displace production work: a quarter of the admission capacity may
//! run trials at any instant, and a denied step is skipped, never waited for.

use std::sync::atomic::{AtomicUsize, Ordering};

use crate::runtime::CpuExecutor;

static HELD: AtomicUsize = AtomicUsize::new(0);

/// Highest concurrent holders observed since the last reset. Test builds only.
#[cfg(test)]
pub(crate) static PEAK: AtomicUsize = AtomicUsize::new(0);

/// Permission to run one trial pair. Releases on drop, including unwind.
#[derive(Debug)]
pub(crate) struct TrialSlot(());

impl TrialSlot {
    /// Slots the process may hold: a quarter of the admission capacity, at least one.
    #[inline]
    pub(crate) fn cap() -> usize {
        // Lib tests share one process: only an isolated child sees the real cap.
        #[cfg(test)]
        if std::env::var_os("TS_EXECUTOR_CHILD").is_none() {
            return usize::MAX / 2;
        }
        (CpuExecutor::process_capacity() / 4).max(1)
    }

    /// Takes a slot if fewer than [`Self::cap`] are held. Never waits.
    pub(crate) fn try_acquire() -> Option<Self> {
        let cap = Self::cap();
        let previous = HELD
            .fetch_update(Ordering::AcqRel, Ordering::Acquire, |held| {
                (held < cap).then_some(held + 1)
            })
            .ok()?;
        #[cfg(test)]
        PEAK.fetch_max(previous + 1, Ordering::AcqRel);
        #[cfg(not(test))]
        let _ = previous;
        Some(Self(()))
    }

    /// Slots held right now.
    #[cfg(all(test, feature = "parallel"))]
    pub(crate) fn held() -> usize {
        HELD.load(Ordering::Acquire)
    }
}

impl Drop for TrialSlot {
    fn drop(&mut self) {
        HELD.fetch_sub(1, Ordering::AcqRel);
    }
}
