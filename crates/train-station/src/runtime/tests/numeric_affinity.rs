//! Test probe recording the CPU allow-list of the thread that ran numeric work.

use std::sync::atomic::{AtomicU64, Ordering};

static NUMERIC_AFFINITY: AtomicU64 = AtomicU64::new(0);

/// Record this thread's CPU allow-list. `1 + cpu` is a single CPU; `u64::MAX` is a range.
pub(crate) fn note_numeric_affinity() {
    NUMERIC_AFFINITY.store(affinity_code(), Ordering::Release);
}

#[cfg(feature = "parallel")]
pub(crate) fn reset_numeric_affinity() {
    NUMERIC_AFFINITY.store(0, Ordering::Relaxed);
}

#[cfg(feature = "parallel")]
pub(crate) fn numeric_affinity() -> u64 {
    NUMERIC_AFFINITY.load(Ordering::Acquire)
}

fn affinity_code() -> u64 {
    let Ok(status) = std::fs::read_to_string("/proc/thread-self/status") else {
        return u64::MAX;
    };

    let Some(line) = status
        .lines()
        .find(|line| line.starts_with("Cpus_allowed_list:"))
    else {
        return u64::MAX;
    };

    let list = line.split(':').nth(1).unwrap_or("").trim();
    list.parse::<u32>()
        .map(|cpu| u64::from(cpu).saturating_add(1))
        .unwrap_or(u64::MAX)
}
