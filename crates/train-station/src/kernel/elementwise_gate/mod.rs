//! Validation-only total-element gate; ordinary bandwidth selection stays unchanged.

use std::cell::Cell;

use crate::kernel::KernelConfiguration;

thread_local! {
    static THRESHOLD: Cell<Option<usize>> = const { Cell::new(None) };
}

#[inline]
pub(crate) fn active() -> bool {
    THRESHOLD.with(|threshold| threshold.get().is_some())
}

#[cfg(feature = "validation")]
pub(crate) fn with_elementwise_gate<T>(threshold: usize, body: impl FnOnce() -> T) -> T {
    struct Restore(Option<usize>);
    impl Drop for Restore {
        fn drop(&mut self) {
            THRESHOLD.with(|threshold| threshold.set(self.0));
        }
    }

    let _restore = Restore(THRESHOLD.with(|current| current.replace(Some(threshold))));
    body()
}

/// Elementwise team sizes: `incumbent` without a gate; under a gate, serial below its
/// threshold and every team up to the widest of two and four that `limit` allows from it.
///
/// Candidate generation runs on the owner before the bound job reaches helpers, so the
/// owner's thread-local gate is the one that applies.
pub(crate) fn teams(
    (numel, limit): (usize, u32),
    incumbent: impl Iterator<Item = u32>,
) -> impl Iterator<Item = u32> {
    let gate = THRESHOLD.with(Cell::get).map(|threshold| {
        if numel < threshold {
            1
        } else if limit >= 4 {
            4
        } else if limit >= 2 {
            2
        } else {
            1
        }
    });

    // Without a gate the incumbent teams pass through; a gate replaces them.
    let gated = [1, 2, 4]
        .into_iter()
        .filter(move |workers| gate.is_some_and(|admitted| *workers <= admitted));
    incumbent.filter(move |_| gate.is_none()).chain(gated)
}

/// Force-only policy picks the largest eligible elementwise team while keeping
/// every candidate available to the ordinary smaller-grant binding fallback.
#[inline]
pub(crate) fn skip(configuration: KernelConfiguration, candidates: &[KernelConfiguration]) -> bool {
    active()
        && configuration.traversal().elementwise_bandwidth()
        && candidates.iter().any(|candidate| {
            !candidate.force_only()
                && candidate.traversal().elementwise_bandwidth()
                && candidate.workers() > configuration.workers()
        })
}

#[cfg(all(test, feature = "validation"))]
mod tests;
