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

/// Candidate generation runs on the owner before the bound job reaches helpers.
pub(crate) fn teams(
    (numel, limit): (usize, u32),
    incumbent: impl Iterator<Item = u32>,
) -> impl Iterator<Item = u32> {
    let admitted = THRESHOLD.with(|threshold| match threshold.get() {
        Some(threshold) if numel < threshold => 1,
        Some(_) if limit >= 4 => 4,
        Some(_) if limit >= 2 => 2,
        Some(_) => 1,
        None => incumbent.max().unwrap_or(1),
    });

    [1, 2, 4]
        .into_iter()
        .filter(move |workers| *workers <= admitted)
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
