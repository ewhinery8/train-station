//! Versioned policy publication. Only cold configuration/target updates write.

use std::hint::spin_loop;
#[cfg(test)]
use std::sync::OnceLock;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

use crate::memory::policy::{MemoryPolicy, RetentionMode};

/// One committed configuration and its current adaptive retention target.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
pub(in crate::memory) struct PolicySnapshot {
    policy: MemoryPolicy,
    retention_target: usize,
}

impl PolicySnapshot {
    #[inline]
    pub(in crate::memory) const fn policy(self) -> MemoryPolicy {
        self.policy
    }

    #[inline]
    pub(in crate::memory) const fn retention_target(self) -> usize {
        self.retention_target
    }
}

#[derive(Debug)]
pub(in crate::memory) struct SharedPolicy {
    sequence: AtomicUsize,
    backing_limit: AtomicUsize,
    cache_limit: AtomicUsize,
    retention_fixed: AtomicBool,
    retention_target: AtomicUsize,
    #[cfg(test)]
    expected_policies: OnceLock<[MemoryPolicy; 2]>,
}

impl SharedPolicy {
    pub(in crate::memory) fn new(policy: MemoryPolicy) -> Self {
        Self {
            sequence: AtomicUsize::new(0),
            backing_limit: AtomicUsize::new(policy.backing_limit()),
            cache_limit: AtomicUsize::new(policy.cache_limit()),
            retention_fixed: AtomicBool::new(policy.retention() == RetentionMode::Fixed),
            retention_target: AtomicUsize::new(policy.cache_limit()),
            #[cfg(test)]
            expected_policies: OnceLock::new(),
        }
    }

    /// Readers perform loads only. All participating accesses are SeqCst: an
    /// unchanged even sequence brackets fields from one committed update in
    /// that total order. Atomic fields also make discarded partial reads safe.
    #[inline]
    pub(in crate::memory) fn snapshot(&self) -> PolicySnapshot {
        loop {
            if let Some(snapshot) = self.try_snapshot() {
                #[cfg(test)]
                if let Some(expected) = self.expected_policies.get() {
                    assert!(expected.contains(&snapshot.policy), "{snapshot:?}");
                    assert!(snapshot.retention_target <= snapshot.policy.cache_limit());
                    if snapshot.policy.retention() == RetentionMode::Fixed {
                        assert_eq!(snapshot.retention_target, snapshot.policy.cache_limit());
                    }
                }
                return snapshot;
            }
            spin_loop();
        }
    }

    pub(in crate::memory) fn replace(&self, policy: MemoryPolicy) {
        self.update().replace(policy);
    }

    #[cfg(test)]
    pub(in crate::memory) fn replace_limits(&self, backing_limit: usize, cache_limit: usize) {
        let update = self.update();
        let retention = if self.retention_fixed.load(Ordering::SeqCst) {
            RetentionMode::Fixed
        } else {
            RetentionMode::Adaptive
        };

        update.replace(
            MemoryPolicy::with_limits(backing_limit, cache_limit).with_retention(retention),
        );
    }

    /// Maintenance remains bounded and may skip a contested opportunity. The
    /// guard prevents an old adaptive sample from overwriting a fixed target.
    pub(in crate::memory) fn revise_retention(&self, demand: usize) {
        if self.retention_fixed.load(Ordering::SeqCst) {
            return;
        }

        for _ in 0..4 {
            let Some(_update) = self.try_update() else {
                continue;
            };
            if !self.retention_fixed.load(Ordering::SeqCst) {
                let cache_limit = self.cache_limit.load(Ordering::SeqCst);
                let old = self.retention_target.load(Ordering::SeqCst);
                let next = cache_limit.min(demand.max(old / 2));
                self.retention_target.store(next, Ordering::SeqCst);
            }
            return;
        }
    }

    #[cfg(any(test, feature = "validation"))]
    pub(in crate::memory) fn freeze_retention(&self) {
        let _update = self.update();
        self.retention_fixed.store(true, Ordering::SeqCst);
        self.retention_target
            .store(self.cache_limit.load(Ordering::SeqCst), Ordering::SeqCst);
    }

    #[cfg(test)]
    pub(in crate::memory) fn expect_policies(&self, policies: [MemoryPolicy; 2]) {
        self.expected_policies.set(policies).expect("one observer");
    }

    #[inline]
    fn try_snapshot(&self) -> Option<PolicySnapshot> {
        let sequence = self.sequence.load(Ordering::SeqCst);
        if sequence & 1 != 0 {
            return None;
        }

        let backing_limit = self.backing_limit.load(Ordering::SeqCst);
        let cache_limit = self.cache_limit.load(Ordering::SeqCst);
        let retention = if self.retention_fixed.load(Ordering::SeqCst) {
            RetentionMode::Fixed
        } else {
            RetentionMode::Adaptive
        };
        let retention_target = self.retention_target.load(Ordering::SeqCst);

        (sequence == self.sequence.load(Ordering::SeqCst)).then_some(PolicySnapshot {
            policy: MemoryPolicy::with_limits(backing_limit, cache_limit).with_retention(retention),
            retention_target,
        })
    }

    fn update(&self) -> PolicyUpdate<'_> {
        loop {
            if let Some(update) = self.try_update() {
                return update;
            }
            spin_loop();
        }
    }

    fn try_update(&self) -> Option<PolicyUpdate<'_>> {
        let sequence = self.sequence.load(Ordering::SeqCst);
        if sequence & 1 != 0 {
            return None;
        }

        self.sequence
            .compare_exchange(
                sequence,
                sequence.wrapping_add(1),
                Ordering::SeqCst,
                Ordering::SeqCst,
            )
            .ok()
            .map(|_| PolicyUpdate {
                shared: self,
                sequence,
            })
    }
}

/// Borrows the publication owner; no allocation, destruction or provider call
/// occurs before Drop commits the next even sequence.
#[derive(Debug)]
struct PolicyUpdate<'a> {
    shared: &'a SharedPolicy,
    sequence: usize,
}

impl PolicyUpdate<'_> {
    fn replace(&self, policy: MemoryPolicy) {
        let previous = self.shared.cache_limit.load(Ordering::SeqCst);
        let target = self.shared.retention_target.load(Ordering::SeqCst);
        let cache_limit = policy.cache_limit();
        let target = if policy.retention() == RetentionMode::Fixed || cache_limit > previous {
            cache_limit
        } else {
            target.min(cache_limit)
        };

        self.shared
            .backing_limit
            .store(policy.backing_limit(), Ordering::SeqCst);
        self.shared.cache_limit.store(cache_limit, Ordering::SeqCst);
        self.shared
            .retention_fixed
            .store(policy.retention() == RetentionMode::Fixed, Ordering::SeqCst);
        self.shared.retention_target.store(target, Ordering::SeqCst);
    }
}

impl Drop for PolicyUpdate<'_> {
    fn drop(&mut self) {
        self.shared
            .sequence
            .store(self.sequence.wrapping_add(2), Ordering::SeqCst);
    }
}

#[cfg(test)]
mod tests;
