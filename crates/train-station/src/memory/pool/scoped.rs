//! Borrowed pool ownership for invocation-local scratch.

use std::sync::Arc;

use crate::memory::storage::Allocation;
use crate::memory::{NumaLocation, Pool};

/// Exclusive checkout that cannot outlive its issuing pool borrow.
///
/// Drop returns directly without a `Weak` operation. Promotion attaches the
/// issuing pool before removing the borrow; no caller supplies a return target.
pub(in crate::memory) struct ScopedAllocation<'pool> {
    allocation: Option<Allocation>,
    pool: &'pool Arc<Pool>,
}

impl<'pool> ScopedAllocation<'pool> {
    /// The pool constructs this only from its own detached checkout.
    pub(super) fn new(allocation: Allocation, pool: &'pool Arc<Pool>) -> Self {
        Self {
            allocation: Some(allocation),
            pool,
        }
    }

    #[inline]
    pub(in crate::memory) const fn allocation(&self) -> &Allocation {
        self.allocation.as_ref().expect("scoped checkout")
    }

    #[inline]
    pub(in crate::memory) fn prefer_placement(&mut self, preferred: NumaLocation) {
        self.allocation
            .as_mut()
            .expect("scoped checkout")
            .prefer_placement(preferred);
    }

    /// Removes the borrow only after attaching the original owner.
    pub(in crate::memory) fn into_owned(mut self) -> Allocation {
        let mut allocation = self.allocation.take().expect("scoped checkout");

        if let Some(block) = allocation.block.as_mut() {
            block.attach_pool(Arc::downgrade(self.pool));
        }

        allocation
    }
}

impl Drop for ScopedAllocation<'_> {
    fn drop(&mut self) {
        let Some(mut allocation) = self.allocation.take() else {
            return;
        };
        if let Some(block) = allocation.block.take() {
            self.pool.release_requested(block.requested());
            self.pool.try_return(block);
        }
    }
}
