//! Invocation-exclusive scratch acquisition and scoped raw region binding.
use std::sync::Arc;

use crate::consist::Consist;
use crate::memory::pool::ScopedAllocation;
use crate::memory::{AllocationRequest, Pool};
use crate::plan::scratch::{RequestDisposition, ScratchPlan};
use crate::runtime::MemoryKind;
use crate::{DeviceInstance, TensorError};

/// Exclusive scratch frame. RipTrack owns unique blocks until scoped readers join.
pub(crate) struct RipTrack<'a> {
    plan: &'a ScratchPlan,
    blocks: Consist<ScopedAllocation<'a>>,
    split: bool,
}

impl<'a> RipTrack<'a> {
    pub(crate) fn acquire(
        plan: &'a ScratchPlan,
        pool: &'a Arc<Pool>,
        device: DeviceInstance,
    ) -> Result<Self, TensorError> {
        Self::acquire_with(plan, device, |request| pool.checkout_scoped(request))
    }

    fn acquire_with(
        plan: &'a ScratchPlan,
        device: DeviceInstance,
        mut checkout: impl FnMut(&AllocationRequest) -> Result<ScopedAllocation<'a>, TensorError>,
    ) -> Result<Self, TensorError> {
        let mut frame = Self {
            plan,
            blocks: Consist::Empty,
            split: false,
        };

        if plan.bytes() == 0 {
            return Ok(frame);
        }

        match checkout(&AllocationRequest {
            kind: MemoryKind::Host,
            bytes: plan.bytes(),
            alignment: plan.alignment(),
            device,
        }) {
            Ok(allocation) => frame.blocks = Consist::One([allocation]),
            Err(_) => {
                frame.split = true;
                let mut blocks = Vec::with_capacity(plan.slots.len());

                for slot in &plan.slots {
                    // Ordinary requests enforce the same backing cap including
                    // each actual rounded allocation. Vec Drop rolls back partials.
                    blocks.push(checkout(&AllocationRequest {
                        kind: MemoryKind::Host,
                        bytes: slot.bytes,
                        alignment: slot.alignment,
                        device,
                    })?);
                }

                frame.blocks = Consist::from_vec(blocks);
            }
        }

        #[cfg(test)]
        crate::memory::tests::scratch_probe::bound(&frame);
        Ok(frame)
    }

    /// Scoped raw storage. No initialized reference or escaping lease is created.
    ///
    /// # Safety
    /// The caller follows the plan's complete schedule: overlapping bindings are
    /// never simultaneously accessed, reads follow full producer initialization,
    /// and every worker joins before dropping this frame. No pointer escapes it.
    #[inline]
    pub(crate) unsafe fn region(&self, index: usize) -> Option<(*mut u8, usize)> {
        let placement = self.plan.placements[index];
        if placement.disposition != RequestDisposition::PrivateScratch {
            return None;
        }

        let slot = self.plan.slots[placement.slot];
        let (block, offset) = if self.split {
            (placement.slot, 0)
        } else {
            (0, slot.offset)
        };

        // SAFETY: checked placement is wholly inside one real allocation;
        // checkout guarantees the slot's effective alignment and capacity.
        let pointer = unsafe {
            self.blocks.as_ref()[block]
                .allocation()
                .as_ptr()
                .cast_mut()
                .add(offset)
        };

        Some((pointer, placement.bytes))
    }
}

#[cfg(test)]
mod tests;
