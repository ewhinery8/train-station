//! Foreign backing through the existing bounded pool and persistent headers.
//!
//! # Rounded/shared provider disposition (A4)
//!
//! [`Device`]'s v0.4 foreign-pool contract has one independently charged backing
//! per successful backend allocation. `checkout_device_on` tries compatible
//! completed backing before preparing a new request; `Pool::prepared` in
//! `siding/mod.rs` chooses capacity/alignment from the existing cache classes.
//! `Pool::reserve_backing` there reserves that capacity before `Device::allocate`.
//! A successful return transfers the reservation to the issuing handle before
//! validation, so rejected backing, surviving clones and unconfirmed physical
//! frees remain charged. An allocation error drops the armed reservation.
//! `DeviceFrame::acquire` drops earlier blocks if a later acquisition fails;
//! ordinary return/retention rules still apply.
//!
//! Arithmetic example: 72 logical bytes can use a 128-byte class when the waste
//! policy and cap admit it (otherwise it can stay exact). Core reserves 128 bytes,
//! and the provider must acquire that extent, not an explicit 4,096-byte slab.
//! Returning a 4,096-byte handle fails exact-request validation after allocation;
//! returning a 128-byte handle hiding that slab understates charge by 3,968 bytes.
//! Neither is a supported way to bind 72 bytes requiring 4 KiB of backing.
//!
//! The first provider with such a concrete buffer consumer must extend planning
//! at the miss boundary, before `reserve_backing` and any backing side effect.
//! Keep this extension with the allocator design (section 7) and final-review
//! finding A4 in the maintainers' design records. Its provider
//! author owns requirements for logical span, usable capacity, billable extent,
//! binding alignment, issuing context and memory type, with an exact default for
//! existing providers. Shared-slab ownership must couple one reservation/charge
//! to the whole slab until the last suballocation, cached owner and pending
//! reader retire; fallible release must preserve unconfirmed charge. Provider
//! free retention remains inside the same budget. Pinned usage is overlapping
//! attribution, not a second backing charge; a separate ceiling needs its own
//! explicit policy.
//!
//! Before enabling that consumer, `rounded_provider_reserves_before_allocate` in
//! the `device_submission` target must prove: a cap below 4,096 causes zero backend
//! allocations, neighboring bindings charge one slab, a failed second acquisition
//! rolls back only its new reservation/resources, and warm direct hits issue no
//! requirements query. Keep last-reader and confirmed-release coverage from A8/D9.
//! The existing `device_scratch_pressure_rolls_back_and_empty_kinds_do_not_allocate`
//! case covers today's exact-provider rollback and allocation-free empty requests;
//! it does not establish rounded/shared-provider support. No wider trait or new
//! provider is selected by this disposition.

use std::sync::Arc;

use crate::memory::headers::{Block, host_layout};
use crate::memory::storage::StorageLease;
use crate::memory::{Allocation, AllocationRequest, Pool};
use crate::runtime::{
    AllocationHandle, Device, MemoryKind, StreamId, Submission, SubmissionResources,
};
use crate::{ErrorKind, TensorError};

impl Pool {
    pub(crate) fn release_device_charge(&self, bytes: usize) {
        self.accounts.release_installed(bytes);
    }

    pub(crate) fn checkout_device(
        self: &Arc<Self>,
        request: &AllocationRequest,
        backend: &Arc<dyn Device>,
    ) -> Result<Allocation, TensorError> {
        self.checkout_device_on((request, backend), None)
    }

    pub(crate) fn checkout_device_on(
        self: &Arc<Self>,
        (request, backend): (&AllocationRequest, &Arc<dyn Device>),
        stream: Option<StreamId>,
    ) -> Result<Allocation, TensorError> {
        if request.bytes == 0 {
            return Allocation::empty_request(request);
        }
        host_layout(request.bytes, request.alignment)?;

        if let Some(mut block) = self.take(request, Some(backend)) {
            if let Err(error) = block.wait_on(stream) {
                self.retire(block);
                let _ = self.stats.note_miss();
                return Err(error);
            }

            block.note_requested(request.bytes);
            block.attach_pool(Arc::downgrade(self));
            self.accounts.note_requested(request.bytes);
            if self.stats.note_take() {
                self.offer_maintenance(self.accounts.requested_live_bytes(), block.charge());
            }

            return Ok(Allocation::from_block(block));
        }

        let maintain = self.stats.note_miss();
        // This is the complete billable request. Provider-specific rounding
        // would require miss-path planning before this reservation (A4).
        let (bytes, alignment) = self.prepared(request);
        let mut backing = AllocationRequest {
            bytes,
            alignment,
            ..*request
        };

        if backing.bytes > self.accounts.backing_limit() {
            backing = *request;
        }

        let mut reservation = match self.reserve_backing(backing.bytes) {
            Err(error) if backing != *request && !Self::can_retry_allocation(&error) => {
                // The policy contracted after class selection. Retry exact once.
                backing = *request;
                self.reserve_backing(backing.bytes)?
            }
            result => result?,
        };

        let handle = backend.allocate(&backing)?;
        // Transfer the reservation before validation: even rejected backing can
        // survive through clones or an unconfirmed destructor release.
        self.accounts.publish_installed(reservation.bytes());
        handle.attach_charge(self, reservation.bytes());
        reservation.disarm();

        if handle.request() != backing
            || handle.address().is_null()
            || handle.address().addr() % backing.alignment != 0
        {
            return Err(TensorError::new(
                ErrorKind::Device,
                "device allocation does not satisfy its request",
            ));
        }

        let mut block = Block::from_device(handle, Arc::clone(backend));
        block.note_requested(request.bytes);
        block.attach_pool(Arc::downgrade(self));
        self.accounts.note_requested(request.bytes);
        self.stats.note_header_alloc();
        self.stats.note_upstream();
        if maintain {
            self.offer_maintenance(self.accounts.requested_live_bytes(), block.charge());
        }

        Ok(Allocation::from_block(block))
    }
}

/// Invocation-exclusive device scratch. Attach it to submission resources before
/// returning from an asynchronous launch; it contains no borrowed planner state.
pub struct DeviceFrame {
    blocks: Vec<FrameBlock>,
}

struct FrameBlock {
    lease: StorageLease,
    handle: AllocationHandle,
}

impl FrameBlock {
    fn new(allocation: Allocation) -> Self {
        let lease = allocation.into_lease();
        let handle = lease.device_handle();
        Self { lease, handle }
    }
}

impl DeviceFrame {
    /// Reuses same-stream backing asynchronously, collecting terminal records.
    /// At 64 outstanding records per block, waits for the oldest before reuse.
    /// Other streams wait for every recorded last access before receiving an address.
    ///
    /// # Safety
    /// Every use of the returned bindings must be submitted on `stream` after
    /// the prior accesses in that stream. Context identity is checked here.
    pub unsafe fn acquire_on(
        pool: &Arc<Pool>,
        (backend, stream): (&Arc<dyn Device>, StreamId),
        requests: &[AllocationRequest],
    ) -> Result<Self, TensorError> {
        let blocks = requests
            .iter()
            .map(|request| {
                if request.device != stream.device() || request.kind == MemoryKind::Host {
                    return Err(TensorError::new(
                        ErrorKind::Device,
                        "scratch stream/context or kind mismatch",
                    ));
                }
                pool.checkout_device_on((request, backend), Some(stream))
                    .map(FrameBlock::new)
            })
            .collect::<Result<_, _>>()?;

        Ok(Self { blocks })
    }

    /// Returns exclusive scratch to the pool under its last-access event.
    /// Escaped bindings retain their ordinary leases through completion.
    /// Repeated reuse retains at most 64 records per block; their resources and
    /// failure verdicts remain owned until each record's last access ends.
    ///
    /// # Safety
    /// `submission` is ordered after every access of this frame, on the stated
    /// stream. Its resources must not own this frame or its allocations.
    pub unsafe fn retire(self, submission: Submission) {
        for FrameBlock { lease, handle } in self.blocks {
            drop(handle);
            match lease.try_unwrap() {
                Ok(mut allocation) => {
                    allocation.retire_after(submission.clone());
                    drop(allocation);
                }
                Err(lease) => {
                    let mut resources = SubmissionResources::new();
                    resources.retain(lease);
                    drop(submission.clone().retaining(resources));
                }
            }
        }
    }

    /// Checks out independent scratch blocks under the ordinary pool budget.
    pub fn acquire(
        pool: &Arc<Pool>,
        backend: &Arc<dyn Device>,
        requests: &[AllocationRequest],
    ) -> Result<Self, TensorError> {
        let blocks = requests
            .iter()
            .map(|request| {
                if request.kind == MemoryKind::Host {
                    return Err(TensorError::new(
                        ErrorKind::Device,
                        "device scratch requires device or pinned backing",
                    ));
                }
                pool.checkout_device(request, backend).map(FrameBlock::new)
            })
            .collect::<Result<_, _>>()?;

        Ok(Self { blocks })
    }

    /// Opaque scratch binding; capacity does not imply initialized bytes.
    #[inline]
    pub fn allocation(&self, index: usize) -> Option<&AllocationHandle> {
        self.blocks.get(index).map(|block| &block.handle)
    }
}

const fn assert_send_sync<T: Send + Sync>() {}
const _: () = assert_send_sync::<DeviceFrame>();
