//! Initialization boundary for allocations created by `empty` constructors.

use std::mem;

use crate::error::TensorError;
use crate::execution::value::{REENTRANT_REALIZE, StorageState, Value};
use crate::memory::{Allocation, StorageBody};
use crate::runtime::MemoryDomain;

impl Value {
    /// Establish valid element encodings before storage can reach a reader.
    pub(super) fn initialize_uninitialized(&self) -> Result<(), TensorError> {
        let allocation = {
            let mut storage = self.storage.borrow_mut();
            match &*storage {
                StorageState::Uninitialized(_) => {}
                StorageState::Initializing => {
                    let error = TensorError::execution(REENTRANT_REALIZE);
                    *storage = StorageState::BadOrder(error.clone());
                    return Err(error);
                }
                _ => return Ok(()),
            }

            let StorageState::Uninitialized(allocation) =
                mem::replace(&mut *storage, StorageState::Initializing)
            else {
                unreachable!("uninitialized storage checked above")
            };
            allocation
        };

        let initialized = initialize(self, allocation);
        // Device providers may reenter observation while filling. A poisoned
        // initialization never publishes, even if the provider swallows its error.
        if let StorageState::BadOrder(error) = &*self.storage.borrow() {
            return Err(error.clone());
        }

        match initialized {
            Ok(body) => {
                self.install_state(StorageState::InTheClear(body));
                Ok(())
            }
            Err(error) => {
                self.install_state(StorageState::BadOrder(error.clone()));
                Err(error)
            }
        }
    }
}

fn initialize(value: &Value, mut allocation: Allocation) -> Result<StorageBody, TensorError> {
    let runtime = value.runtime();
    let dtype = runtime.dtype(value.dtype()).expect("bound dtype");
    let layout = value.layout();

    if value.device().memory_domain() == MemoryDomain::Host {
        let encoding = dtype.zero_encoding();
        let pointer = allocation.as_mut_ptr();

        for index in 0..layout.numel() {
            // SAFETY: empty constructors bind exclusive backing to this packed
            // layout. The descriptor supplies a valid zero representation; only
            // encoded element bytes are initialized, leaving stride holes opaque.
            unsafe {
                pointer
                    .add(index * layout.element_stride())
                    .copy_from_nonoverlapping(encoding.as_ptr(), encoding.len());
            }
        }

        return Ok(StorageBody::Unique(allocation));
    }

    if let Some(backend) = runtime.catalog().device_backend(*value.device())
        && dtype.element_stride() == dtype.width()
        && backend.supports_fill(dtype)
    {
        // This shared owner remains unpublished until terminal completion.
        let lease = allocation.into_lease();

        if layout.numel() != 0 {
            let mut handle = lease.device_handle();
            let _admission = runtime.admit_submission()?;
            // SAFETY: dense accepted dtype, exclusive unpublished destination;
            // the lease and encoding remain owned through terminal completion.
            let outcome = unsafe {
                backend.fill(
                    &mut handle,
                    dtype.zero_encoding(),
                    layout.checkout_bytes(dtype.width()),
                )
            }?;

            if let crate::kernel::KernelOutcome::Submitted(submission) = outcome {
                submission.wait()?;
            }
        }

        return Ok(StorageBody::Shared(lease));
    }

    // Constructor policy refuses unsupported native fill. Release unused backing
    // before propagating that refusal through the shared fill boundary.
    drop(allocation);
    let lease = crate::tensor::initialize_empty_fallback(
        runtime,
        (layout, value.dtype(), *value.device()),
    )?;

    Ok(StorageBody::Shared(lease))
}
