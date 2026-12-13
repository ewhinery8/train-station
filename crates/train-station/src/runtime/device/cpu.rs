//! Synchronous implementation of the open device boundary for host memory.
use std::ptr;

use crate::TensorError;
use crate::kernel::KernelOutcome;
use crate::memory::{Allocation, AllocationRequest};
use crate::runtime::{AllocationHandle, Device, DeviceMemory, MemoryDomain, MemoryKind};

/// The built-in [`Device`] for ordinary host memory; allocation and copies are synchronous.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq, Hash)]
pub struct CpuDevice;

struct HostMemory(Allocation);

// SAFETY: Allocation owns host memory with independent, thread-safe destruction.
unsafe impl DeviceMemory for HostMemory {
    fn address(&self) -> *mut u8 {
        self.0.as_ptr().cast_mut()
    }
}

// SAFETY: host allocation and synchronous copies complete before returning.
unsafe impl Device for CpuDevice {
    fn allocate(&self, request: &AllocationRequest) -> Result<AllocationHandle, TensorError> {
        if request.kind != MemoryKind::Host || request.device.memory_domain() != MemoryDomain::Host
        {
            return Err(TensorError::device(
                "CPU allocation requires ordinary host memory",
            ));
        }

        let allocation =
            Allocation::allocate_host(request.bytes, request.alignment, request.device)?;
        // SAFETY: host allocation satisfies the validated request and owns its deallocator.
        Ok(unsafe { AllocationHandle::new(*request, HostMemory(allocation)) })
    }

    /// # Safety
    /// The `Device::copy` contract: the caller has exclusive destination access, initialized source
    /// bytes, and retains both until completion.
    unsafe fn copy(
        &self,
        destination: &mut AllocationHandle,
        source: &AllocationHandle,
        bytes: usize,
    ) -> Result<KernelOutcome, TensorError> {
        if destination.kind() != MemoryKind::Host
            || source.kind() != MemoryKind::Host
            || bytes > destination.capacity()
            || bytes > source.capacity()
        {
            return Err(TensorError::device("incompatible CPU copy"));
        }

        // SAFETY: caller proves exclusive destination and readable source; checked
        // host kinds and capacities establish accessible, nonoverlapping regions.
        unsafe {
            ptr::copy(source.address(), destination.address(), bytes);
        }

        Ok(KernelOutcome::Ready)
    }

    fn synchronize(&self) -> Result<(), TensorError> {
        Ok(())
    }
}
