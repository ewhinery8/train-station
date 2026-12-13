//! Original-context allocations, pinned uploads and explicit peer/staged copies.
use std::sync::{Arc, OnceLock};

use crate::cuda::context::{Context, KernelEntry};
use crate::cuda::ffi::{self, check};
use crate::kernel::KernelOutcome;
use crate::memory::AllocationRequest;
use crate::runtime::{AllocationHandle, Device, DeviceMemory, MemoryKind, ReleaseConfirmation};
use crate::{DeviceInstance, Dtype, F32_DTYPE, TensorError};

#[derive(Debug)]
pub(crate) struct Backend {
    pub(crate) context: Arc<Context>,
    device: OnceLock<DeviceInstance>,
}

/// What a validated copy request asks of the launch step.
enum CopyPlan {
    /// Zero bytes, or source and destination already coincide.
    Nothing,
    /// Enqueue on the context owned by this device.
    Launch(DeviceInstance),
}

impl Backend {
    pub(crate) fn new(context: Arc<Context>) -> Self {
        Self {
            context,
            device: OnceLock::new(),
        }
    }

    pub(crate) fn bind(&self, device: DeviceInstance) {
        self.device
            .set(device)
            .expect("backend binds once before publication");
    }

    #[inline]
    fn device(&self) -> DeviceInstance {
        *self
            .device
            .get()
            .expect("backend bound before runtime publication")
    }

    /// Checks capacity, kinds, owning context and prefix overlap in the order
    /// the copy reports them; `Nothing` means the copy is already complete.
    #[inline]
    fn plan_copy(
        &self,
        (destination, source): (&AllocationHandle, &AllocationHandle),
        bytes: usize,
    ) -> Result<CopyPlan, TensorError> {
        if bytes > destination.capacity() || bytes > source.capacity() {
            return Err(crate::cuda::error("CUDA copy exceeds allocation capacity"));
        }

        let source_device = source.kind() == MemoryKind::Device;
        let target_device = destination.kind() == MemoryKind::Device;

        if bytes == 0 {
            return Ok(CopyPlan::Nothing);
        }
        if (!source_device && source.kind() != MemoryKind::PinnedHost)
            || (!target_device && destination.kind() != MemoryKind::PinnedHost)
            || (!source_device && !target_device)
        {
            return Err(crate::cuda::error(
                "CUDA asynchronous copies require device or pinned host memory",
            ));
        }

        let owner = if target_device {
            destination.device()
        } else {
            source.device()
        };
        if owner != self.device() {
            return Err(crate::cuda::error(
                "CUDA copy destination context is not owned by this backend",
            ));
        }

        if source.device() == destination.device() && source.kind() == destination.kind() {
            let distance = source
                .address()
                .addr()
                .abs_diff(destination.address().addr());
            if distance == 0 {
                return Ok(CopyPlan::Nothing);
            }
            if distance < bytes {
                return Err(crate::cuda::error(
                    "CUDA copy does not support overlapping prefixes",
                ));
            }
        }

        Ok(CopyPlan::Launch(owner))
    }
}

struct Backing {
    context: Arc<Context>,
    address: usize,
    kind: MemoryKind,
    bytes: usize,
    confirmation: ReleaseConfirmation,
}
// SAFETY: the stable native allocation is independently owned; only the unsafe
// Device/Kernel extension writes it, while core retains all last-access leases.
unsafe impl DeviceMemory for Backing {
    #[inline]
    fn address(&self) -> *mut u8 {
        self.address as *mut u8
    }

    #[inline]
    fn release_confirmation(&self) -> Option<ReleaseConfirmation> {
        Some(self.confirmation.clone())
    }
}

impl Drop for Backing {
    fn drop(&mut self) {
        let failure = |operation, status| crate::cuda::ReleaseFailure {
            operation,
            address: self.address,
            bytes: self.bytes,
            kind: self.kind,
            status,
        };

        let _current = match self.context.enter_release() {
            Ok(current) => current,
            Err(status) => {
                self.context
                    .quarantine(failure("cuCtxPushCurrent_v2", status));
                return;
            }
        };

        #[cfg(test)]
        self.context
            .free_calls
            .fetch_add(1, std::sync::atomic::Ordering::SeqCst);

        // SAFETY: last-access ownership already drained; original context and
        // allocation kind select the exact matching deallocator. Never retry:
        // CUDA may return a prior asynchronous error even after releasing it.
        let status = unsafe {
            if self.kind == MemoryKind::PinnedHost {
                ffi::cuMemFreeHost(self.address as ffi::Handle)
            } else {
                ffi::cuMemFree_v2(self.address as u64)
            }
        };

        #[cfg(test)]
        let status = if status == 0 {
            // Model the ambiguous case: the real free succeeded, while CUDA's
            // returned status reports an earlier asynchronous failure.
            crate::cuda::context::RELEASE_FREE_FAILURE.with(std::cell::Cell::take)
        } else {
            status
        };

        if status == 0 {
            self.confirmation.confirm();
            #[cfg(test)]
            self.context
                .releases
                .fetch_add(1, std::sync::atomic::Ordering::SeqCst);
        } else {
            let operation = if self.kind == MemoryKind::PinnedHost {
                "cuMemFreeHost"
            } else {
                "cuMemFree_v2"
            };
            self.context.quarantine(failure(operation, status));
        }
    }
}

// SAFETY: allocations preserve original context/deallocator. Only pinned host
// allocations cross an asynchronous CPU boundary. Invocation-owned streams are
// drained on every failure and completions retain all native last-access owners.
unsafe impl Device for Backend {
    fn allocate(&self, request: &AllocationRequest) -> Result<AllocationHandle, TensorError> {
        if request.device != self.device()
            || request.kind == MemoryKind::Host
            || !request.alignment.is_power_of_two()
            || request.alignment > 256
            || request.bytes == 0
        {
            return Err(crate::cuda::error(
                "CUDA allocation context/kind/alignment/extent unsupported",
            ));
        }

        let _current = self.context.enter()?;
        let mut address = 0;

        // SAFETY: request is checked; native allocations satisfy at least 256B
        // alignment. A successful allocation is immediately independently owned.
        unsafe {
            match request.kind {
                MemoryKind::PinnedHost => {
                    let mut pointer = std::ptr::null_mut();
                    check(
                        ffi::cuMemHostAlloc(&mut pointer, request.bytes, 1),
                        "allocate portable pinned host",
                    )?;
                    address = pointer as u64;
                }
                MemoryKind::Device => check(
                    ffi::cuMemAlloc_v2(&mut address, request.bytes),
                    "allocate device",
                )?,
                MemoryKind::Managed => check(
                    ffi::cuMemAllocManaged(&mut address, request.bytes, 1),
                    "allocate managed",
                )?,
                MemoryKind::Host => unreachable!("rejected at boundary"),
            }

            Ok(AllocationHandle::new(
                *request,
                Backing {
                    context: Arc::clone(&self.context),
                    address: address as usize,
                    kind: request.kind,
                    bytes: request.bytes,
                    confirmation: ReleaseConfirmation::new(),
                },
            ))
        }
    }

    fn supports_fill(&self, dtype: &Dtype) -> bool {
        dtype == &F32_DTYPE
    }

    /// # Safety
    /// The `Device::fill` contract: the caller has exclusive destination access and retains it
    /// through last access.
    unsafe fn fill(
        &self,
        destination: &mut AllocationHandle,
        encoding: &[u8],
        bytes: usize,
    ) -> Result<KernelOutcome, TensorError> {
        if destination.device() != self.device()
            || destination.kind() != MemoryKind::Device
            || encoding.len() != 4
            || bytes > destination.capacity()
            || !bytes.is_multiple_of(4)
        {
            return Err(crate::cuda::error(
                "CUDA fill requires this context's dense F32 device backing",
            ));
        }

        let mut address = destination.address() as u64;
        let mut bits = u32::from_ne_bytes(encoding.try_into().expect("checked width"));
        let mut count = (bytes / 4) as u64;

        if count == 0 {
            return Ok(KernelOutcome::Ready);
        }

        let blocks = u32::try_from(count.div_ceil(256))
            .map_err(|_| crate::cuda::error("CUDA fill grid exceeds supported extent"))?;

        let mut flight = self.context.launch(destination.device())?;
        flight.retire(destination.clone());
        flight.kernel(
            (KernelEntry::Fill, [blocks, 1], [256, 1]),
            &mut [
                (&mut address as *mut u64).cast(),
                (&mut bits as *mut u32).cast(),
                (&mut count as *mut u64).cast(),
            ],
        )?;
        flight.submit()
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
        let owner = match self.plan_copy((destination, source), bytes)? {
            CopyPlan::Nothing => return Ok(KernelOutcome::Ready),
            CopyPlan::Launch(owner) => owner,
        };

        let source_device = source.kind() == MemoryKind::Device;
        let target_device = destination.kind() == MemoryKind::Device;

        let mut flight = self.context.launch(owner)?;
        let _current = self.context.enter()?;
        flight.retire(source.clone());
        flight.retire(destination.clone());

        let target = destination.address() as u64;
        let input = source.address() as u64;

        // SAFETY: caller grants exclusive output and initialized input; checked
        // capacities/kinds bound native access. Resources retain both allocations
        // until the invocation's last-access event, including staged peer copies.
        unsafe {
            let status = match (target_device, source_device) {
                (true, false) => ffi::cuMemcpyHtoDAsync_v2(
                    target,
                    source.address().cast(),
                    bytes,
                    flight.stream(),
                ),
                (false, true) => ffi::cuMemcpyDtoHAsync_v2(
                    destination.address().cast(),
                    input,
                    bytes,
                    flight.stream(),
                ),
                (true, true) if source.device() == self.device() => {
                    ffi::cuMemcpyDtoDAsync_v2(target, input, bytes, flight.stream())
                }
                (true, true) => {
                    if source.device().name() != "cuda" {
                        return Err(crate::cuda::error("CUDA peer copy requires a CUDA source"));
                    }

                    let mut source_context = std::ptr::null_mut();
                    check(
                        ffi::cuPointerGetAttribute(
                            (&mut source_context as *mut ffi::Handle).cast(),
                            ffi::POINTER_CONTEXT,
                            input,
                        ),
                        "query source context",
                    )?;

                    if !self.supports_peer_copy(source)? {
                        return Err(crate::cuda::error(
                            "CUDA peer unavailable: core-owned pinned staging required",
                        ));
                    }

                    ffi::cuMemcpyPeerAsync(
                        target,
                        self.context.raw(),
                        input,
                        source_context,
                        bytes,
                        flight.stream(),
                    )
                }
                (false, false) => unreachable!("rejected copy kind"),
            };

            check(status, "copy")?;
        }

        flight.submit()
    }

    fn supports_peer_copy(&self, source: &AllocationHandle) -> Result<bool, TensorError> {
        if source.device() == self.device() {
            return Ok(true);
        }
        if source.device().name() != "cuda" || source.kind() != MemoryKind::Device {
            return Ok(false);
        }

        let _current = self.context.enter()?;
        let mut ordinal = 0;
        let mut accessible = 0;

        // SAFETY: caller supplies a live opaque allocation; CUDA validates its
        // pointer and reports peer eligibility for the two physical ordinals.
        unsafe {
            check(
                ffi::cuPointerGetAttribute(
                    (&mut ordinal as *mut i32).cast(),
                    ffi::POINTER_DEVICE_ORDINAL,
                    source.address() as u64,
                ),
                "query peer ordinal",
            )?;
            check(
                ffi::cuDeviceCanAccessPeer(&mut accessible, self.context.ordinal, ordinal),
                "query peer capability",
            )?;
        }

        Ok(accessible != 0)
    }

    fn synchronize(&self) -> Result<(), TensorError> {
        let _current = self.context.enter()?;
        // SAFETY: synchronizes this retained current context, never another runtime.
        check(unsafe { ffi::cuCtxSynchronize() }, "synchronize context")
    }
}

#[cfg(test)]
mod tests;
