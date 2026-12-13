//! Synthetic device queue for measuring submission overhead, not accelerator speed.
use std::alloc::{Layout as AllocationLayout, alloc, dealloc};
use std::ptr::NonNull;
use std::sync::atomic::{AtomicU64, Ordering};

use train_station::kernel::{
    Kernel, KernelCall, KernelIdentity, KernelOutcome, KernelSignature, KernelSpec,
};
use train_station::memory::AllocationRequest;
use train_station::operation::{
    Arity, EffectSet, FailureBehavior, InferredOutputs, Operation, OperationDomain,
    OperationIdentity, OperationKey, OperationSpec, OutputAlias, TensorSpec,
};
use train_station::runtime::{
    AllocationHandle, Completion, Device, DeviceIdentity, DeviceMemory, EventId, MemoryDomain,
    ProviderIdentity, StreamId, Submission, SubmissionResources,
};
use train_station::tensor::Layout;
use train_station::{RuntimeBuilder, Tensor, TensorError};

const DEVICE: DeviceIdentity = DeviceIdentity::new("submission-overhead", "1.0.0", "simulated")
    .with_memory_domain(MemoryDomain::Device);
const OPERATION: OperationIdentity = OperationIdentity {
    name: "queued-byte-copy",
    version: "1.0.0",
};
/// Reserved provider selector in the existing timed-runtime builder.
pub(crate) const PATH: u32 = u32::MAX;

pub(crate) fn request(name: &str, attributes: &[u8]) -> bool {
    name == "graph_probe" && attributes.len() == 8 && attributes[..4] == 14u32.to_le_bytes()
}

pub(crate) fn builder(mut builder: RuntimeBuilder) -> Result<RuntimeBuilder, TensorError> {
    builder.register_device_backend(DEVICE, Simulated)?;
    builder.register_operation::<Copy>(OperationSpec {
        identity: OPERATION,
        domain: OperationDomain::ANY,
        input_arity: Arity::Exact(1),
        failure: FailureBehavior::ContentTotal,
        aliases: &[OutputAlias::Fresh],
        effects: EffectSet::PURE,
    })?;
    builder.register_kernel(
        KernelSpec {
            operation: OPERATION,
            identity: KernelIdentity {
                name: OPERATION.name,
                version: "1.0.0",
            },
            priority: 0,
            provider: ProviderIdentity::of::<Queued>("1.0.0"),
        },
        Queued(AtomicU64::new(0)),
    )?;
    Ok(builder)
}

struct Backing {
    pointer: NonNull<u8>,
    layout: AllocationLayout,
}
// SAFETY: unique stable backing; only trusted fake-device calls grant access.
unsafe impl Send for Backing {}
// SAFETY: a shared owner grants no mutable access; core supplies exclusive output.
unsafe impl Sync for Backing {}
// SAFETY: exact layout and original allocator remain owned through deallocation.
unsafe impl DeviceMemory for Backing {
    fn address(&self) -> *mut u8 {
        self.pointer.as_ptr()
    }
}

impl Drop for Backing {
    fn drop(&mut self) {
        // SAFETY: original live allocation and unchanged original layout.
        unsafe {
            dealloc(self.pointer.as_ptr(), self.layout);
        }
    }
}

#[derive(Debug)]
struct Simulated;
// SAFETY: simulated foreign addresses are host-backed, but only this provider
// dereferences them. Copies complete synchronously and preserve all bytes.
unsafe impl Device for Simulated {
    fn allocate(&self, request: &AllocationRequest) -> Result<AllocationHandle, TensorError> {
        let layout =
            AllocationLayout::from_size_align(request.bytes().max(1), request.alignment()).unwrap();
        // SAFETY: nonzero checked layout; Backing immediately owns successful allocation.
        let pointer = NonNull::new(unsafe { alloc(layout) }).ok_or_else(|| {
            TensorError::new(
                train_station::ErrorKind::Allocation,
                "simulation allocation failed",
            )
        })?;
        // SAFETY: complete exact allocation contract with independently owned backing.
        Ok(unsafe { AllocationHandle::new(*request, Backing { pointer, layout }) })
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
        assert!(bytes <= destination.capacity() && bytes <= source.capacity());
        // SAFETY: checked prefix, source completion and exclusive destination from core.
        unsafe {
            std::ptr::copy_nonoverlapping(source.address(), destination.address(), bytes);
        }
        Ok(KernelOutcome::Ready)
    }

    fn supports_dependencies(&self) -> bool {
        true
    }

    fn synchronize(&self) -> Result<(), TensorError> {
        Ok(())
    }
}

#[derive(Clone, Copy)]
struct Copy;
impl Operation for Copy {
    const FAILURE: FailureBehavior = FailureBehavior::ContentTotal;
    type Attributes = ();
    type Output = Tensor;
    fn attributes(&self) -> &() {
        &()
    }

    fn infer(_: &(), inputs: &[TensorSpec<&Layout>]) -> Result<InferredOutputs, TensorError> {
        let input = inputs[0];
        Ok(InferredOutputs::one(TensorSpec::new(
            input.dtype,
            input.layout.clone(),
            input.device,
        )))
    }

    fn key(_: &()) -> Option<OperationKey> {
        Some(OperationKey::new([]))
    }
}

struct Queued(AtomicU64);
struct DeferredCopy {
    source: *const u8,
    destination: *mut u8,
    bytes: usize,
    dependencies: Vec<Submission>,
}
// SAFETY: scoped core leases cover both addresses until this completion's final wait.
unsafe impl Send for DeferredCopy {}
// SAFETY: core Submission serializes wait through OnceLock; is_complete touches no data.
unsafe impl Sync for DeferredCopy {}
// SAFETY: wait completes all predecessors before reading and returns only after
// the complete copy. Errors perform no read/write; no threads or DMA remain.
unsafe impl Completion for DeferredCopy {
    fn wait(&self) -> Result<(), TensorError> {
        for dependency in &self.dependencies {
            dependency.wait()?;
        }

        // SAFETY: completed initialized input, exclusive destination and exact span.
        unsafe {
            std::ptr::copy_nonoverlapping(self.source, self.destination, self.bytes);
        }

        Ok(())
    }

    fn is_complete(&self) -> bool {
        false
    }
}
// SAFETY: contiguous fake-device F32 only; pending inputs are read only after
// dependencies complete; core attaches data/catalog owners before any wait.
unsafe impl Kernel for Queued {
    type Attributes = ();
    const CPU_ONLY: bool = false;
    const ACCEPTS_DEPENDENCIES: bool = true;
    fn supports(&self, _: &(), signature: KernelSignature<'_>) -> bool {
        signature.inputs.len() == 1
            && signature.inputs[0].device == DEVICE
            && signature.inputs[0].dtype == train_station::F32_DTYPE.identity()
            && signature.inputs[0].layout.is_contiguous()
    }

    fn run(&self, _: &(), mut call: KernelCall<'_>) -> Result<KernelOutcome, TensorError> {
        let offset = call.inputs()[0].spec().layout.byte_offset();
        let completion = DeferredCopy {
            source: call.inputs()[0].as_ptr().wrapping_add(offset),
            bytes: call.inputs()[0].spec().layout.numel() * 4,
            dependencies: call.dependencies().to_vec(),
            destination: call.outputs()[0].as_mut_ptr().wrapping_add(offset),
        };

        // SAFETY: completion performs all access while core retains scoped owners.
        Ok(KernelOutcome::Submitted(unsafe {
            Submission::new(
                EventId::new(
                    StreamId::new(call.device().unwrap(), 0),
                    self.0.fetch_add(1, Ordering::Relaxed),
                ),
                completion,
                SubmissionResources::new(),
            )
        }))
    }
}

pub(crate) fn apply(input: &Tensor, serial: bool) -> Result<Tensor, TensorError> {
    let runtime = train_station::default_runtime()?;
    let device = runtime.catalog().lookup_device(DEVICE).unwrap();
    let mut output = input.to_device(device)?;

    for _ in 0..4 {
        output = output.apply(Copy)?;
        if serial {
            output.eval()?;
        }
    }

    output.to_device(runtime.cpu_device().unwrap())
}

#[cfg(test)]
mod tests;
