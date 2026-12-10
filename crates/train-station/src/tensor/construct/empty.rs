//! Allocation-only factories; typed observation initializes the backing before publication.

use crate::dtype::{CatalogDtypeId, Dtype, F32_DTYPE, TensorOptions};
use crate::execution::{DeferredOutput, Value};
use crate::memory::{AllocationRequest, StorageLease, payload_alignment};
use crate::runtime::{CPU_DEVICE, DeviceInstance, MemoryKind, Runtime, default_runtime};
use crate::tensor::Tensor;
use crate::{ErrorKind, Layout, TensorError};

use super::{fill_device, filled, installed_dtype};

impl Tensor {
    /// Allocates contiguous F32 storage without initializing its elements.
    /// Safe observation establishes valid values before exposing typed data.
    /// A non-CPU default device must support native F32 fill for that observation.
    ///
    /// # Errors
    ///
    /// Dtype, layout, device, or allocation failure.
    pub fn empty(shape: &[usize]) -> Result<Self, TensorError> {
        Self::empty_with(shape, TensorOptions::new(&F32_DTYPE))
    }

    /// Allocates detached storage in the requested dtype and placement, without a fill.
    /// Contents are unspecified until overwritten; safe reads initialize valid elements.
    /// Returns [`ErrorKind::Device`] before allocation if a non-CPU target lacks native
    /// fill for this dtype, including for empty shapes. No host fill or upload is used.
    ///
    /// # Errors
    ///
    /// Dtype, layout, device, or allocation failure.
    pub fn empty_with(shape: &[usize], options: TensorOptions) -> Result<Self, TensorError> {
        allocated(default_runtime()?, shape, (options.dtype, options.device))
    }

    /// Allocates detached contiguous storage with this tensor's shape, dtype and device.
    /// Does not realize the source or initialize the new elements.
    /// Requires native dtype fill on a non-CPU source device, as in [`Self::empty_with`].
    ///
    /// # Errors
    ///
    /// Layout, device, or allocation failure.
    pub fn empty_like(&self) -> Result<Self, TensorError> {
        allocated(
            self.value().runtime().clone(),
            self.shape(),
            (self.dtype(), Some(*self.device())),
        )
    }
}

fn allocated(
    runtime: Runtime,
    shape: &[usize],
    (descriptor, target): (&Dtype, Option<DeviceInstance>),
) -> Result<Tensor, TensorError> {
    let dtype = installed_dtype(&runtime, descriptor)?;
    let layout = Layout::from_shape(shape, descriptor.element_stride())?;
    let device = fill_device(&runtime, descriptor, target)?;
    let bytes = layout.checkout_bytes(descriptor.width());
    let request = AllocationRequest {
        bytes,
        alignment: payload_alignment(bytes, descriptor.alignment()),
        device,
        kind: MemoryKind::for_device(device),
    };

    let allocation = if device.identity() == CPU_DEVICE {
        runtime.retry_storage(|| runtime.pool().checkout(&request))?
    } else {
        let backend = runtime.catalog().device_backend(device).ok_or_else(|| {
            TensorError::new(ErrorKind::Device, "device has no allocation backend")
        })?;
        runtime.retry_storage(|| runtime.pool().checkout_device(&request, backend))?
    };
    allocation.bind_layout(&layout, descriptor.width())?;

    Ok(Tensor::from_value(Value::uninitialized(
        runtime,
        DeferredOutput {
            dtype,
            layout,
            device,
        },
        allocation,
    )))
}

pub(crate) fn initialize_empty_fallback(
    runtime: &Runtime,
    (layout, dtype, device): (&Layout, CatalogDtypeId, DeviceInstance),
) -> Result<StorageLease, TensorError> {
    let descriptor = runtime.dtype(dtype).expect("installed empty dtype");
    let initialized = filled(
        runtime.clone(),
        (layout.shape(), descriptor),
        (Some(device), descriptor.zero_encoding()),
    )?;
    Value::realize(initialized.value())
}
