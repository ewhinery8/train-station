//! Allocation-only factories; typed observation initializes the backing before publication.

use crate::dtype::{CatalogDtypeId, Dtype, F32_DTYPE, TensorOptions};
use crate::execution::{DeferredOutput, Value};
use crate::memory::{AllocationRequest, StorageLease, payload_alignment};
use crate::runtime::{CPU_DEVICE, DeviceInstance, MemoryKind, Runtime, default_runtime};
use crate::tensor::{Layout, Tensor};
use crate::{ErrorKind, TensorError};

use super::{fill_device, filled, installed_dtype};

impl Tensor {
    /// Allocates an F32 tensor of `shape` without initializing its elements (`torch.empty`).
    ///
    /// Contents are unspecified until overwritten; safe reads of the elements observe valid
    /// values. A non-CPU default device must support native F32 fill.
    ///
    /// # Errors
    ///
    /// Same as [`Self::empty_with`].
    pub fn empty(shape: &[usize]) -> Result<Self, TensorError> {
        Self::empty_with(shape, TensorOptions::new(&F32_DTYPE))
    }

    /// Allocates a detached tensor with the dtype and device of `options`, without a fill
    /// (`torch.empty` with `dtype`).
    ///
    /// Contents are unspecified until overwritten; safe reads of the elements observe valid
    /// values. A non-CPU target must support native fill for the dtype, even for an empty
    /// shape; no host fill or upload is used.
    ///
    /// # Errors
    ///
    /// [`ErrorKind::Dtype`] if the dtype is not installed in the default runtime,
    /// [`ErrorKind::Layout`] if `shape` is invalid, [`ErrorKind::Device`] if the target lacks
    /// native fill (reported before allocation), [`ErrorKind::Allocation`] if storage cannot
    /// be allocated.
    pub fn empty_with(shape: &[usize], options: TensorOptions) -> Result<Self, TensorError> {
        allocated(default_runtime()?, shape, (options.dtype, options.device))
    }

    /// Allocates a detached, contiguous tensor with this tensor's shape, dtype and device,
    /// without a fill (`torch.empty_like`).
    ///
    /// The source is not realized. A non-CPU source device must support native fill, as in
    /// [`Self::empty_with`].
    ///
    /// # Errors
    ///
    /// [`ErrorKind::Device`] if a non-CPU source device lacks native fill for the dtype,
    /// [`ErrorKind::Layout`] or [`ErrorKind::Allocation`] if storage cannot be set up.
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
