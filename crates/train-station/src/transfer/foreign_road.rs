//! Interchange packet for another owner; `Transfer` is the sendable payload.

use std::fmt;

use crate::dtype::Dtype;
use crate::error::{ErrorKind, TensorError};
use crate::execution::{ReadyValue, Value};
use crate::layout::Layout;
use crate::memory::StorageLease;
use crate::runtime::DeviceInstance;
use crate::runtime::default_runtime;
use crate::tensor::Tensor;

/// Immutable, completed value that can be shared across owner threads.
///
/// [`Self::receive`] imports into the current owner, sharing compatible host
/// storage. No gradient history or owner-local graph is retained.
#[derive(Clone)]
pub struct Transfer {
    dtype: Dtype,
    device: DeviceInstance,
    layout: Layout,
    lease: StorageLease,
    backend: Option<std::sync::Arc<dyn crate::Device>>,
}

impl Transfer {
    pub(crate) fn capture(tensor: &Tensor) -> Result<Self, TensorError> {
        let lease = Value::realize(tensor.value())?;
        Ok(Self {
            backend: if tensor.device().identity() == crate::CPU_DEVICE {
                None
            } else {
                Some(std::sync::Arc::clone(
                    tensor
                        .value()
                        .runtime()
                        .catalog()
                        .device_backend(*tensor.device())
                        .ok_or_else(|| incompatible("foreign transfer has no backend"))?,
                ))
            },
            dtype: *tensor.dtype(),
            device: lease.device(),
            layout: tensor.layout().clone(),
            lease,
        })
    }

    /// Reconstructs an untracked Tensor in the current constructor owner.
    ///
    /// # Errors
    ///
    /// [`ErrorKind::Transfer`] if the full dtype representation or concrete
    /// device identity/version is absent. Owner initialization can also fail.
    pub fn receive(&self) -> Result<Tensor, TensorError> {
        let runtime = default_runtime()?;

        let dtype = runtime
            .catalog()
            .lookup_dtype(self.dtype.identity())
            .filter(|&id| runtime.dtype(id) == Some(&self.dtype))
            .ok_or_else(|| incompatible("transfer dtype representation is not installed"))?;
        let device = runtime
            .catalog()
            .lookup_device(self.device.identity())
            .copied()
            .ok_or_else(|| incompatible("transfer device/provider version or context is absent"))?;

        if let Some(original) = &self.backend
            && runtime
                .catalog()
                .device_backend(device)
                .is_none_or(|backend| !std::sync::Arc::ptr_eq(original, backend))
        {
            return Err(incompatible(
                "foreign transfer requires the original backend context",
            ));
        }

        Ok(Tensor::from_value(Value::ready(ReadyValue {
            runtime,
            dtype,
            device,
            layout: self.layout.clone(),
            lease: self.lease.clone(),
        })))
    }

    #[inline]
    /// Element representation captured from the source tensor.
    pub const fn dtype(&self) -> &Dtype {
        &self.dtype
    }

    /// Original storage device, including its source catalog-qualified identity.
    #[inline]
    pub const fn device(&self) -> &DeviceInstance {
        &self.device
    }

    #[inline]
    /// Logical-to-storage mapping retained by the snapshot.
    pub const fn layout(&self) -> &Layout {
        &self.layout
    }
}

impl fmt::Debug for Transfer {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("Transfer")
            .field("dtype", &self.dtype)
            .field("device", &self.device)
            .field("layout", &self.layout)
            .finish_non_exhaustive()
    }
}

fn incompatible(message: &'static str) -> TensorError {
    TensorError::new(ErrorKind::Transfer, message)
}

const fn assert_send_sync<T: Send + Sync>() {}
const _: () = assert_send_sync::<Transfer>();
