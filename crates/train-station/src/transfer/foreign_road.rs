//! The sendable [`Transfer`] payload.

use std::fmt;

use crate::dtype::Dtype;
use crate::error::{ErrorKind, TensorError};
use crate::execution::{ReadyValue, Value};
use crate::layout::Layout;
use crate::memory::StorageLease;
use crate::runtime::DeviceInstance;
use crate::runtime::default_runtime;
use crate::tensor::Tensor;

/// Immutable, completed tensor value that can move between threads.
///
/// [`Tensor`] is `!Send`; capture a snapshot with [`Tensor::transfer`], send it, and call
/// [`Self::receive`] on the receiving thread. The snapshot is `Send + Sync` and keeps no
/// gradient history.
///
/// # Examples
///
/// ```
/// use train_station::Tensor;
///
/// let tensor = Tensor::from_slice(&[1.0_f32, 2.0])?;
/// let transfer = tensor.transfer()?;
/// let values = std::thread::spawn(move || -> Result<Vec<f32>, train_station::TensorError> {
///     transfer.receive()?.to_vec::<f32>()
/// })
/// .join()
/// .expect("receiver thread panicked")?;
/// assert_eq!(values, vec![1.0, 2.0]);
/// # Ok::<(), train_station::TensorError>(())
/// ```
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

    /// Imports the value as an untracked tensor in the current thread's default runtime.
    ///
    /// Compatible host storage is shared rather than copied.
    ///
    /// # Errors
    ///
    /// [`ErrorKind::Transfer`] if the default runtime lacks the dtype representation or the
    /// device, or a non-CPU device's original backend context. Creating the default runtime
    /// can also fail.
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

    /// Device that holds the captured storage.
    #[inline]
    pub const fn device(&self) -> &DeviceInstance {
        &self.device
    }

    #[inline]
    /// Layout of the captured value.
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
