//! Typed constructors and packing writes.

use crate::dtype::{Bool, CatalogDtypeId, Dtype, Element, F32_DTYPE, TensorOptions};
use crate::error::{ErrorKind, TensorError};
use crate::execution::ReadyValue;
use crate::layout::Layout;
use crate::memory::{Allocation, AllocationRequest};
use crate::runtime::{CPU_DEVICE, DeviceInstance, Runtime, default_runtime};

use crate::tensor::Tensor;

mod empty;

pub(crate) use empty::initialize_empty_fallback;

impl Tensor {
    /// Creates a rank-0 tensor holding `value` (`torch.tensor(value)`).
    ///
    /// The dtype is `T`'s. An unsuffixed float literal is `f64` in Rust, so `scalar(2.0)` is
    /// F64; write `2.0_f32` for F32. The value is uploaded when the default runtime's default
    /// device is not the CPU.
    ///
    /// # Errors
    ///
    /// [`ErrorKind::Dtype`] or [`ErrorKind::Device`] if `T` is not installed in the default
    /// runtime, [`ErrorKind::Allocation`] if storage cannot be allocated.
    ///
    /// # Examples
    ///
    /// ```
    /// use train_station::Tensor;
    ///
    /// let weight = Tensor::scalar(0.5_f32)?;
    /// assert_eq!(weight.rank(), 0);
    /// assert_eq!(weight.item::<f32>()?, 0.5);
    /// # Ok::<(), train_station::TensorError>(())
    /// ```
    pub fn scalar<T: Element>(value: T) -> Result<Self, TensorError> {
        Self::from_iter([value], &[])
    }

    /// Creates a rank-1 tensor of shape `[values.len()]` copied from `values`
    /// (`torch.tensor(values)`).
    ///
    /// The dtype is `T`'s. An unsuffixed float literal is `f64` in Rust, so
    /// `from_slice(&[1.0, 2.0])` is F64; suffix one element (`1.0_f32`) for F32. The values are
    /// uploaded when the default runtime's default device is not the CPU.
    ///
    /// # Errors
    ///
    /// Same as [`Self::from_iter`], without the shape mismatch.
    ///
    /// # Examples
    ///
    /// ```
    /// use train_station::Tensor;
    ///
    /// let tensor = Tensor::from_slice(&[1.0_f32, 2.0, 3.0])?;
    /// assert_eq!(tensor.shape(), &[3]);
    /// assert_eq!(tensor.to_vec::<f32>()?, vec![1.0, 2.0, 3.0]);
    /// # Ok::<(), train_station::TensorError>(())
    /// ```
    pub fn from_slice<T: Element>(values: &[T]) -> Result<Self, TensorError> {
        Self::from_iter(values.iter().copied(), &[values.len()])
    }

    /// Creates a rank-1 Boolean tensor of shape `[values.len()]`.
    ///
    /// Each Rust `bool` is stored as byte `0` or `1`. Read the values back with
    /// `T =` [`Bool`](crate::Bool).
    ///
    /// # Errors
    ///
    /// Same as [`Self::from_iter`], without the shape mismatch.
    pub fn from_bool_slice(values: &[bool]) -> Result<Self, TensorError> {
        Self::from_iter(values.iter().copied().map(Bool::from_bool), &[values.len()])
    }

    /// Creates a contiguous tensor of `shape` filled from `values` in row-major order.
    ///
    /// The values are packed on the CPU, then uploaded when the default runtime's default
    /// device is not the CPU; an upload failure returns before a tensor is published.
    ///
    /// # Errors
    ///
    /// [`ErrorKind::Shape`] if the iterator length differs from the element count of `shape`.
    /// [`ErrorKind::Layout`] if `shape` is invalid, [`ErrorKind::Dtype`] if `T` is not
    /// installed in the default runtime or a Boolean element is not byte `0` or `1`, and
    /// [`ErrorKind::Device`] or [`ErrorKind::Allocation`] if storage cannot be set up.
    ///
    /// # Examples
    ///
    /// ```
    /// use train_station::Tensor;
    ///
    /// let matrix = Tensor::from_iter(1..=6_i32, &[2, 3])?;
    /// assert_eq!(matrix.shape(), &[2, 3]);
    /// assert_eq!(matrix.to_vec::<i32>()?, vec![1, 2, 3, 4, 5, 6]);
    /// # Ok::<(), train_station::TensorError>(())
    /// ```
    pub fn from_iter<T: Element, I: IntoIterator<Item = T>>(
        values: I,
        shape: &[usize],
    ) -> Result<Self, TensorError> {
        let runtime = default_runtime()?;
        let descriptor = T::descriptor();
        let dtype = installed_dtype(&runtime, descriptor)?;
        let layout = Layout::from_shape(shape, descriptor.element_stride())?;
        let mut values = values.into_iter();
        let numel = layout.numel();
        let (lower, upper) = values.size_hint();

        if upper == Some(lower) && lower != numel {
            return Err(count_mismatch());
        }

        let mut allocation = checkout(&runtime, &layout, descriptor)?;
        write_iter(&mut allocation, &layout, &mut values)?;
        let device = allocation.device();

        from_host_values(ReadyValue {
            runtime,
            dtype,
            layout,
            device,
            lease: allocation.into_lease(),
        })
    }

    /// Creates an F32 tensor of zeros (`torch.zeros`).
    ///
    /// A non-CPU default device must support native fill; a host fill is never uploaded.
    ///
    /// # Errors
    ///
    /// [`ErrorKind::Layout`] if `shape` is invalid, [`ErrorKind::Device`] if the default
    /// device lacks native fill, [`ErrorKind::Allocation`] if storage cannot be allocated.
    ///
    /// # Examples
    ///
    /// ```
    /// use train_station::Tensor;
    ///
    /// let zeros = Tensor::zeros(&[2, 2])?;
    /// assert_eq!(zeros.to_vec::<f32>()?, vec![0.0; 4]);
    /// # Ok::<(), train_station::TensorError>(())
    /// ```
    pub fn zeros(shape: &[usize]) -> Result<Self, TensorError> {
        filled_encoded(shape, &F32_DTYPE, None)
    }

    /// Zeros of an installed dtype descriptor that need not be `'static` (adjoints of a
    /// tensor whose dtype was read from its catalog).
    pub(crate) fn zeros_for(shape: &[usize], dtype: &Dtype) -> Result<Self, TensorError> {
        filled_encoded(shape, dtype, None)
    }

    /// Creates a zero-filled tensor with the dtype and device of `options`
    /// (`torch.zeros` with `dtype`).
    ///
    /// A non-CPU device must support native fill, including for empty shapes.
    ///
    /// # Errors
    ///
    /// [`ErrorKind::Dtype`] if the dtype is not installed in the default runtime,
    /// [`ErrorKind::Layout`] if `shape` is invalid, [`ErrorKind::Device`] if the device lacks
    /// native fill, [`ErrorKind::Allocation`] if storage cannot be allocated.
    pub fn zeros_with(shape: &[usize], options: TensorOptions) -> Result<Self, TensorError> {
        filled_encoded(shape, options.dtype, options.device)
    }

    /// Creates an F32 tensor of ones (`torch.ones`).
    ///
    /// A non-CPU default device must support native fill; a host fill is never uploaded.
    ///
    /// # Errors
    ///
    /// Same as [`Self::zeros`].
    pub fn ones(shape: &[usize]) -> Result<Self, TensorError> {
        filled_f32(shape, 1.0)
    }

    /// Creates a tensor of ones with the dtype and device of `options` (`torch.ones` with
    /// `dtype`).
    ///
    /// # Errors
    ///
    /// Same as [`Self::full_with`].
    pub fn ones_with(shape: &[usize], options: TensorOptions) -> Result<Self, TensorError> {
        Self::full_with(shape, 1i32, options)
    }

    /// Creates a detached tensor filled with `value` in the dtype and device of `options`
    /// (`torch.full` with `dtype`).
    ///
    /// The scalar is converted once to the requested dtype. A non-CPU target must support
    /// native fill for that exact dtype, even for an empty shape; otherwise the call fails
    /// without filling or uploading on the host.
    ///
    /// # Errors
    ///
    /// [`ErrorKind::Dtype`] if the dtype is not installed or `value` does not fit it,
    /// [`ErrorKind::Layout`] if `shape` is invalid, [`ErrorKind::Device`] if the device lacks
    /// native fill, [`ErrorKind::Allocation`] if storage cannot be allocated.
    pub fn full_with(
        shape: &[usize],
        value: impl Into<crate::ops::FillScalar>,
        options: TensorOptions,
    ) -> Result<Self, TensorError> {
        let encoding = value.into().encode(options.dtype)?;
        filled(
            default_runtime()?,
            (shape, options.dtype),
            (options.device, &encoding[..options.dtype.width()]),
        )
    }

    /// Creates an F32 tensor filled with `value` (`torch.full`).
    ///
    /// A non-CPU default device must support native fill; a host fill is never uploaded.
    ///
    /// # Errors
    ///
    /// Same as [`Self::zeros`].
    pub fn full(shape: &[usize], value: f32) -> Result<Self, TensorError> {
        filled_f32(shape, value)
    }

    /// Creates detached zeros with this tensor's shape, dtype, device and runtime
    /// (`torch.zeros_like`).
    ///
    /// The result is contiguous even for a noncontiguous source. The source is not realized.
    ///
    /// # Errors
    ///
    /// [`ErrorKind::Device`] if a non-CPU source device lacks native fill for the dtype,
    /// [`ErrorKind::Layout`] or [`ErrorKind::Allocation`] if storage cannot be set up.
    ///
    /// # Examples
    ///
    /// ```
    /// use train_station::Tensor;
    ///
    /// let source = Tensor::from_slice(&[1.0_f32, 2.0])?;
    /// assert_eq!(source.zeros_like()?.to_vec::<f32>()?, vec![0.0, 0.0]);
    /// # Ok::<(), train_station::TensorError>(())
    /// ```
    pub fn zeros_like(&self) -> Result<Self, TensorError> {
        filled(
            self.value().runtime().clone(),
            (self.shape(), self.dtype()),
            (Some(*self.device()), self.dtype().zero_encoding()),
        )
    }

    /// Creates detached, contiguous ones with this tensor's shape, dtype and device
    /// (`torch.ones_like`).
    ///
    /// # Errors
    ///
    /// Same as [`Self::full_like`].
    pub fn ones_like(&self) -> Result<Self, TensorError> {
        self.full_like(1i32)
    }

    /// Creates a detached, contiguous tensor filled with `value`, with this tensor's shape,
    /// dtype, device and runtime (`torch.full_like`).
    ///
    /// The scalar is converted once. The source is not realized.
    ///
    /// # Errors
    ///
    /// [`ErrorKind::Dtype`] if `value` does not fit the dtype, [`ErrorKind::Device`] if a
    /// non-CPU source device lacks native fill for the dtype, [`ErrorKind::Layout`] or
    /// [`ErrorKind::Allocation`] if storage cannot be set up.
    pub fn full_like(&self, value: impl Into<crate::ops::FillScalar>) -> Result<Self, TensorError> {
        let descriptor = self.dtype();
        let encoding = value.into().encode(descriptor)?;
        filled(
            self.value().runtime().clone(),
            (self.shape(), descriptor),
            (Some(*self.device()), &encoding[..descriptor.width()]),
        )
    }
}

pub(super) fn from_host_values(parts: ReadyValue) -> Result<Tensor, TensorError> {
    let target = parts.runtime.default_device().copied();
    let tensor = Tensor::from_value(crate::execution::Value::ready(parts));

    match target {
        Some(device) if tensor.device().id() != device.id() => tensor.to_device(&device),
        _ => Ok(tensor),
    }
}

fn fill_device(
    runtime: &Runtime,
    descriptor: &Dtype,
    target: Option<DeviceInstance>,
) -> Result<DeviceInstance, TensorError> {
    let device = target
        .or_else(|| runtime.default_device().copied())
        .or_else(|| runtime.cpu_device().copied())
        .ok_or_else(|| TensorError::device("no constructor device installed"))?;

    if runtime.catalog().device(device.id()) != Some(&device) {
        return Err(TensorError::device(
            "constructor device is not registered in this runtime",
        ));
    }

    if device.identity() != CPU_DEVICE
        && (descriptor.element_stride() != descriptor.width()
            || !runtime
                .catalog()
                .device_backend(device)
                .is_some_and(|backend| backend.supports_fill(descriptor)))
    {
        return Err(TensorError::device(
            "constructor device does not support native fill for the requested dtype",
        ));
    }

    Ok(device)
}

pub(super) fn installed_dtype(
    runtime: &Runtime,
    descriptor: &Dtype,
) -> Result<CatalogDtypeId, TensorError> {
    runtime
        .catalog()
        .lookup_dtype(descriptor.identity())
        .filter(|&id| runtime.dtype(id) == Some(descriptor))
        .ok_or_else(|| {
            TensorError::new(
                ErrorKind::Dtype,
                "dtype representation is not installed in the runtime catalog",
            )
        })
}

pub(super) fn checkout(
    runtime: &Runtime,
    layout: &Layout,
    dtype: &Dtype,
) -> Result<Allocation, TensorError> {
    let Some(device) = runtime.cpu_device().copied() else {
        return Err(TensorError::new(
            ErrorKind::Device,
            "CPU device is not installed",
        ));
    };

    let bytes = layout.checkout_bytes(dtype.width());
    let allocation = runtime.retry_storage(|| {
        runtime.pool().checkout(&AllocationRequest {
            kind: crate::runtime::MemoryKind::Host,
            bytes,
            alignment: crate::memory::payload_alignment(bytes, dtype.alignment()),
            device,
        })
    })?;

    allocation.bind_layout(layout, dtype.width())?;
    Ok(allocation)
}

fn filled_f32(shape: &[usize], value: f32) -> Result<Tensor, TensorError> {
    filled(
        default_runtime()?,
        (shape, &F32_DTYPE),
        (None, &value.to_ne_bytes()),
    )
}

fn filled_encoded(
    shape: &[usize],
    descriptor: &Dtype,
    target: Option<crate::DeviceInstance>,
) -> Result<Tensor, TensorError> {
    filled(
        default_runtime()?,
        (shape, descriptor),
        (target, descriptor.zero_encoding()),
    )
}

fn filled(
    runtime: Runtime,
    (shape, descriptor): (&[usize], &Dtype),
    (target, encoding): (Option<crate::DeviceInstance>, &[u8]),
) -> Result<Tensor, TensorError> {
    let dtype = installed_dtype(&runtime, descriptor)?;
    let layout = Layout::from_shape(shape, descriptor.element_stride())?;
    let device = fill_device(&runtime, descriptor, target)?;

    if device.identity() != CPU_DEVICE {
        let backend = runtime
            .catalog()
            .device_backend(device)
            .expect("validated native fill backend");
        let bytes = layout.checkout_bytes(descriptor.width());
        let allocation = runtime.retry_storage(|| {
            runtime.pool().checkout_device(
                &AllocationRequest {
                    bytes,
                    alignment: crate::memory::payload_alignment(bytes, descriptor.alignment()),
                    device,
                    kind: crate::runtime::MemoryKind::for_device(device),
                },
                backend,
            )
        })?;
        let lease = allocation.into_lease();

        if bytes != 0 {
            let mut handle = lease.device_handle();
            let _admission = runtime.admit_submission()?;

            // SAFETY: the dense dtype is accepted, destination is unpublished
            // and exclusive, bytes covers exactly its validated logical span,
            // and lease/encoding survive terminal completion.
            let outcome = unsafe { backend.fill(&mut handle, encoding, bytes) }?;
            if let crate::kernel::KernelOutcome::Submitted(submission) = outcome {
                submission.wait()?;
            }
        }

        return Ok(Tensor::from_value(crate::execution::Value::ready(
            ReadyValue {
                runtime,
                dtype,
                layout,
                device,
                lease,
            },
        )));
    }

    let mut allocation = checkout(&runtime, &layout, descriptor)?;
    #[cfg(test)]
    tests::policy::record_host_fill();

    if descriptor == &F32_DTYPE {
        write_repeat(
            &mut allocation,
            &layout,
            f32::from_ne_bytes(encoding.try_into().expect("F32 encoding")),
        );
    } else {
        write_encoding(&mut allocation, &layout, encoding);
    }

    Ok(Tensor::from_value(crate::execution::Value::ready(
        ReadyValue {
            runtime,
            dtype,
            layout,
            device,
            lease: allocation.into_lease(),
        },
    )))
}

fn write_iter<T: Element>(
    allocation: &mut Allocation,
    layout: &Layout,
    values: &mut impl Iterator<Item = T>,
) -> Result<(), TensorError> {
    let numel = layout.numel();
    let stride = layout.element_stride();

    if numel == 0 {
        if values.next().is_some() {
            return Err(count_mismatch());
        }
        return Ok(());
    }

    let ptr = allocation.as_mut_ptr();
    for index in 0..numel {
        let Some(value) = values.next() else {
            return Err(count_mismatch());
        };

        if T::descriptor().caps().boolean {
            // SAFETY: Boolean elements are a one-byte wrapper; constructors
            // reject any encoding other than 0/1 at this boundary.
            let byte = unsafe { *(&value as *const T).cast::<u8>() };
            if byte > 1 {
                return Err(TensorError::new(
                    ErrorKind::Dtype,
                    "boolean elements must be bytes 0 or 1",
                ));
            }
        }

        // SAFETY: unique nonempty allocation bound to this packed layout;
        // `Element` matches the checkout descriptor; `index * stride` is an
        // in-span element start. Drop of `allocation` releases partial writes.
        unsafe {
            ptr.add(index * stride).cast::<T>().write(value);
        }
    }

    if values.next().is_some() {
        return Err(count_mismatch());
    }

    Ok(())
}

fn write_repeat<T: Element>(allocation: &mut Allocation, layout: &Layout, value: T) {
    let numel = layout.numel();
    if numel == 0 {
        return;
    }

    let stride = layout.element_stride();
    let ptr = allocation.as_mut_ptr();

    for index in 0..numel {
        // SAFETY: unique nonempty allocation bound to this packed layout;
        // `Element` matches the checkout descriptor.
        unsafe {
            ptr.add(index * stride).cast::<T>().write(value);
        }
    }
}

fn write_encoding(allocation: &mut Allocation, layout: &Layout, encoding: &[u8]) {
    let numel = layout.numel();
    if numel == 0 {
        return;
    }

    let stride = layout.element_stride();
    let ptr = allocation.as_mut_ptr();

    for index in 0..numel {
        // SAFETY: unique nonempty allocation; `encoding.len()` is the dtype
        // width and does not exceed the packed element stride.
        unsafe {
            ptr.add(index * stride)
                .copy_from_nonoverlapping(encoding.as_ptr(), encoding.len());
        }
    }
}

fn count_mismatch() -> TensorError {
    TensorError::new(ErrorKind::Shape, "element count does not match shape")
}

#[cfg(test)]
mod tests;
