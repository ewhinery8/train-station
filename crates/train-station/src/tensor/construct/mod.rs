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
    /// Rank-0 tensor containing `value`.
    /// Uploads the supplied value when the runtime's default device is non-CPU.
    ///
    /// # Errors
    ///
    /// Returns [`ErrorKind::Dtype`] or [`ErrorKind::Device`] if `T` is not
    /// installed on the default runtime, [`ErrorKind::Allocation`] if
    /// checkout fails.
    pub fn scalar<T: Element>(value: T) -> Result<Self, TensorError> {
        Self::from_iter([value], &[])
    }

    /// Rank-1 tensor copied from `values`, shape `[values.len()]`.
    /// Uploads the supplied values when the runtime's default device is non-CPU.
    ///
    /// # Errors
    ///
    /// Same catalog, layout, and allocation failures as [`Self::from_iter`].
    pub fn from_slice<T: Element>(values: &[T]) -> Result<Self, TensorError> {
        Self::from_iter(values.iter().copied(), &[values.len()])
    }

    /// Rank-1 Boolean tensor. Each Rust `bool` is encoded as byte `0` or `1`.
    /// Uploads the supplied values when the runtime's default device is non-CPU.
    ///
    /// # Errors
    ///
    /// Same catalog, layout, and allocation failures as [`Self::from_iter`].
    pub fn from_bool_slice(values: &[bool]) -> Result<Self, TensorError> {
        Self::from_iter(values.iter().copied().map(Bool::from_bool), &[values.len()])
    }

    /// Contiguous tensor filled from `values` with logical `shape`.
    /// Packs the supplied values on the CPU, then uploads them when the runtime's
    /// default device is non-CPU. Upload failure returns before publishing a tensor.
    ///
    /// # Errors
    ///
    /// [`ErrorKind::Shape`] if the iterator length differs from `shape`'s
    /// numel. Also dtype, device, layout, and allocation failures.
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

    /// F32 tensor filled with typed numeric zero.
    /// Requires native fill support on a non-CPU default device; never uploads a host fill.
    ///
    /// # Errors
    ///
    /// Layout, catalog, device, or allocation failure.
    pub fn zeros(shape: &[usize]) -> Result<Self, TensorError> {
        filled_encoded(shape, &F32_DTYPE, None)
    }

    /// Zeros of an installed dtype descriptor that need not be `'static` (adjoints of a
    /// tensor whose dtype was read from its catalog).
    pub(crate) fn zeros_for(shape: &[usize], dtype: &Dtype) -> Result<Self, TensorError> {
        filled_encoded(shape, dtype, None)
    }

    /// Tensor of `options.dtype` filled with that dtype's typed numeric zero.
    /// Requires native fill support on the selected non-CPU device, including empty shapes.
    ///
    /// # Errors
    ///
    /// [`ErrorKind::Dtype`] if the dtype is not installed in the default
    /// runtime catalog, or layout, device, or allocation failure.
    pub fn zeros_with(shape: &[usize], options: TensorOptions) -> Result<Self, TensorError> {
        filled_encoded(shape, options.dtype, options.device)
    }

    /// F32 tensor filled with `1.0`.
    /// Requires native fill support on a non-CPU default device; never uploads a host fill.
    ///
    /// # Errors
    ///
    /// Layout, catalog, device, or allocation failure.
    pub fn ones(shape: &[usize]) -> Result<Self, TensorError> {
        filled_f32(shape, 1.0)
    }

    /// Ones in the requested dtype and placement.
    /// Uses the same native fill requirement as [`Self::full_with`].
    ///
    /// # Errors
    ///
    /// Dtype, layout, device, or allocation failure.
    pub fn ones_with(shape: &[usize], options: TensorOptions) -> Result<Self, TensorError> {
        Self::full_with(shape, 1i32, options)
    }

    /// Repeats a scalar converted once to the requested dtype. The result is detached.
    /// A non-CPU target must support native fill for the exact dtype, even for an empty
    /// shape; otherwise returns [`ErrorKind::Device`] without filling or uploading on the host.
    ///
    /// # Errors
    ///
    /// Dtype or scalar overflow, layout, device, or allocation failure.
    pub fn full_with(
        shape: &[usize],
        value: impl Into<crate::FillScalar>,
        options: TensorOptions,
    ) -> Result<Self, TensorError> {
        let encoding = value.into().encode(options.dtype)?;
        filled(
            default_runtime()?,
            (shape, options.dtype),
            (options.device, &encoding[..options.dtype.width()]),
        )
    }

    /// F32 tensor filled with `value`.
    /// Requires native fill support on a non-CPU default device; never uploads a host fill.
    ///
    /// # Errors
    ///
    /// Layout, catalog, device, or allocation failure.
    pub fn full(shape: &[usize], value: f32) -> Result<Self, TensorError> {
        filled_f32(shape, value)
    }

    /// Detached zeros with this tensor's shape, dtype, device and owning runtime.
    /// The output is contiguous, including for a noncontiguous source.
    /// Returns [`ErrorKind::Device`] when a non-CPU source device lacks native dtype fill.
    ///
    /// # Errors
    ///
    /// Layout, device, or allocation failure. Does not realize the source.
    pub fn zeros_like(&self) -> Result<Self, TensorError> {
        filled(
            self.value().runtime().clone(),
            (self.shape(), self.dtype()),
            (Some(*self.device()), self.dtype().zero_encoding()),
        )
    }

    /// Detached contiguous ones with this tensor's shape, dtype and device.
    ///
    /// # Errors
    ///
    /// Same as [`Self::full_like`].
    pub fn ones_like(&self) -> Result<Self, TensorError> {
        self.full_like(1i32)
    }

    /// Detached contiguous fill with this tensor's shape, dtype and device.
    /// Converts the scalar once and allocates in the source's owning runtime.
    /// Returns [`ErrorKind::Device`] when a non-CPU source device lacks native dtype fill.
    ///
    /// # Errors
    ///
    /// Dtype or scalar overflow, layout, device, or allocation failure.
    /// Does not realize the source.
    pub fn full_like(&self, value: impl Into<crate::FillScalar>) -> Result<Self, TensorError> {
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
                    kind: crate::MemoryKind::for_device(device),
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
            if let crate::KernelOutcome::Submitted(submission) = outcome {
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
