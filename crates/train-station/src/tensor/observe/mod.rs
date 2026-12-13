//! Host observation of a tensor: `item`, `to_vec`, `host_read` and native-copy helpers.

use std::marker::PhantomData;
use std::mem::{align_of, size_of};
use std::ptr;
use std::slice;

use crate::dtype::Element;
use crate::error::{ErrorKind, TensorError};
use crate::execution::Value;
use crate::layout::{Layout, visit_logical_offsets};
use crate::memory::StorageLease;
use crate::runtime::MemoryDomain;
use crate::tensor::Tensor;

/// Immutable borrow of a completed, contiguous host tensor as `[T]`, from
/// [`Tensor::host_read`].
///
/// Holds the storage alive for as long as it exists; read it with [`Self::as_slice`].
pub struct HostRead<T: Element> {
    lease: StorageLease,
    offset: usize,
    length: usize,
    _marker: PhantomData<T>,
}

impl Tensor {
    /// Reads the sole element (`torch.Tensor.item`), realizing pending work and copying device data
    /// to the host.
    ///
    /// Any shape with exactly one element is accepted. `T` must match the dtype exactly, as
    /// with [`Self::to_vec`]. Reading does not record a gradient operation.
    ///
    /// # Errors
    ///
    /// [`ErrorKind::Shape`] unless there is exactly one element, then the same dtype,
    /// representation, device and realization errors as [`Self::to_vec`].
    ///
    /// # Examples
    ///
    /// ```
    /// # use train_station::{Tensor, TensorError};
    /// let loss = Tensor::scalar(2.5f32)?;
    /// assert_eq!(loss.item::<f32>()?, 2.5);
    /// # Ok::<(), TensorError>(())
    /// ```
    pub fn item<T: Element>(&self) -> Result<T, TensorError> {
        if self.numel() != 1 {
            return Err(TensorError::new(
                ErrorKind::Shape,
                "item requires a tensor with exactly one element",
            ));
        }
        if self.device().memory_domain() != MemoryDomain::Host {
            self.validate_native::<T>()?;
            let cpu = self.value().runtime().cpu_device().ok_or_else(|| {
                TensorError::new(ErrorKind::Device, "no CPU observation device registered")
            })?;
            return self.to_device(cpu)?.item::<T>();
        }

        let (lease, layout) = self.realize_native::<T>()?;

        // SAFETY: native observation validated T and completed host storage.
        // The one-element layout's byte offset is its sole initialized, aligned
        // element start, including singleton dimensions and offset views.
        Ok(unsafe { lease.as_ptr().add(layout.byte_offset()).cast::<T>().read() })
    }

    /// Copies the elements in row-major order into a `Vec<T>`.
    ///
    /// `T` must match the dtype exactly. Boolean tensors are observed with `T =`
    /// [`Bool`](crate::Bool). Noncontiguous layouts are gathered through their strides,
    /// unlike [`Self::host_read`], which requires a contiguous layout.
    ///
    /// The vector is caller-owned memory outside the runtime's pool budget. Use
    /// [`Self::logical_elements`] to stream the values without allocating a whole vector.
    ///
    /// # Errors
    ///
    /// [`ErrorKind::Dtype`] if `T` does not match the dtype or the dtype has no native host
    /// representation, [`ErrorKind::Layout`] if the encoding cannot be copied as native `T`,
    /// [`ErrorKind::Allocation`] if the vector cannot be allocated, and realization failures.
    pub fn to_vec<T: Element>(&self) -> Result<Vec<T>, TensorError> {
        if self.device().memory_domain() != MemoryDomain::Host {
            self.validate_native::<T>()?;
            let cpu = self.value().runtime().cpu_device().ok_or_else(|| {
                TensorError::new(ErrorKind::Device, "no CPU observation device registered")
            })?;
            let host = self.to_device(cpu)?;
            let lease = Value::realize(host.value())?;
            return native_values(&lease, host.layout());
        }

        let (lease, layout) = self.realize_native::<T>()?;
        native_values(&lease, layout)
    }

    /// Borrows the completed host storage as `[T]` without copying.
    ///
    /// # Errors
    ///
    /// [`ErrorKind::Layout`] if the layout is not contiguous or the encoding cannot be
    /// borrowed as native `T`, [`ErrorKind::Dtype`] if `T` does not match the dtype,
    /// [`ErrorKind::Device`] if the storage is not host memory, and realization failures.
    pub fn host_read<T: Element>(&self) -> Result<HostRead<T>, TensorError> {
        if !self.layout().is_contiguous() {
            return Err(TensorError::new(
                ErrorKind::Layout,
                "host observation requires a contiguous layout",
            ));
        }

        let (lease, layout) = self.realize_native::<T>()?;
        let (lease, offset, length) = native_contiguous::<T>(lease, layout)?;

        Ok(HostRead {
            lease,
            offset,
            length,
            _marker: PhantomData,
        })
    }

    fn validate_native<T: Element>(&self) -> Result<(), TensorError> {
        let dtype = self.dtype();
        let requested = T::descriptor();
        if dtype != requested {
            return Err(TensorError::new(
                ErrorKind::Dtype,
                format!(
                    "tensor is {}, requested {}; read it with the matching element type or cast() it first",
                    dtype.name(),
                    requested.name()
                ),
            ));
        }
        if !dtype.caps().host_native {
            return Err(TensorError::new(
                ErrorKind::Dtype,
                "host observation requires a native host representation",
            ));
        }
        if size_of::<T>() != dtype.width()
            || align_of::<T>() != dtype.alignment()
            || self.layout().element_stride() != size_of::<T>()
        {
            return Err(TensorError::new(
                ErrorKind::Layout,
                "encoding cannot be borrowed as a native slice of T",
            ));
        }

        Ok(())
    }

    pub(super) fn realize_native<T: Element>(
        &self,
    ) -> Result<(StorageLease, &Layout), TensorError> {
        self.validate_native::<T>()?;
        if self.device().memory_domain() != MemoryDomain::Host {
            return Err(TensorError::new(
                ErrorKind::Device,
                "host observation requires host memory",
            ));
        }

        let lease = Value::realize(self.value())?;
        Ok((lease, self.layout()))
    }
}

impl<T: Element> HostRead<T> {
    #[inline]
    /// Borrows the contiguous initialized values kept alive by this read lease.
    pub fn as_slice(&self) -> &[T] {
        if self.length == 0 {
            return &[];
        }

        // SAFETY: `host_read` proved a contiguous native initialized range of
        // `length` `T` values at `offset` inside `lease`, correctly aligned.
        unsafe {
            slice::from_raw_parts(
                self.lease.as_ptr().add(self.offset).cast::<T>(),
                self.length,
            )
        }
    }
}

impl<T: Element> AsRef<[T]> for HostRead<T> {
    #[inline]
    fn as_ref(&self) -> &[T] {
        self.as_slice()
    }
}

#[inline]
fn native_values<T: Element>(lease: &StorageLease, layout: &Layout) -> Result<Vec<T>, TensorError> {
    let length = layout.numel();
    if length == 0 {
        return Ok(Vec::new());
    }
    if layout.is_contiguous() {
        return packed_to_vec(lease, layout.byte_offset(), length);
    }

    gather_to_vec(lease, layout)
}

fn packed_to_vec<T: Element>(
    lease: &StorageLease,
    offset: usize,
    length: usize,
) -> Result<Vec<T>, TensorError> {
    let mut values = Vec::new();
    values
        .try_reserve_exact(length)
        .map_err(|_| TensorError::allocation("host observation result allocation failed"))?;

    // SAFETY: `realize_native` proved packed native `T` values; `offset` is the
    // contiguous start and `length` is numel. Reservation proved capacity for
    // every destination element before any copy.
    unsafe {
        let src = lease.as_ptr().add(offset).cast::<T>();
        ptr::copy_nonoverlapping(src, values.as_mut_ptr(), length);
        values.set_len(length);
    }
    Ok(values)
}

fn gather_to_vec<T: Element>(lease: &StorageLease, layout: &Layout) -> Result<Vec<T>, TensorError> {
    let length = layout.numel();
    let mut values = Vec::new();
    values
        .try_reserve_exact(length)
        .map_err(|_| TensorError::allocation("host observation result allocation failed"))?;

    let dest: *mut T = values.as_mut_ptr();
    let mut index = 0usize;

    visit_logical_offsets(layout, |offset| {
        // SAFETY: view construction preserves valid native scalar starts; `T`
        // matches the dtype width and alignment checked in `realize_native`.
        // Reservation covers every destination visited in logical order.
        unsafe {
            dest.add(index)
                .write(lease.as_ptr().add(offset).cast::<T>().read());
        }
        index += 1;
    });

    debug_assert_eq!(index, length);
    // SAFETY: `index` writes initialized `length` values.
    unsafe {
        values.set_len(length);
    }

    Ok(values)
}

fn native_contiguous<T: Element>(
    lease: StorageLease,
    layout: &Layout,
) -> Result<(StorageLease, usize, usize), TensorError> {
    let length = layout.numel();
    let offset = layout.byte_offset();
    if length == 0 {
        return Ok((lease, 0, 0));
    }

    let ptr = lease.as_ptr();
    // SAFETY: nonempty host allocation; `add` stays inside the proven span.
    let element = unsafe { ptr.add(offset) };

    if !element.cast::<T>().is_aligned() {
        return Err(TensorError::new(
            ErrorKind::Layout,
            "storage is not aligned for native T",
        ));
    }

    Ok((lease, offset, length))
}

#[cfg(test)]
mod tests;
