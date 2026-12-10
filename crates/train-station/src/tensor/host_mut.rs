//! Guarded mutable host access.

use std::mem::{align_of, size_of};
use std::ptr;
use std::slice;

use crate::dtype::{BOOL_DTYPE, Element};
use crate::error::{ErrorKind, TensorError};
use crate::execution::{ReadyValue, Value};
use crate::memory::AllocationRequest;
use crate::runtime::MemoryDomain;

use crate::tensor::Tensor;

impl Tensor {
    /// Advanced no-grad mutable host access to initialized contiguous native elements.
    ///
    /// Realizes the value after gradient and host-native checks, propagating any
    /// producer failure. May then copy into unique storage, preserving the layout
    /// and source aliases.
    /// The body sees every current element; partial writes remain if it panics.
    /// Boolean writes normalize nonzero bytes to `1` on return and unwind,
    /// including through alternate native element bindings of the same identity.
    /// An unwind guard advances leaf generation even on panic, preserving its
    /// published gradient.
    ///
    /// # Errors
    ///
    /// Grad mode enabled, tracked nonleaf, stale leaf, realization failure, or
    /// host-native contiguous preconditions fail.
    pub fn host_write<T: Element, R>(
        &mut self,
        body: impl FnOnce(&mut [T]) -> R,
    ) -> Result<R, TensorError> {
        self.mutate_host(true, body)
    }

    /// Expert no-grad host write into already completed, exclusive storage.
    ///
    /// Never realizes the value or checks out an element buffer. Deferred,
    /// pending, uninitialized, failed or shared storage is refused without calling
    /// `body`. An already-failed value returns [`ErrorKind::Allocation`]; use
    /// [`Self::eval`] or [`Self::host_write`] to retrieve the producer's error.
    /// Boolean bytes are normalized as in [`Self::host_write`], also on unwind.
    ///
    /// # Errors
    ///
    /// Gradient and host-native preconditions are checked as in [`Self::host_write`]
    /// before returning [`ErrorKind::Allocation`] for storage that is not both
    /// completed and exclusive.
    pub fn try_write<T: Element, R>(
        &mut self,
        body: impl FnOnce(&mut [T]) -> R,
    ) -> Result<R, TensorError> {
        self.mutate_host(false, body)
    }

    fn mutate_host<T: Element, R>(
        &mut self,
        allow_allocate: bool,
        body: impl FnOnce(&mut [T]) -> R,
    ) -> Result<R, TensorError> {
        if crate::gradtrack::is_highball() {
            return Err(TensorError::new(
                ErrorKind::Gradient,
                "host write requires no_grad",
            ));
        }
        if matches!(self.track(), Some(crate::gradtrack::TrackRef::Node { .. })) {
            return Err(TensorError::new(
                ErrorKind::Gradient,
                "host write cannot mutate a tracked nonleaf",
            ));
        }

        crate::gradtrack::pilot(self)?;
        prepare_host_native::<T>(self)?;
        if allow_allocate {
            Value::realize(self.value())?;
        }

        // Cached copies are independent snapshots. Remove their weak source
        // identities before the uniqueness test, preserving no-allocation writes.
        self.value()
            .runtime()
            .packed_cache()
            .borrow_mut()
            .invalidate(self.value());

        if !storage_is_exclusive(self) {
            if !allow_allocate {
                return Err(TensorError::new(
                    ErrorKind::Allocation,
                    "try_write requires exclusive completed storage",
                ));
            }
            copy_to_exclusive::<T>(self)?;
        }

        let (ptr, length) = exclusive_element_ptr::<T>(self)?;
        let flag = crate::gradtrack::BlueFlag::arm(self);

        // SAFETY: exclusivity and host-native contiguous initialized `T` proven;
        // `BlueFlag` does not touch the element buffer; `body` cannot leak the slice.
        let elements = unsafe { slice::from_raw_parts_mut(ptr, length) };
        let result = if T::descriptor().identity() == BOOL_DTYPE.identity() {
            // This guard drops before `flag`, including when `body` unwinds.
            let write = BooleanWrite { elements };
            body(&mut *write.elements)
        } else {
            body(elements)
        };

        drop(flag);
        Ok(result)
    }
}

/// Exclusive Boolean elements, normalized before mutation is published.
/// Constructed only after native binding validation for `BOOL_DTYPE`'s identity.
struct BooleanWrite<'a, T: Element> {
    elements: &'a mut [T],
}

impl<T: Element> Drop for BooleanWrite<'_, T> {
    fn drop(&mut self) {
        // SAFETY: the validated Boolean binding has one initialized byte per T,
        // no padding, and admits 0/1. The callback's reborrow has ended; this
        // exclusive slice keeps the allocation live, including during unwind.
        let bytes = unsafe {
            slice::from_raw_parts_mut(self.elements.as_mut_ptr().cast::<u8>(), self.elements.len())
        };
        for byte in bytes {
            *byte = u8::from(*byte != 0);
        }
    }
}

fn prepare_host_native<T: Element>(tensor: &Tensor) -> Result<(), TensorError> {
    if tensor.device().memory_domain() != MemoryDomain::Host {
        return Err(TensorError::new(
            ErrorKind::Device,
            "host write requires host memory",
        ));
    }
    if !tensor.layout().is_contiguous() {
        return Err(TensorError::new(
            ErrorKind::Layout,
            "host write requires a contiguous layout",
        ));
    }

    let dtype = tensor.dtype();
    if dtype != T::descriptor() {
        return Err(TensorError::new(
            ErrorKind::Dtype,
            "element type does not match tensor dtype",
        ));
    }
    if !dtype.caps().host_native {
        return Err(TensorError::new(
            ErrorKind::Dtype,
            "host write requires a native host representation",
        ));
    }
    if size_of::<T>() != dtype.width()
        || align_of::<T>() != dtype.alignment()
        || tensor.layout().element_stride() != size_of::<T>()
    {
        return Err(TensorError::new(
            ErrorKind::Layout,
            "encoding cannot be borrowed as a native slice of T",
        ));
    }

    Ok(())
}

fn storage_is_exclusive(tensor: &mut Tensor) -> bool {
    Value::exclusive_allocation(tensor.value_mut()).is_some()
}

fn exclusive_element_ptr<T: Element>(tensor: &mut Tensor) -> Result<(*mut T, usize), TensorError> {
    let layout = tensor.layout();
    let length = layout.numel();
    let offset = layout.byte_offset();
    let allocation = Value::exclusive_allocation(tensor.value_mut()).ok_or_else(|| {
        TensorError::new(ErrorKind::Allocation, "host write lost exclusive storage")
    })?;

    if allocation.device().memory_domain() != MemoryDomain::Host {
        return Err(TensorError::new(
            ErrorKind::Device,
            "host write requires host memory",
        ));
    }
    if length == 0 {
        return Ok((std::ptr::NonNull::dangling().as_ptr(), 0));
    }

    // SAFETY: exclusive nonempty host allocation; offset is the contiguous start.
    let element = unsafe { allocation.as_mut_ptr().add(offset) };
    if !element.cast::<T>().is_aligned() {
        return Err(TensorError::new(
            ErrorKind::Layout,
            "storage is not aligned for native T",
        ));
    }

    Ok((element.cast::<T>(), length))
}

fn copy_to_exclusive<T: Element>(tensor: &mut Tensor) -> Result<(), TensorError> {
    let values = tensor.to_vec::<T>()?;
    let runtime = tensor.value().runtime().clone();
    let dtype = tensor.value().dtype();
    let layout = tensor.layout().clone();
    let device = *tensor.device();
    let descriptor = T::descriptor();

    let bytes = layout.checkout_bytes(descriptor.width());
    let mut allocation = runtime.retry_storage(|| {
        runtime.pool().checkout(&AllocationRequest {
            kind: crate::runtime::MemoryKind::Host,
            bytes,
            alignment: crate::memory::payload_alignment(bytes, descriptor.alignment()),
            device,
        })
    })?;

    allocation.bind_layout(&layout, descriptor.width())?;
    if !values.is_empty() {
        let ptr = allocation.as_mut_ptr();
        // SAFETY: `bind_layout` proved the nonempty contiguous range fits this
        // exclusive allocation. Copy all initialized native elements to the same
        // byte offset used by `exclusive_element_ptr`; the source Vec is disjoint.
        unsafe {
            ptr::copy_nonoverlapping(
                values.as_ptr().cast::<u8>(),
                ptr.add(layout.byte_offset()),
                values.len() * size_of::<T>(),
            );
        }
    }

    let lease = allocation.into_lease();
    match Value::install_exclusive_lease(tensor.value_mut(), lease) {
        Ok(()) => Ok(()),
        Err(lease) => {
            tensor.set_value(Value::ready(ReadyValue {
                runtime,
                dtype,
                layout,
                device,
                lease,
            }));
            Ok(())
        }
    }
}
