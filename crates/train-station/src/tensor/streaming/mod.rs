//! Typed streaming access without a whole-tensor staging allocation.
use std::iter::FusedIterator;
use std::marker::PhantomData;
use std::mem::{align_of, size_of};

use crate::dtype::{CatalogDtypeId, Element};
use crate::error::{ErrorKind, TensorError};
use crate::execution::ReadyValue;
use crate::layout::{Layout, LogicalCursor};
use crate::memory::{Allocation, StorageLease};
use crate::runtime::Runtime;

use crate::tensor::{Tensor, construct};

/// Copied native elements in logical row-major order, retaining completed host storage.
/// The borrowed layout prevents rebinding the source while this iterator exists.
/// Counting reads no values; `nth` and `last` read only the selected value.
/// Skips take constant time for compact layouts and time proportional to rank otherwise.
pub struct LogicalElements<'a, T: Element> {
    lease: StorageLease,
    layout: &'a Layout,
    cursor: LogicalCursor,
    remaining: usize,
    marker: PhantomData<T>,
}

impl Tensor {
    /// Observes completed native host values without gathering a full vector.
    ///
    /// Returns an error for dtype mismatch, non-native or device storage, or failed realization.
    pub fn logical_elements<T: Element>(&self) -> Result<LogicalElements<'_, T>, TensorError> {
        let (lease, layout) = self.realize_native::<T>()?;
        Ok(LogicalElements {
            lease,
            layout,
            cursor: if layout.numel() == 0 {
                LogicalCursor::EMPTY
            } else {
                LogicalCursor::at(layout, 0)
            },
            remaining: layout.numel(),
            marker: PhantomData,
        })
    }
}

impl<T: Element> Iterator for LogicalElements<'_, T> {
    type Item = T;

    #[inline]
    fn next(&mut self) -> Option<T> {
        if self.remaining == 0 {
            return None;
        }

        // SAFETY: native observation validated T and completed host storage; the
        // checked layout cursor visits only initialized, aligned element starts.
        let value = unsafe {
            self.lease
                .as_ptr()
                .add(self.cursor.offset())
                .cast::<T>()
                .read()
        };
        #[cfg(test)]
        tests::record(1, 0, 0);

        self.remaining -= 1;
        if self.remaining != 0 {
            self.cursor.advance(self.layout);
            #[cfg(test)]
            tests::record(0, 1, 0);
        }

        Some(value)
    }

    #[inline]
    fn size_hint(&self) -> (usize, Option<usize>) {
        (self.remaining, Some(self.remaining))
    }

    #[inline]
    fn count(self) -> usize {
        self.remaining
    }

    #[inline]
    fn last(mut self) -> Option<T> {
        self.nth(self.remaining.saturating_sub(1))
    }

    #[inline]
    fn nth(&mut self, skip: usize) -> Option<T> {
        if skip >= self.remaining {
            self.remaining = 0;
            return None;
        }
        if skip != 0 {
            self.cursor.seek(self.layout, self.cursor.index() + skip);
            self.remaining -= skip;
            #[cfg(test)]
            tests::record(0, 0, 1);
        }
        self.next()
    }
}

impl<T: Element> ExactSizeIterator for LogicalElements<'_, T> {}
impl<T: Element> FusedIterator for LogicalElements<'_, T> {}

/// Unpublished pooled CPU storage filled with typed chunks before one atomic publication.
/// Finishing uploads the supplied values when the owning runtime's default device is non-CPU.
/// Dropping or unwinding releases partial storage without exposing a Tensor.
pub struct TensorBuilder<T: Element> {
    runtime: Runtime,
    dtype: CatalogDtypeId,
    layout: Layout,
    allocation: Allocation,
    written: usize,
    marker: PhantomData<T>,
}

impl<T: Element> TensorBuilder<T> {
    /// Checks the installed native dtype, shape, CPU support and allocation budget.
    pub fn try_new(runtime: &Runtime, shape: &[usize]) -> Result<Self, TensorError> {
        let descriptor = T::descriptor();
        let dtype = construct::installed_dtype(runtime, descriptor)?;

        if !descriptor.caps().host_native
            || descriptor.width() != size_of::<T>()
            || descriptor.alignment() != align_of::<T>()
            || descriptor.element_stride() != size_of::<T>()
        {
            return Err(TensorError::new(
                ErrorKind::Dtype,
                "builder requires an exact native host element representation",
            ));
        }

        let layout = Layout::from_shape(shape, descriptor.element_stride())?;
        let allocation = construct::checkout(runtime, &layout, descriptor)?;

        Ok(Self {
            runtime: runtime.clone(),
            dtype,
            layout,
            allocation,
            written: 0,
            marker: PhantomData,
        })
    }

    /// Copies a chunk after checking capacity and canonical Boolean values.
    /// An error leaves the previously accepted prefix intact.
    pub fn extend(&mut self, values: &[T]) -> Result<(), TensorError> {
        if values.len() > self.layout.numel() - self.written {
            return Err(TensorError::new(
                ErrorKind::Shape,
                "too many elements for builder shape",
            ));
        }
        if T::descriptor().caps().boolean {
            for value in values {
                // SAFETY: Boolean Element's existing typed construction contract
                // uses its initialized first byte and admits only 0/1.
                if unsafe { *std::ptr::from_ref(value).cast::<u8>() } > 1 {
                    return Err(TensorError::new(
                        ErrorKind::Dtype,
                        "boolean elements must be bytes 0 or 1",
                    ));
                }
            }
        }

        if !values.is_empty() {
            // SAFETY: unpublished exclusive allocation, checked remaining count,
            // exact native stride/alignment; typed copy preserves padding state.
            unsafe {
                self.allocation
                    .as_mut_ptr()
                    .cast::<T>()
                    .add(self.written)
                    .copy_from_nonoverlapping(values.as_ptr(), values.len());
            }
            self.written += values.len();
        }

        Ok(())
    }

    /// Publishes a fresh contiguous untracked tensor only at the exact count.
    /// Uploads to the owning runtime's non-CPU default device; upload failure returns
    /// before publication. CPU packing and device staging share the runtime's pool budget.
    pub fn finish(self) -> Result<Tensor, TensorError> {
        if self.written != self.layout.numel() {
            return Err(TensorError::new(
                ErrorKind::Shape,
                "builder element count does not match shape",
            ));
        }
        construct::from_host_values(ReadyValue {
            runtime: self.runtime,
            dtype: self.dtype,
            layout: self.layout,
            device: self.allocation.device(),
            lease: self.allocation.into_lease(),
        })
    }
}

#[cfg(test)]
mod tests;
