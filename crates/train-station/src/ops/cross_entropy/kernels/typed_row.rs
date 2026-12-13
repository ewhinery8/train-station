//! Bound live class rows: resolve outer coordinates once, then widen signed-stride loads.

use std::marker::PhantomData;

use crate::ops::{shared::axis_rows::row_origin, shared::simd::Isa};
use crate::tensor::Layout;

use super::typed_float::Storage;

#[derive(Clone, Copy, Debug)]
pub(in crate::ops::cross_entropy) struct Rows<'a, S> {
    pointer: *const u8,
    layout: &'a Layout,
    storage: PhantomData<S>,
}
// SAFETY: the realized immutable input lease outlives joined row work.
unsafe impl<S: Storage> Send for Rows<'_, S> {}
// SAFETY: every worker only reads initialized elements of the bound storage dtype.
unsafe impl<S: Storage> Sync for Rows<'_, S> {}
impl<'a, S: Storage> Rows<'a, S> {
    #[inline]
    pub(in crate::ops::cross_entropy) const fn new(pointer: *const u8, layout: &'a Layout) -> Self {
        Self {
            pointer,
            layout,
            storage: PhantomData,
        }
    }

    #[inline]
    pub(in crate::ops::cross_entropy) fn row(self, row: usize) -> Row<S> {
        let axis = usize::from(self.layout.rank() > 1);
        let origin = row_origin(
            self.layout.shape(),
            self.layout.byte_strides(),
            self.layout.byte_offset(),
            axis,
            row,
        );

        Row {
            pointer: self.pointer.wrapping_add(origin),
            stride: self.layout.byte_strides()[axis],
            storage: PhantomData,
        }
    }
}

#[derive(Clone, Copy, Debug)]
pub(in crate::ops::cross_entropy) struct Row<S> {
    pointer: *const u8,
    stride: isize,
    storage: PhantomData<S>,
}
impl<S: Storage> Row<S> {
    #[inline]
    pub(in crate::ops::cross_entropy) fn statistics(
        self,
        count: usize,
        isa: Option<Isa>,
    ) -> Option<(S::Float, S::Float)> {
        if isa.is_none() || self.stride != size_of::<S>() as isize {
            return None;
        }
        // SAFETY: row binding proves the initialized packed span; the kernel gates the ISA.
        Some(unsafe { S::statistics(self.pointer.cast(), count, isa) })
    }

    /// The row's first element when its classes are unit-stride.
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    #[inline]
    pub(in crate::ops::cross_entropy) fn packed(self) -> Option<*const S> {
        (self.stride == size_of::<S>() as isize).then_some(self.pointer.cast())
    }

    #[inline]
    pub(in crate::ops::cross_entropy) fn get(self, class: usize) -> S::Float {
        // SAFETY: the class belongs to this initialized row; strides come from its live layout.
        unsafe {
            self.pointer
                .wrapping_offset(self.stride.wrapping_mul(class as isize))
                .cast::<S>()
                .read_unaligned()
        }
        .widen()
    }
}
