//! Live class rows; packed rows reuse the softmax family's canonical SIMD tree.

use crate::Layout;
use crate::ops::shared::axis_rows::row_origin;
use crate::ops::shared::canonical::maxsum::{MaxSum, canonical_max_sum, packed_max_sum};
use crate::ops::shared::simd::Isa;

#[inline]
pub(super) fn packed_isa(layout: &Layout, isa: Option<Isa>) -> Option<Isa> {
    isa.filter(|_| layout.byte_strides()[usize::from(layout.rank() > 1)] == 4)
}

#[derive(Clone, Copy, Debug)]
pub(super) struct ClassRows<'a> {
    pointer: *const u8,
    layout: &'a Layout,
    axis: usize,
}

// SAFETY: the realized immutable input lease outlives the joined row work.
unsafe impl Send for ClassRows<'_> {}
// SAFETY: all rows only read initialized elements of the validated F32 layout.
unsafe impl Sync for ClassRows<'_> {}

impl<'a> ClassRows<'a> {
    #[inline]
    pub(super) fn new(pointer: *const u8, layout: &'a Layout) -> Self {
        Self {
            pointer,
            layout,
            axis: usize::from(layout.rank() > 1),
        }
    }

    #[inline]
    pub(super) fn row(self, row: usize) -> ClassRow {
        let origin = row_origin(
            self.layout.shape(),
            self.layout.byte_strides(),
            self.layout.byte_offset(),
            self.axis,
            row,
        );
        ClassRow {
            // Empty layouts can carry an offset outside the allocation; no class is read.
            pointer: self.pointer.wrapping_add(origin),
            stride: self.layout.byte_strides()[self.axis],
            count: self.layout.shape()[self.axis],
        }
    }
}

#[derive(Clone, Copy, Debug)]
pub(super) struct ClassRow {
    pointer: *const u8,
    stride: isize,
    count: usize,
}

impl ClassRow {
    #[inline]
    pub(super) fn get(self, class: usize) -> f32 {
        // SAFETY: the class is in this initialized row; signed strides come from its layout.
        unsafe {
            self.pointer
                .wrapping_offset(self.stride.wrapping_mul(class as isize))
                .cast::<f32>()
                .read_unaligned()
        }
    }

    pub(super) fn normalizer(self, isa: Option<Isa>) -> MaxSum {
        if isa.is_some() {
            // SAFETY: packed_isa proves unit class stride and supports gates the host ISA;
            // the row retains the initialized input span without materializing logits.
            unsafe { packed_max_sum(self.pointer.cast(), self.count, isa) }
        } else {
            canonical_max_sum(self.count, |class| self.get(class))
        }
    }
}
