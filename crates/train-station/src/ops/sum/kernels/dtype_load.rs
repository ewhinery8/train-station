//! Bounded conversion tiles. A dtype request never creates a converted input tensor.

use std::mem::MaybeUninit;

use crate::dtype::{Element, NumericKind};
use crate::layout::Layout;
use crate::ops::shared::axis_rows::{along, row_origin};
use crate::ops::shared::reduction::Reduction;

const TILE: usize = 64;

#[derive(Clone, Copy)]
pub(in crate::ops::sum) enum Mapping<'a> {
    Reduction(&'a Reduction, usize),
    Axis {
        axis: usize,
        row: usize,
        extent: usize,
    },
}

impl Mapping<'_> {
    pub(in crate::ops::sum) fn extent(self) -> usize {
        match self {
            Self::Reduction(plan, _) => plan.reduced_extent(),
            Self::Axis { extent, .. } => extent,
        }
    }

    pub(in crate::ops::sum) fn offset(self, layout: &Layout, index: usize) -> usize {
        match self {
            Self::Reduction(plan, row) => plan.element_offset(layout, (row, index)),
            Self::Axis { axis, row, .. } => along(
                row_origin(
                    layout.shape(),
                    layout.byte_strides(),
                    layout.byte_offset(),
                    axis,
                    row,
                ),
                layout.byte_strides().get(axis).copied().unwrap_or(0),
                index,
            ),
        }
    }
}

pub(in crate::ops::sum) struct ConvertedRow<'a, S: Element> {
    source: *const u8,
    layout: &'a Layout,
    mapping: Mapping<'a>,
    packed: Option<usize>,
    convert: Option<unsafe fn(*const u8, *mut u8, usize) -> bool>,
    values: [MaybeUninit<S>; TILE],
    start: usize,
}

impl<'a, S: Element> ConvertedRow<'a, S> {
    pub(in crate::ops::sum) fn new(
        source: (*const u8, &'a Layout, NumericKind),
        mapping: Mapping<'a>,
    ) -> Self {
        let (source, layout, kind) = source;

        let packed = match mapping {
            Mapping::Reduction(plan, row)
                if plan.packed_suffix(layout) && mapping.extent() != 0 =>
            {
                Some(plan.element_offset(layout, (row, 0)))
            }
            Mapping::Axis { axis, .. }
                if layout.rank() == 0
                    || layout.byte_strides()[axis] == layout.element_stride() as isize =>
            {
                Some(mapping.offset(layout, 0))
            }
            _ => None,
        };

        let target =
            NumericKind::from_identity(S::descriptor().identity()).expect("built-in output");
        Self {
            source,
            layout,
            mapping,
            packed,
            convert: if kind == NumericKind::F64 && target == NumericKind::F32 {
                Some(narrow_block)
            } else {
                (kind != target).then(|| crate::ops::cast::promotion_block(kind, target))
            },
            values: [MaybeUninit::uninit(); TILE],
            start: usize::MAX,
        }
    }

    #[inline]
    pub(in crate::ops::sum) fn extent(&self) -> usize {
        self.mapping.extent()
    }

    #[inline(always)]
    pub(in crate::ops::sum) fn read(&mut self, index: usize) -> S {
        let start = index / TILE * TILE;
        if self.start != start {
            self.fill(start);
        }

        // SAFETY: fill initialized every logical slot in this tile, including index.
        unsafe { self.values[index - start].assume_init() }
    }

    fn fill(&mut self, start: usize) {
        let count = (self.extent() - start).min(TILE);
        let width = self.layout.element_stride();

        // At most 64 elements of the widest built-in dtype; padding is never read.
        let mut gathered = [MaybeUninit::<u128>::uninit(); TILE];
        let pointer = if let Some(base) = self.packed {
            self.source.wrapping_add(base + start * width)
        } else {
            let destination = gathered.as_mut_ptr().cast::<u8>();
            for index in 0..count {
                let offset = self.mapping.offset(self.layout, start + index);
                // SAFETY: mapping visits initialized elements; this slot owns width bytes.
                unsafe {
                    std::ptr::copy_nonoverlapping(
                        self.source.add(offset),
                        destination.add(index * width),
                        width,
                    );
                }
            }
            destination.cast_const()
        };

        let destination = self.values.as_mut_ptr().cast::<u8>();
        // SAFETY: both buffers cover count source/destination elements. The conversion
        // initializes all destinations; explicit dtype conversion uses truncation, not Exact.
        unsafe {
            if let Some(convert) = self.convert {
                convert(pointer, destination, count);
            } else {
                std::ptr::copy_nonoverlapping(pointer, destination, count * size_of::<S>());
            }
        }

        self.start = start;
    }
}

#[inline]
pub(in crate::ops::sum) fn store<S: Element>(pointer: *mut u8, offset: usize, value: S) {
    // SAFETY: the caller owns this logical slot in a validated exclusive output lease.
    unsafe { pointer.add(offset).cast::<S>().write_unaligned(value) };
}

/// # Safety
/// Source spans count initialized F64 values; destination spans count exclusive F32 slots.
unsafe fn narrow_block(source: *const u8, destination: *mut u8, count: usize) -> bool {
    for index in 0..count {
        // SAFETY: both unaligned element positions belong to the caller-proved spans.
        unsafe {
            let value = source.cast::<f64>().add(index).read_unaligned();
            let narrowed = if value.is_nan() {
                let bits = value.to_bits();
                let sign = ((bits >> 32) as u32) & 0x8000_0000;
                let payload = ((bits & 0x000F_FFFF_FFFF_FFFF) >> 29) as u32;
                f32::from_bits(sign | 0x7FC0_0000 | payload)
            } else {
                value as f32
            };

            destination
                .cast::<f32>()
                .add(index)
                .write_unaligned(narrowed);
        }
    }

    false
}
