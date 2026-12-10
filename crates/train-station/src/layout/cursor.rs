//! Logical row-major positions over a layout without a per-step division.

use crate::layout::Layout;
use crate::layout::axes::INLINE_RANK;

/// Odometer digits of a [`LogicalCursor`] over a strided layout.
///
/// A packed (compact row-major) layout needs none: its offset is linear in the index.
#[derive(Clone, Debug, Eq, PartialEq)]
enum Coordinates {
    Packed,
    Inline([usize; INLINE_RANK]),
    Heap(Box<[usize]>),
}

/// A logical row-major index and the byte offset it addresses in one layout.
///
/// The cursor never owns the layout: every move takes the same `&Layout` that built it.
/// Offset arithmetic wraps, as in `walk_offsets`: the layout's checked address span proves
/// that every reachable offset is in range, and signed strides make intermediate sums
/// leave `usize` range even then. A compact layout stores no digits and allocates nothing;
/// a strided layout of rank at most eight keeps them inline, deeper ranks in one boxed slice.
#[derive(Clone, Debug, Eq, PartialEq)]
pub(crate) struct LogicalCursor {
    index: usize,
    offset: usize,
    coordinates: Coordinates,
}

impl LogicalCursor {
    /// Placeholder for an iterator that yields nothing; it is never moved.
    pub(crate) const EMPTY: Self = Self {
        index: 0,
        offset: 0,
        coordinates: Coordinates::Packed,
    };

    /// Cursor at logical `index`, which must be less than `layout.numel()`.
    ///
    /// Like `seek`, pays one division per axis for a strided layout, none for a compact one.
    pub(crate) fn at(layout: &Layout, index: usize) -> Self {
        debug_assert!(index < layout.numel(), "cursor index is outside the layout");
        if layout.is_contiguous() {
            return Self {
                index,
                offset: layout
                    .byte_offset()
                    .wrapping_add(index.wrapping_mul(layout.element_stride())),
                coordinates: Coordinates::Packed,
            };
        }

        let rank = layout.rank();
        let shape = layout.shape();
        let strides = layout.byte_strides();
        let mut offset = layout.byte_offset();
        let mut remainder = index;
        let mut digits = [0usize; INLINE_RANK];
        let mut heap = Vec::new();
        let coordinates: &mut [usize] = if rank <= INLINE_RANK {
            &mut digits[..rank]
        } else {
            heap.resize(rank, 0);
            &mut heap
        };

        for axis in (0..rank).rev() {
            let digit = remainder % shape[axis];
            remainder /= shape[axis];
            coordinates[axis] = digit;
            offset = offset.wrapping_add_signed(strides[axis].wrapping_mul(digit as isize));
        }

        Self {
            index,
            offset,
            coordinates: if rank <= INLINE_RANK {
                Coordinates::Inline(digits)
            } else {
                Coordinates::Heap(heap.into_boxed_slice())
            },
        }
    }

    #[inline]
    pub(crate) const fn index(&self) -> usize {
        self.index
    }

    #[inline]
    pub(crate) const fn offset(&self) -> usize {
        self.offset
    }

    /// Moves within the same layout, reusing coordinate storage. `index` must be in range.
    #[inline]
    pub(crate) fn seek(&mut self, layout: &Layout, index: usize) {
        debug_assert!(index < layout.numel(), "cursor index is outside the layout");
        self.index = index;

        let digits = match &mut self.coordinates {
            Coordinates::Packed => {
                self.offset = layout
                    .byte_offset()
                    .wrapping_add(index.wrapping_mul(layout.element_stride()));
                return;
            }
            Coordinates::Inline(digits) => &mut digits[..layout.rank()],
            Coordinates::Heap(digits) => digits.as_mut(),
        };

        let shape = layout.shape();
        let strides = layout.byte_strides();
        let mut offset = layout.byte_offset();
        let mut remainder = index;

        for axis in (0..digits.len()).rev() {
            let digit = remainder % shape[axis];
            remainder /= shape[axis];
            digits[axis] = digit;
            offset = offset.wrapping_add_signed(strides[axis].wrapping_mul(digit as isize));
        }

        self.offset = offset;
    }

    /// Moves to `index + 1`, which must be less than `layout.numel()`.
    #[inline]
    pub(crate) fn advance(&mut self, layout: &Layout) {
        debug_assert!(self.index + 1 < layout.numel());
        self.index += 1;
        match &mut self.coordinates {
            Coordinates::Packed => {
                self.offset = self.offset.wrapping_add(layout.element_stride());
            }
            Coordinates::Inline(digits) => {
                self.offset = step_forward(layout, &mut digits[..layout.rank()], self.offset);
            }
            Coordinates::Heap(digits) => {
                self.offset = step_forward(layout, digits, self.offset);
            }
        }
    }

    /// Moves to `index - 1`, which requires `index > 0`.
    #[inline]
    pub(crate) fn retreat(&mut self, layout: &Layout) {
        debug_assert!(self.index > 0);
        self.index -= 1;
        match &mut self.coordinates {
            Coordinates::Packed => {
                self.offset = self.offset.wrapping_sub(layout.element_stride());
            }
            Coordinates::Inline(digits) => {
                self.offset = step_back(layout, &mut digits[..layout.rank()], self.offset);
            }
            Coordinates::Heap(digits) => {
                self.offset = step_back(layout, digits, self.offset);
            }
        }
    }
}

/// One odometer tick forward; the caller guarantees a next position exists.
#[inline]
fn step_forward(layout: &Layout, digits: &mut [usize], mut offset: usize) -> usize {
    let shape = layout.shape();
    let strides = layout.byte_strides();

    for axis in (0..digits.len()).rev() {
        if digits[axis] < shape[axis] - 1 {
            digits[axis] += 1;
            return offset.wrapping_add_signed(strides[axis]);
        }
        offset = offset.wrapping_sub((strides[axis] as usize).wrapping_mul(digits[axis]));
        digits[axis] = 0;
    }

    offset
}

/// One odometer tick backward: borrow from the next lower axis that is above zero.
#[inline]
fn step_back(layout: &Layout, digits: &mut [usize], mut offset: usize) -> usize {
    let shape = layout.shape();
    let strides = layout.byte_strides();

    for axis in (0..digits.len()).rev() {
        if digits[axis] > 0 {
            digits[axis] -= 1;
            return offset.wrapping_sub_signed(strides[axis]);
        }
        digits[axis] = shape[axis] - 1;
        offset = offset.wrapping_add((strides[axis] as usize).wrapping_mul(digits[axis]));
    }

    offset
}
