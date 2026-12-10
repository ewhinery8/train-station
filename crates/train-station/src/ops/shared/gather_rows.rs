//! The gather copy: `output[f] = table[position f with axis `dim` replaced by index[f]]`.
//!
//! `gather` and the strided `index_select` run the same walk. Index values are
//! read as I64 from their layout, never through F32, and checked against the
//! axis extent in the same pass (`0..bound`, no negative wrap).

use super::INLINE_RANK;
use super::index_lines::{Channels, FirstFailure, Segments, index_error, out_of_range, read_index};
use super::small::Small;
use crate::error::TensorError;

/// Geometry of one gather over a nonempty index shape of rank at least 1.
///
/// `index` and `table` hold per-axis byte strides and the byte offset of the
/// first element. `table` addresses the indexed tensor; its stride along `dim`
/// is multiplied by the index value. The output is packed row-major over `shape`.
pub(crate) struct GatherRows<'a> {
    pub operation: &'static str,
    pub shape: &'a [usize],
    pub index: (&'a [isize], isize),
    pub table: (&'a [isize], isize),
    pub dim: usize,
    pub bound: usize,
    pub width: usize,
}

/// Base pointers of the three operands. Ranks share them and write disjoint output.
#[derive(Clone, Copy)]
pub(crate) struct RowPointers {
    pub index: *const u8,
    pub table: *const u8,
    pub output: *mut u8,
}

// SAFETY: the launch joins before the operands drop; ranks read the index and
// table and write disjoint output ranges.
unsafe impl Send for RowPointers {}
// SAFETY: as above.
unsafe impl Sync for RowPointers {}

impl GatherRows<'_> {
    /// Copies output positions `start..end` and records the first out-of-range index.
    ///
    /// # Safety
    ///
    /// `start..end` lies inside the nonempty output. The index strides address
    /// initialized I64 elements behind `pointers.index` for every position of
    /// `shape`. For every position and every index value in `0..bound` the
    /// table strides address `width` initialized bytes behind `pointers.table`.
    /// `pointers.output` is exclusively owned for `start..end` and aligned to
    /// `width`, which is 1, 2, 4, 8 or 16. The operands do not overlap.
    pub(crate) unsafe fn copy(&self, pointers: RowPointers, work: (usize, usize, &FirstFailure)) {
        // SAFETY: forwarded from the caller.
        unsafe {
            match self.width {
                1 => self.copy_elements::<u8>(pointers, work),
                2 => self.copy_elements::<u16>(pointers, work),
                4 => self.copy_elements::<u32>(pointers, work),
                8 => self.copy_elements::<u64>(pointers, work),
                16 => self.copy_elements::<u128>(pointers, work),
                _ => unreachable!("host element widths are 1, 2, 4, 8 and 16"),
            }
        }
    }

    /// # Safety
    /// As [`Self::copy`] for `size_of::<T>() == width`.
    unsafe fn copy_elements<T: Copy>(
        &self,
        pointers: RowPointers,
        work: (usize, usize, &FirstFailure),
    ) {
        let (start, end, first) = work;
        let mut table_strides = Small::<isize, INLINE_RANK>::filled(self.shape.len(), 0);
        table_strides.as_mut_slice().copy_from_slice(self.table.0);
        let dim_stride = std::mem::take(&mut table_strides.as_mut_slice()[self.dim]);

        let mut walk = Segments::<2>::at(
            Channels {
                shape: self.shape,
                strides: [self.index.0, table_strides.as_slice()],
                bases: [self.index.1, self.table.1],
            },
            start,
        );
        let [index_step, table_step] = walk.steps();
        let output = pointers.output.cast::<T>();
        let mut position = start;
        while position < end {
            if first.stops(position) {
                return;
            }

            let run = walk.next(end - position);
            let [mut index_at, mut table_at] = run.offsets;

            for step in 0..run.len {
                // SAFETY: the caller's contract covers every read below.
                let value = unsafe { read_index(pointers.index, index_at) };
                if out_of_range(value, self.bound) {
                    first.note(position + step);
                    return;
                }

                // SAFETY: `value` is in `0..bound`, so the table address is initialized.
                unsafe {
                    let source = pointers
                        .table
                        .offset(table_at + value as isize * dim_stride)
                        .cast::<T>();
                    output.add(position + step).write(source.read_unaligned());
                }

                index_at += index_step;
                table_at += table_step;
            }

            position += run.len;
        }
    }

    /// The error for the first failing output position found by [`Self::copy`].
    ///
    /// # Safety
    ///
    /// `position` is inside the output and `pointers.index` is as for [`Self::copy`].
    pub(crate) unsafe fn failure(&self, index: *const u8, position: usize) -> TensorError {
        let mut walk = Segments::<1>::at(
            Channels {
                shape: self.shape,
                strides: [self.index.0],
                bases: [self.index.1],
            },
            position,
        );
        let offset = walk.next(1).offsets[0];
        // SAFETY: the failing position addressed an initialized index.
        let value = unsafe { read_index(index, offset) };

        index_error(self.operation, value, (self.dim, self.bound))
    }
}
