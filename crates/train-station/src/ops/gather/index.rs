//! Typed index loads shared with `index_select`; no index conversion buffer.

use crate::dtype::{DtypeIdentity, Element, I32_DTYPE, I64_DTYPE};
use crate::error::TensorError;
use crate::ops::shared::INLINE_RANK;
use crate::ops::shared::gather_rows::{GatherRows, RowPointers};
use crate::ops::shared::index_lines::{
    Channels, FirstFailure, Segments, index_error, out_of_range,
};
use crate::ops::shared::small::Small;

#[inline]
pub(in crate::ops) fn width(dtype: DtypeIdentity) -> Option<usize> {
    if dtype == I64_DTYPE.identity() {
        Some(8)
    } else if dtype == I32_DTYPE.identity() {
        Some(4)
    } else {
        None
    }
}

/// # Safety
/// `base.offset(offset)` addresses an initialized index of type `I`.
#[inline(always)]
pub(in crate::ops) unsafe fn read<I: Element + Into<i64>>(base: *const u8, offset: isize) -> i64 {
    // SAFETY: forwarded from the caller; views need not be naturally aligned.
    unsafe { base.offset(offset).cast::<I>().read_unaligned().into() }
}

/// # Safety
/// As `GatherRows::copy`, with initialized `I` indices instead of I64 indices.
pub(in crate::ops) unsafe fn copy<I: Element + Into<i64>>(
    rows: &GatherRows<'_>,
    pointers: RowPointers,
    work: (usize, usize, &FirstFailure),
) {
    if size_of::<I>() == 8 {
        // SAFETY: the I64 layout satisfies the original copy contract.
        return unsafe { rows.copy(pointers, work) };
    }

    // SAFETY: width is a built-in value width and the caller owns the output range.
    unsafe {
        match rows.width {
            1 => copy_elements::<I, u8>(rows, pointers, work),
            2 => copy_elements::<I, u16>(rows, pointers, work),
            4 => copy_elements::<I, u32>(rows, pointers, work),
            8 => copy_elements::<I, u64>(rows, pointers, work),
            16 => copy_elements::<I, u128>(rows, pointers, work),
            _ => unreachable!("built-in element width"),
        }
    }
}

/// # Safety
/// As `copy`, with `size_of::<T>() == rows.width`.
unsafe fn copy_elements<I: Element + Into<i64>, T: Copy>(
    rows: &GatherRows<'_>,
    pointers: RowPointers,
    work: (usize, usize, &FirstFailure),
) {
    let (mut position, end, first) = work;
    let mut strides = Small::<isize, INLINE_RANK>::filled(rows.shape.len(), 0);
    strides.as_mut_slice().copy_from_slice(rows.table.0);
    let axis_stride = std::mem::take(&mut strides.as_mut_slice()[rows.dim]);
    let mut walk = Segments::<2>::at(
        Channels {
            shape: rows.shape,
            strides: [rows.index.0, strides.as_slice()],
            bases: [rows.index.1, rows.table.1],
        },
        position,
    );
    let [index_step, table_step] = walk.steps();

    while position < end {
        if first.stops(position) {
            return;
        }

        let run = walk.next(end - position);
        let [mut index_at, mut table_at] = run.offsets;

        for step in 0..run.len {
            // SAFETY: the walk addresses initialized indices of type I.
            let value = unsafe { read::<I>(pointers.index, index_at) };

            if out_of_range(value, rows.bound) {
                first.note(position + step);
                return;
            }

            // SAFETY: the checked index addresses one element; output ranges are disjoint.
            unsafe {
                let source = pointers
                    .table
                    .offset(table_at + value as isize * axis_stride);
                pointers
                    .output
                    .cast::<T>()
                    .add(position + step)
                    .write(source.cast::<T>().read_unaligned());
            }

            index_at += index_step;
            table_at += table_step;
        }

        position += run.len;
    }
}

/// # Safety
/// `position` is in the iteration shape and the index layout contains initialized `I` values.
pub(in crate::ops) unsafe fn failure<I: Element + Into<i64>>(
    rows: &GatherRows<'_>,
    pointer: *const u8,
    position: usize,
) -> TensorError {
    if size_of::<I>() == 8 {
        // SAFETY: the I64 layout satisfies the original failure contract.
        return unsafe { rows.failure(pointer, position) };
    }

    let mut walk = Segments::<1>::at(
        Channels {
            shape: rows.shape,
            strides: [rows.index.0],
            bases: [rows.index.1],
        },
        position,
    );

    // SAFETY: the walk addresses the failing initialized index.
    let value = unsafe { read::<I>(pointer, walk.next(1).offsets[0]) };

    index_error(rows.operation, value, (rows.dim, rows.bound))
}
