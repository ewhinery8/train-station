//! AVX2 copy of a finished product to the output that holds it transposed.
//!
//! A square of scratch rows is transposed in registers, so each store writes one scratch
//! column to adjacent output elements. A scratch row's bias is one add per element after
//! the element's chain has finished: the same single rounding the tiles and the per-tile
//! drivers apply.

use super::lanes_avx2::{Avx2Lanes, SQUARE};
use crate::ops::matmul::whole::Transposition;

/// Copies the job's scratch rows to the output, each element plus its row's bias.
///
/// # Safety
/// AVX2 is present. The scratch matrix holds the job's rows and columns initialized at its
/// strides, the bias one element for each of those rows when it is not null, and the
/// output elements of those rows are exclusive.
#[target_feature(enable = "avx2")]
pub(in crate::ops::matmul) unsafe fn copy<T: Avx2Lanes>(job: &Transposition<T>) {
    let (first, count) = job.rows;
    let mut column = 0usize;

    // The stores of one square walk down adjacent output elements of its columns.
    while column < job.columns {
        let width = (job.columns - column).min(T::LANES);
        let mut row = first;

        while row < first + count {
            let height = (first + count - row).min(T::LANES);
            // SAFETY: the square is inside the job's rows and columns.
            unsafe { square(job, (row, column), (height, width)) };
            row += T::LANES;
        }

        column += T::LANES;
    }
}

/// One square of at most `LANES` scratch rows and columns from `origin`.
///
/// # Safety
/// As for [`copy`]; `origin` and `size`, both `(rows, columns)`, are inside the job.
#[inline(always)]
unsafe fn square<T: Avx2Lanes>(
    job: &Transposition<T>,
    origin: (usize, usize),
    size: (usize, usize),
) {
    let (row, column) = origin;
    let (height, width) = size;

    // SAFETY: masks keep every load and store inside the square's live elements.
    unsafe {
        let across = (width != T::LANES).then(|| T::head(width));
        let down = (height != T::LANES).then(|| T::head(height));
        let from = job
            .from
            .byte_offset(row as isize * job.from_row)
            .add(column);
        let mut rows = [T::zero(); SQUARE];

        for (index, lanes) in rows.iter_mut().enumerate().take(height) {
            let source = from.byte_offset(index as isize * job.from_row);
            *lanes = match across {
                Some(mask) => T::load_head(source, mask),
                None => T::load(source),
            };
        }

        let mut columns = T::transpose(rows);
        if !job.bias.is_null() {
            let bias = match down {
                Some(mask) => T::load_head(job.bias.add(row), mask),
                None => T::load(job.bias.add(row)),
            };
            for lanes in columns.iter_mut().take(width) {
                *lanes = T::add(*lanes, bias);
            }
        }

        let to = job.to.byte_offset(column as isize * job.to_column).add(row);
        for (index, &lanes) in columns.iter().enumerate().take(width) {
            let dest = to.byte_offset(index as isize * job.to_column);
            match down {
                Some(mask) => T::store_head(dest, mask, lanes),
                None => T::store(dest, lanes),
            }
        }
    }
}
