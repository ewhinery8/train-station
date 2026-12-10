//! One reduced axis, addressed in logical order. No copy of the values.

#![allow(clippy::too_many_arguments)]

use crate::error::{ErrorKind, TensorError};
use crate::layout::wrap_dim;

/// Rows are the product of every axis except `axis`.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
pub(crate) struct ReducedAxis {
    pub axis: usize,
    pub extent: usize,
    pub rows: usize,
}

pub(crate) fn reduced_axis(shape: &[usize], dim: isize) -> Result<ReducedAxis, TensorError> {
    let axis = wrap_dim(dim, shape.len())?;

    if shape.is_empty() {
        return Ok(ReducedAxis {
            axis: 0,
            extent: 1,
            rows: 1,
        });
    }

    let extent = shape[axis];
    let mut dimensions = shape
        .iter()
        .enumerate()
        .filter(|(index, _)| *index != axis)
        .map(|(_, dim)| *dim);
    let rows = if dimensions.clone().any(|extent| extent == 0) {
        Some(0)
    } else {
        dimensions.try_fold(1usize, usize::checked_mul)
    }
    .ok_or_else(|| {
        TensorError::new(
            ErrorKind::Shape,
            "reduced row count overflows addressable metadata",
        )
    })?;

    Ok(ReducedAxis { axis, extent, rows })
}

pub(crate) fn row_origin(
    shape: &[usize],
    strides: &[isize],
    base: usize,
    axis: usize,
    row: usize,
) -> usize {
    if shape.is_empty() {
        return base;
    }

    let mut rest = row;
    let mut offset = base;
    for index in (0..shape.len()).rev() {
        if index == axis {
            continue;
        }
        let dim = shape[index];
        let coord = if dim == 0 { 0 } else { rest % dim };
        if let Some(next) = rest.checked_div(dim) {
            rest = next;
        }
        offset = offset.wrapping_add_signed((coord as isize).wrapping_mul(strides[index]));
    }

    offset
}

#[inline]
pub(crate) fn along(origin: usize, stride: isize, index: usize) -> usize {
    origin.wrapping_add_signed((index as isize).wrapping_mul(stride))
}

#[inline]
pub(crate) fn read_f32(source: *const u8, offset: usize) -> f32 {
    // SAFETY: callers pass a logical offset inside a realized f32 tensor.
    unsafe { source.add(offset).cast::<f32>().read() }
}

#[inline]
pub(crate) fn write_f32(destination: *mut u8, offset: usize, value: f32) {
    // SAFETY: callers pass an exclusive offset inside the output lease.
    unsafe { destination.add(offset).cast::<f32>().write(value) }
}
