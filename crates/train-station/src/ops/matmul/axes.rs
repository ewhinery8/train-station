//! Operand axes and output shape for matmul: vector promotion, contraction check and batch broadcast.

use crate::error::{ErrorKind, TensorError};
use crate::layout::Layout;
use crate::ops::shared::INLINE_RANK;
use crate::ops::shared::broadcast::{broadcast_dim, broadcast_output_equals};

pub(super) struct MatmulAxes<'a> {
    pub left_vector: bool,
    pub right_vector: bool,
    pub rows: usize,
    pub n: usize,
    pub k: usize,
    pub left_batch: &'a [usize],
    pub right_batch: &'a [usize],
}

pub(super) fn matmul_axes<'a>(
    left: &'a [usize],
    right: &'a [usize],
) -> Result<MatmulAxes<'a>, TensorError> {
    if left.is_empty() || right.is_empty() {
        return Err(TensorError::new(
            ErrorKind::Shape,
            format!("matmul(): shapes {left:?} and {right:?} require at least 1D operands"),
        ));
    }

    let axes = normalized_axes(left, right);
    let right_k = right[if axes.right_vector {
        0
    } else {
        right.len() - 2
    }];

    if axes.k != right_k {
        return Err(TensorError::new(
            ErrorKind::Shape,
            format!(
                "matmul(): shapes {left:?} and {right:?} have contraction dimensions {} and {right_k}; contraction dimensions must match",
                axes.k
            ),
        ));
    }
    Ok(axes)
}

// Both ranks are nonzero; inference and kernel eligibility validate contraction K.
pub(super) fn normalized_axes<'a>(left: &'a [usize], right: &'a [usize]) -> MatmulAxes<'a> {
    let left_vector = left.len() == 1;
    let right_vector = right.len() == 1;
    MatmulAxes {
        left_vector,
        right_vector,
        rows: if left_vector { 1 } else { left[left.len() - 2] },
        n: if right_vector {
            1
        } else {
            right[right.len() - 1]
        },
        k: left[left.len() - 1],
        left_batch: &left[..left.len().saturating_sub(2)],
        right_batch: &right[..right.len().saturating_sub(2)],
    }
}

pub(super) fn infer_matmul_layout(
    axes: &MatmulAxes<'_>,
    element_stride: usize,
) -> Result<Layout, TensorError> {
    let out_rank = matmul_out_rank(axes);
    if out_rank <= INLINE_RANK {
        let mut shape = [0usize; INLINE_RANK];
        write_out_shape(axes, &mut shape[..out_rank])?;
        Layout::from_shape(&shape[..out_rank], element_stride)
    } else {
        let mut shape = vec![0usize; out_rank];
        write_out_shape(axes, &mut shape)?;
        Layout::from_shape(&shape, element_stride)
    }
}

#[inline]
pub(super) fn matmul_out_rank(axes: &MatmulAxes<'_>) -> usize {
    axes.left_batch.len().max(axes.right_batch.len())
        + usize::from(!axes.left_vector)
        + usize::from(!axes.right_vector)
}

fn write_out_shape(axes: &MatmulAxes<'_>, dest: &mut [usize]) -> Result<(), TensorError> {
    let batch_rank = axes.left_batch.len().max(axes.right_batch.len());

    for (index, slot) in dest[..batch_rank].iter_mut().enumerate() {
        *slot = broadcast_dim(
            aligned_dim(axes.left_batch, batch_rank, index),
            aligned_dim(axes.right_batch, batch_rank, index),
        )?;
    }

    if !axes.left_vector {
        dest[batch_rank] = axes.rows;
    }
    if !axes.right_vector {
        dest[batch_rank + usize::from(!axes.left_vector)] = axes.n;
    }

    Ok(())
}

pub(super) fn matmul_output_equals(left: &[usize], right: &[usize], out: &[usize]) -> bool {
    let Ok(axes) = matmul_axes(left, right) else {
        return false;
    };

    let out_rank = matmul_out_rank(&axes);
    if out.len() != out_rank {
        return false;
    }

    let batch_rank = axes.left_batch.len().max(axes.right_batch.len());
    broadcast_output_equals(axes.left_batch, axes.right_batch, &out[..batch_rank])
        && (axes.left_vector || out[batch_rank] == axes.rows)
        && (axes.right_vector || out[batch_rank + usize::from(!axes.left_vector)] == axes.n)
}

#[inline]
fn aligned_dim(shape: &[usize], out_rank: usize, index: usize) -> usize {
    let leading = out_rank - shape.len();
    if index < leading {
        1
    } else {
        shape[index - leading]
    }
}
