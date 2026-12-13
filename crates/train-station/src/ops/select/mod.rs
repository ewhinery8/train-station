//! Index selection that drops one axis. A view, not [`Tensor::slice`].

use crate::error::{ErrorKind, TensorError};
use crate::gradtrack::{ViewOp, ViewSave};
use crate::layout::{Layout, wrap_dim};
use crate::tensor::Tensor;

impl Tensor {
    /// View of the entries at `index` along `dim`, with that axis dropped (`torch.select`).
    ///
    /// A negative `index` counts from the end. The result aliases the parent allocation.
    /// Unlike [`Tensor::slice`] or [`Tensor::narrow`], it removes the axis.
    ///
    /// # Errors
    ///
    /// [`ErrorKind::Index`] for a rank-0 tensor, an out-of-range axis, or an
    /// out-of-range index. [`ErrorKind::Layout`] if the index offset overflows.
    pub fn select(&self, dim: isize, index: i64) -> Result<Self, TensorError> {
        if self.rank() == 0 {
            return Err(TensorError::new(
                ErrorKind::Index,
                "select cannot be applied to a 0-dim tensor",
            ));
        }

        let dim = wrap_dim(dim, self.rank())?;
        let index = select_index(self.shape()[dim], index)?;
        let layout = select_layout(self.layout(), dim, index)?;

        self.alias_view(layout, || ViewSave {
            op: ViewOp::Select { dim, index },
            parent: self.layout().clone(),
            perm: Box::from([]),
        })
        .finish_immediate()
    }
}

const INDEX_OUT_OF_RANGE: &str = "select index is out of range";

fn select_index(size: usize, index: i64) -> Result<usize, TensorError> {
    let size = i64::try_from(size).map_err(|_| TensorError::index(INDEX_OUT_OF_RANGE))?;
    let wrapped = if index < 0 {
        index
            .checked_add(size)
            .ok_or_else(|| TensorError::index(INDEX_OUT_OF_RANGE))?
    } else {
        index
    };

    if wrapped < 0 || wrapped >= size {
        return Err(TensorError::index(INDEX_OUT_OF_RANGE));
    }

    Ok(wrapped as usize)
}

pub(crate) fn select_layout(
    layout: &Layout,
    dim: usize,
    index: usize,
) -> Result<Layout, TensorError> {
    let stride = layout.byte_strides()[dim];

    let byte_offset = if layout.shape()[dim] == 0 {
        layout.byte_offset()
    } else {
        offset_at(layout.byte_offset(), index, stride)?
    };
    let rank = layout.rank();
    let mut shape = Vec::with_capacity(rank - 1);
    let mut strides = Vec::with_capacity(rank - 1);

    for axis in 0..rank {
        if axis != dim {
            shape.push(layout.shape()[axis]);
            strides.push(layout.byte_strides()[axis]);
        }
    }

    Layout::with_offset_strides(&shape, byte_offset, &strides, layout.element_stride())
}

fn offset_at(base: usize, index: usize, stride: isize) -> Result<usize, TensorError> {
    if index == 0 || stride == 0 {
        return Ok(base);
    }

    let step =
        isize::try_from(index).map_err(|_| TensorError::layout("select offset overflowed"))?;
    let delta = step
        .checked_mul(stride)
        .ok_or_else(|| TensorError::layout("select offset overflowed"))?;

    base.checked_add_signed(delta)
        .ok_or_else(|| TensorError::layout("select offset overflowed"))
}

#[cfg(test)]
mod tests;
