//! Overlapping strided windows. The adjoint scatter-adds.

use crate::error::{ErrorKind, TensorError};
use crate::gradtrack::{ViewOp, ViewSave};
use crate::layout::{Layout, wrap_dim};
use crate::tensor::Tensor;

mod rows;

/// Sliding-window spec for [`Tensor::unfold`] (`torch.Tensor.unfold`).
///
/// `dim` may be negative to count from the end. `size` is the window length and `step`
/// the distance between window starts.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
pub struct Unfold {
    /// Axis along which windows are taken; a negative value counts from the end.
    pub dim: isize,
    /// Number of elements in each window.
    pub size: usize,
    /// Distance between consecutive window starts.
    pub step: usize,
}

impl Unfold {
    #[inline]
    /// Windows of `size` elements every `step` along `dim`. The values are validated when
    /// the spec is applied.
    pub const fn new(dim: isize, size: usize, step: usize) -> Self {
        Self { dim, size, step }
    }

    #[inline]
    /// The window axis as given, before a negative value is wrapped.
    pub const fn dim(self) -> isize {
        self.dim
    }

    #[inline]
    /// Number of elements in each window.
    pub const fn size(self) -> usize {
        self.size
    }

    #[inline]
    /// Distance between consecutive window starts.
    pub const fn step(self) -> usize {
        self.step
    }
}

impl Tensor {
    /// View of sliding windows along `spec.dim`, with the window axis appended
    /// (`torch.Tensor.unfold`).
    ///
    /// Windows may overlap. The result aliases the parent. The gradient scatter-adds each window
    /// back, so overlapping elements accumulate: a width-3 window over length 5 with an incoming
    /// gradient of ones gives `[1, 2, 3, 2, 1]`.
    ///
    /// # Errors
    ///
    /// [`ErrorKind::Index`] when `spec.dim` is out of range, `step` is 0 or `size` exceeds
    /// the axis.
    /// [`ErrorKind::Layout`] when a stride overflows.
    pub fn unfold(&self, spec: Unfold) -> Result<Self, TensorError> {
        let dim = wrap_dim(spec.dim, self.rank().max(1))?;

        if self.rank() == 0 && dim != 0 {
            return Err(TensorError::new(
                ErrorKind::Index,
                "unfold dimension is out of range",
            ));
        }

        let layout = unfold_layout(self.layout(), WindowAdjoint::new(dim, spec.size, spec.step))?;
        self.alias_view(layout, || ViewSave {
            op: ViewOp::Unfold {
                dim,
                size: spec.size,
                step: spec.step,
            },
            parent: self.layout().clone(),
            perm: Box::from([]),
        })
        .finish_immediate()
    }
}

/// Resolved window for the unfold adjoint.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
pub(crate) struct WindowAdjoint {
    dim: usize,
    size: usize,
    step: usize,
}

impl WindowAdjoint {
    #[inline]
    pub(crate) const fn new(dim: usize, size: usize, step: usize) -> Self {
        Self { dim, size, step }
    }
}

pub(crate) fn unfold_adjoint(
    cotangent: &Tensor,
    parent: &Layout,
    window: WindowAdjoint,
) -> Result<Tensor, TensorError> {
    rows::unfold_adjoint(cotangent, parent, window)
}

fn unfold_layout(layout: &Layout, window: WindowAdjoint) -> Result<Layout, TensorError> {
    let WindowAdjoint { dim, size, step } = window;

    if step == 0 {
        return Err(TensorError::new(
            ErrorKind::Index,
            "unfold step must be greater than 0",
        ));
    }

    let rank = layout.rank();
    let max_size = if rank == 0 { 1 } else { layout.shape()[dim] };

    if size > max_size {
        return Err(TensorError::new(
            ErrorKind::Index,
            "unfold size exceeds the selected dimension",
        ));
    }

    let mut shape = layout.shape().to_vec();
    let mut strides = layout.byte_strides().to_vec();
    let window_stride = if rank == 0 {
        layout.element_stride() as isize
    } else {
        strides[dim]
    };

    shape.push(size);
    strides.push(window_stride);

    if dim < rank {
        shape[dim] = (shape[dim] - size) / step + 1;
        strides[dim] = strides[dim]
            .checked_mul(step as isize)
            .ok_or_else(|| TensorError::new(ErrorKind::Layout, "unfold stride overflowed"))?;
    }

    Layout::with_offset_strides(
        &shape,
        layout.byte_offset(),
        &strides,
        layout.element_stride(),
    )
}

mod kernels;
#[cfg(test)]
mod tests;
