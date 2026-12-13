//! Checked layout views and deferred contiguous copies.

use crate::error::TensorError;
use crate::execution::Value;
use crate::gradtrack::{ViewOp, ViewSave, record_view};
use crate::layout::{Layout, SliceRange, wrap_dim, wrap_dim_for};
use crate::ops::{CopyF32, CopyF64, CopyHost};
use crate::tensor::Tensor;

impl Tensor {
    /// Reshapes to `shape` as a view of equal element count (`torch.reshape`).
    ///
    /// The result shares storage with this tensor. Unlike PyTorch, a source that is not compact
    /// row-major is refused rather than copied; call [`Self::contiguous`] first.
    ///
    /// # Errors
    ///
    /// [`ErrorKind::Shape`](crate::ErrorKind::Shape) if numel differs,
    /// [`ErrorKind::Layout`](crate::ErrorKind::Layout) if the source is not compact row-major.
    pub fn reshape(&self, shape: &[usize]) -> Result<Self, TensorError> {
        let layout = self.layout().reshape(shape)?;

        self.alias_view(layout, || ViewSave {
            op: ViewOp::Reshape,
            parent: self.layout().clone(),
            perm: Box::from([]),
        })
        .finish_immediate()
    }

    /// Merges the inclusive dimension range `start_dim..=end_dim` into one axis
    /// (`torch.flatten`).
    ///
    /// The result shares storage with this tensor and preserves element order. Negative
    /// dimensions wrap from the end: use `(0, -1)` for all dimensions or `(1, -1)` to keep a
    /// batch axis. A scalar becomes shape `[1]`.
    ///
    /// # Errors
    ///
    /// [`ErrorKind::Index`](crate::ErrorKind::Index) if a dimension is out of range,
    /// [`ErrorKind::Shape`](crate::ErrorKind::Shape) if the wrapped start comes after the end,
    /// [`ErrorKind::Layout`](crate::ErrorKind::Layout) if the source is not compact row-major (even
    /// for a single-axis range) or the merged extent overflows.
    pub fn flatten(&self, start_dim: isize, end_dim: isize) -> Result<Self, TensorError> {
        let rank = self.rank();
        let start = wrap_dim_for("flatten", start_dim, rank)?;
        let end = wrap_dim_for("flatten", end_dim, rank)?;

        if start > end {
            return Err(TensorError::shape(
                "flatten start_dim cannot come after end_dim",
            ));
        }
        if rank != 0 && start == end {
            if !self.layout().is_contiguous() {
                return Err(TensorError::layout(
                    "flatten requires a compact row-major layout",
                ));
            }
            return self.clone().finish_immediate();
        }

        let layout = if rank == 0 || (start == 0 && end == rank - 1) {
            self.layout().reshape(&[self.numel()])?
        } else {
            let dimensions = self.shape();
            let merged = &dimensions[start..=end];

            let extent = if merged.contains(&0) {
                0
            } else {
                merged.iter().try_fold(1usize, |count, &size| {
                    count
                        .checked_mul(size)
                        .ok_or_else(|| TensorError::layout("flatten merged extent overflowed"))
                })?
            };

            let output_rank = rank - (end - start);
            let mut inline_shape = [0usize; 8];
            let mut heap_shape = Vec::new();

            let shape = if output_rank <= inline_shape.len() {
                &mut inline_shape[..output_rank]
            } else {
                heap_shape.resize(output_rank, 0);
                &mut heap_shape[..]
            };

            shape[..start].copy_from_slice(&dimensions[..start]);
            shape[start] = extent;
            shape[start + 1..].copy_from_slice(&dimensions[end + 1..]);

            self.layout().reshape(shape)?
        };

        self.alias_view(layout, || ViewSave {
            op: ViewOp::Flatten,
            parent: self.layout().clone(),
            perm: Box::from([]),
        })
        .finish_immediate()
    }

    /// Swaps two dimensions as a view (`torch.transpose`).
    ///
    /// Negative dimensions wrap from the end.
    ///
    /// # Errors
    ///
    /// [`ErrorKind::Index`](crate::ErrorKind::Index) if a dim is out of range,
    /// [`ErrorKind::Layout`](crate::ErrorKind::Layout) if the resulting metadata overflows.
    pub fn transpose(&self, dim0: isize, dim1: isize) -> Result<Self, TensorError> {
        let layout = self.layout().transpose(dim0, dim1)?;
        let rank = self.rank();
        let dim0 = wrap_dim(dim0, rank)?;
        let dim1 = wrap_dim(dim1, rank)?;

        self.alias_view(layout, || ViewSave {
            op: ViewOp::Transpose { dim0, dim1 },
            parent: self.layout().clone(),
            perm: Box::from([]),
        })
        .finish_immediate()
    }

    /// Reorders the axes as a view (`torch.permute`).
    ///
    /// `dims[i]` is the source axis that becomes axis `i`. Negative dimensions wrap from the
    /// end.
    ///
    /// # Errors
    ///
    /// [`ErrorKind::Shape`](crate::ErrorKind::Shape) if `dims` length differs from rank,
    /// [`ErrorKind::Index`](crate::ErrorKind::Index) if dims wrap out of range or repeat.
    pub fn permute(&self, dims: &[isize]) -> Result<Self, TensorError> {
        let layout = self.layout().permute(dims)?;
        let rank = self.rank();

        self.alias_view(layout, || ViewSave {
            op: ViewOp::Permute,
            parent: self.layout().clone(),
            perm: dims
                .iter()
                .map(|&dim| {
                    if dim < 0 {
                        (rank as isize + dim) as usize
                    } else {
                        dim as usize
                    }
                })
                .collect(),
        })
        .finish_immediate()
    }

    /// Removes a size-1 dimension as a view (`torch.squeeze`).
    ///
    /// `None` removes every size-1 axis.
    ///
    /// # Errors
    ///
    /// [`ErrorKind::Index`](crate::ErrorKind::Index) if `dim` is out of range.
    pub fn squeeze(&self, dim: Option<isize>) -> Result<Self, TensorError> {
        let layout = self.layout().squeeze(dim)?;
        let op = match dim {
            None => ViewOp::SqueezeAll,
            Some(dim) => ViewOp::Squeeze {
                dim: wrap_dim(dim, self.rank())?,
            },
        };

        self.alias_view(layout, || ViewSave {
            op,
            parent: self.layout().clone(),
            perm: Box::from([]),
        })
        .finish_immediate()
    }

    /// Inserts a size-1 dimension as a view (`torch.unsqueeze`).
    ///
    /// `dim` may be negative and is accepted in `[-rank-1, rank]`.
    ///
    /// # Errors
    ///
    /// [`ErrorKind::Index`](crate::ErrorKind::Index) if `dim` is out of range,
    /// [`ErrorKind::Layout`](crate::ErrorKind::Layout) if the inserted stride overflows.
    pub fn unsqueeze(&self, dim: isize) -> Result<Self, TensorError> {
        let layout = self.layout().unsqueeze(dim)?;
        let dim = wrap_dim(dim, self.rank() + 1)?;

        self.alias_view(layout, || ViewSave {
            op: ViewOp::Unsqueeze { dim },
            parent: self.layout().clone(),
            perm: Box::from([]),
        })
        .finish_immediate()
    }

    /// Broadcasts size-1 or missing leading dimensions to `shape` as a view
    /// (`torch.Tensor.expand`).
    ///
    /// The other dimensions must match.
    ///
    /// # Errors
    ///
    /// [`ErrorKind::Shape`](crate::ErrorKind::Shape) if a non-singleton parent dim cannot expand.
    pub fn expand(&self, shape: &[usize]) -> Result<Self, TensorError> {
        let layout = self.layout().expand(shape)?;

        self.alias_view(layout, || ViewSave {
            op: ViewOp::Expand,
            parent: self.layout().clone(),
            perm: Box::from([]),
        })
        .finish_immediate()
    }

    /// Slices `range` (half-open, step 1) along `dim` as a view.
    ///
    /// # Errors
    ///
    /// [`ErrorKind::Index`](crate::ErrorKind::Index) if `dim` or `range` is out of bounds.
    pub fn slice(&self, dim: isize, range: SliceRange) -> Result<Self, TensorError> {
        let layout = self.layout().slice(dim, range)?;
        let dim = wrap_dim(dim, self.rank())?;

        self.alias_view(layout, || ViewSave {
            op: ViewOp::Slice {
                dim,
                start: range.start,
                end: range.end,
            },
            parent: self.layout().clone(),
            perm: Box::from([]),
        })
        .finish_immediate()
    }

    /// Views `length` elements along `dim`, beginning at `start` (`torch.narrow`).
    ///
    /// A negative `start` counts from the end of the axis. The window is
    /// `[origin, origin + length)` after that adjustment and shares storage with this tensor.
    ///
    /// # Errors
    ///
    /// [`ErrorKind::Index`](crate::ErrorKind::Index) if `dim` is out of range, `start` lies outside
    /// `[-size, size]`, or the window passes the end of the axis. A rank-0 tensor is refused.
    #[allow(clippy::too_many_arguments)] // PyTorch `narrow` is `(dim, start, length)`.
    pub fn narrow(&self, dim: isize, start: i64, length: usize) -> Result<Self, TensorError> {
        let rank = self.rank();
        if rank == 0 {
            return Err(TensorError::index(
                "slice cannot be applied to a 0-dim tensor",
            ));
        }

        let axis = wrap_dim_for("narrow", dim, rank)?;
        let origin = narrow_origin(start, self.shape()[axis])?;
        let end = origin
            .checked_add(length)
            .ok_or_else(|| TensorError::index("slice range is out of bounds"))?;

        self.slice(dim, SliceRange::new(origin, end))
    }

    /// Returns this tensor if it is already compact row-major, otherwise a deferred compact copy
    /// (`torch.Tensor.contiguous`).
    ///
    /// # Errors
    ///
    /// [`ErrorKind::Layout`](crate::ErrorKind::Layout) if a compact destination cannot be built,
    /// and [`ErrorKind::Dtype`](crate::ErrorKind::Dtype) or
    /// [`ErrorKind::Catalog`](crate::ErrorKind::Catalog) if this runtime cannot copy the dtype.
    pub fn contiguous(&self) -> Result<Self, TensorError> {
        if self.layout().is_contiguous() {
            return self.clone().finish_immediate();
        }

        let caps = self.dtype().caps();
        if !caps.real_float || crate::ops::shared::half_reduce::is_half(self.dtype().identity()) {
            return self.apply(CopyHost);
        }
        if self.dtype().identity() == crate::dtype::F64_DTYPE.identity() {
            return self.apply(CopyF64);
        }
        self.apply(CopyF32)
    }

    pub(crate) fn alias_view(&self, layout: Layout, save: impl FnOnce() -> ViewSave) -> Self {
        if !crate::gradtrack::is_highball() || self.track().is_none() {
            return Tensor::from_value(Value::alias_layout(self.value(), layout));
        }

        let mut result = Tensor::from_value(Value::alias_layout(self.value(), layout));
        record_view(self, &mut result, save());
        result
    }
}

/// `start` counted from the end when negative, as an index in `0..=size`.
fn narrow_origin(start: i64, size: usize) -> Result<usize, TensorError> {
    let out_of_bounds = || TensorError::index("slice range is out of bounds");
    if start < 0 {
        let distance = usize::try_from(start.unsigned_abs()).map_err(|_| out_of_bounds())?;
        if distance > size {
            return Err(out_of_bounds());
        }
        return Ok(size - distance);
    }

    let origin = usize::try_from(start).map_err(|_| out_of_bounds())?;
    if origin > size {
        return Err(out_of_bounds());
    }
    Ok(origin)
}

#[cfg(test)]
mod tests;
