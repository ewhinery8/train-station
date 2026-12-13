use crate::error::{ErrorKind, TensorError};
use crate::layout::axes::INLINE_RANK;
use crate::layout::strided::{checked_logical_len, fill_row_major, invalid_layout, span_overflow};
use crate::layout::{Layout, SliceRange};

struct AxisRebuild {
    rank: usize,
    byte_offset: usize,
    element_stride: usize,
}

impl Layout {
    /// Row-major compact reshape. Preserves numel and offset.
    pub(crate) fn reshape(&self, shape: &[usize]) -> Result<Self, TensorError> {
        let numel = checked_logical_len(shape)?;

        if numel != self.numel {
            return Err(TensorError::new(
                ErrorKind::Shape,
                format!(
                    "reshape(): shape {:?} with {} elements cannot become shape {shape:?} with {numel} elements; element counts must match",
                    self.shape(),
                    self.numel
                ),
            ));
        }
        if !self.contiguous {
            return Err(invalid_layout(
                "reshape requires a compact row-major layout",
            ));
        }

        row_major_with_offset(shape, self.byte_offset, self.element_stride)
    }

    pub(crate) fn transpose(&self, dim0: isize, dim1: isize) -> Result<Self, TensorError> {
        let rank = self.rank();
        let dim0 = wrap_dim_for("transpose", dim0, rank)?;
        let dim1 = wrap_dim_for("transpose", dim1, rank)?;

        if dim0 == dim1 {
            return Ok(self.clone());
        }

        self.map_axes(|shape, strides| {
            shape.swap(dim0, dim1);
            strides.swap(dim0, dim1);
            Ok(())
        })
    }

    pub(crate) fn permute(&self, dims: &[isize]) -> Result<Self, TensorError> {
        let rank = self.rank();
        if dims.len() != rank {
            return Err(TensorError::new(
                ErrorKind::Shape,
                "permute rank does not match dims",
            ));
        }
        if rank == 0 {
            return Ok(self.clone());
        }

        let mut inline_order = [0usize; INLINE_RANK];
        let mut heap_order = Vec::new();
        let order = if rank <= INLINE_RANK {
            &mut inline_order[..rank]
        } else {
            heap_order.resize(rank, 0);
            &mut heap_order
        };

        permute_order(dims, order)?;

        rebuild_axes(
            AxisRebuild {
                rank,
                byte_offset: self.byte_offset,
                element_stride: self.element_stride,
            },
            |shape, strides| {
                let old_shape = self.shape();
                let old_strides = self.byte_strides();
                for (axis, &source) in order.iter().enumerate() {
                    shape[axis] = old_shape[source];
                    strides[axis] = old_strides[source];
                }
                Ok(())
            },
        )
    }

    pub(crate) fn squeeze(&self, dim: Option<isize>) -> Result<Self, TensorError> {
        match dim {
            None => self.squeeze_ones(),
            Some(dim) => {
                let rank = self.rank();
                let dim = wrap_dim_for("squeeze", dim, rank)?;
                if rank == 0 || self.shape()[dim] != 1 {
                    return Ok(self.clone());
                }
                self.drop_axis(dim)
            }
        }
    }

    pub(crate) fn unsqueeze(&self, dim: isize) -> Result<Self, TensorError> {
        let rank = self.rank();
        let dim = wrap_dim_for("unsqueeze", dim, rank + 1)?;
        let old_shape = self.shape();
        let old_strides = self.byte_strides();
        let new_stride = unsqueeze_stride(dim, (old_shape, old_strides), self.element_stride)?;

        rebuild_axes(
            AxisRebuild {
                rank: rank + 1,
                byte_offset: self.byte_offset,
                element_stride: self.element_stride,
            },
            |shape, strides| {
                shape[..dim].copy_from_slice(&old_shape[..dim]);
                strides[..dim].copy_from_slice(&old_strides[..dim]);
                shape[dim] = 1;
                strides[dim] = new_stride;
                shape[dim + 1..rank + 1].copy_from_slice(&old_shape[dim..rank]);
                strides[dim + 1..rank + 1].copy_from_slice(&old_strides[dim..rank]);
                Ok(())
            },
        )
    }

    pub(crate) fn expand(&self, shape: &[usize]) -> Result<Self, TensorError> {
        let rank = self.rank();
        if shape.len() < rank {
            return Err(TensorError::new(
                ErrorKind::Shape,
                "expand rank is smaller than the parent",
            ));
        }

        let old_shape = self.shape();
        let old_strides = self.byte_strides();
        let out_rank = shape.len();

        rebuild_axes(
            AxisRebuild {
                rank: out_rank,
                byte_offset: self.byte_offset,
                element_stride: self.element_stride,
            },
            |out_shape, out_strides| {
                fill_expand(
                    ExpandAxes {
                        rank,
                        old_shape,
                        old_strides,
                    },
                    shape,
                    (out_shape, out_strides),
                )
            },
        )
    }

    pub(crate) fn slice(&self, dim: isize, range: SliceRange) -> Result<Self, TensorError> {
        let rank = self.rank();
        if rank == 0 {
            return Err(TensorError::new(
                ErrorKind::Index,
                "slice cannot be applied to a 0-dim tensor",
            ));
        }

        let dim = wrap_dim_for("slice", dim, rank)?;
        let size = self.shape()[dim];

        if range.start > range.end || range.end > size {
            return Err(TensorError::new(
                ErrorKind::Index,
                "slice range is out of bounds",
            ));
        }

        let length = range.end - range.start;
        let stride = self.byte_strides()[dim];

        let byte_offset = if self.is_empty() || length == 0 {
            self.byte_offset
        } else {
            offset_after_start(self.byte_offset, range.start, stride)?
        };

        self.map_axes_at(byte_offset, |shape, _strides| {
            shape[dim] = length;
            Ok(())
        })
    }

    fn squeeze_ones(&self) -> Result<Self, TensorError> {
        let kept = self.shape().iter().filter(|&&dim| dim != 1).count();
        if kept == self.rank() {
            return Ok(self.clone());
        }

        let old_shape = self.shape();
        let old_strides = self.byte_strides();
        rebuild_axes(
            AxisRebuild {
                rank: kept,
                byte_offset: self.byte_offset,
                element_stride: self.element_stride,
            },
            |shape, strides| {
                let mut axis = 0;
                for (&dim, &stride) in old_shape.iter().zip(old_strides) {
                    if dim != 1 {
                        shape[axis] = dim;
                        strides[axis] = stride;
                        axis += 1;
                    }
                }
                Ok(())
            },
        )
    }

    fn drop_axis(&self, dim: usize) -> Result<Self, TensorError> {
        let old_shape = self.shape();
        let old_strides = self.byte_strides();
        rebuild_axes(
            AxisRebuild {
                rank: self.rank() - 1,
                byte_offset: self.byte_offset,
                element_stride: self.element_stride,
            },
            |shape, strides| {
                let mut axis = 0;
                for (index, (&size, &stride)) in old_shape.iter().zip(old_strides).enumerate() {
                    if index != dim {
                        shape[axis] = size;
                        strides[axis] = stride;
                        axis += 1;
                    }
                }
                Ok(())
            },
        )
    }

    fn map_axes(
        &self,
        edit: impl FnOnce(&mut [usize], &mut [isize]) -> Result<(), TensorError>,
    ) -> Result<Self, TensorError> {
        self.map_axes_at(self.byte_offset, edit)
    }

    fn map_axes_at(
        &self,
        byte_offset: usize,
        edit: impl FnOnce(&mut [usize], &mut [isize]) -> Result<(), TensorError>,
    ) -> Result<Self, TensorError> {
        rebuild_axes(
            AxisRebuild {
                rank: self.rank(),
                byte_offset,
                element_stride: self.element_stride,
            },
            |shape, strides| {
                shape.copy_from_slice(self.shape());
                strides.copy_from_slice(self.byte_strides());
                edit(shape, strides)
            },
        )
    }
}

struct ExpandAxes<'a> {
    rank: usize,
    old_shape: &'a [usize],
    old_strides: &'a [isize],
}

fn fill_expand(
    source: ExpandAxes<'_>,
    target: &[usize],
    out: (&mut [usize], &mut [isize]),
) -> Result<(), TensorError> {
    let out_rank = target.len();
    let (out_shape, out_strides) = out;

    for axis in 0..out_rank {
        let leading = out_rank - source.rank;
        let (size, stride) = if source.rank == 0 || axis < leading {
            (1usize, 0isize)
        } else {
            let parent = axis - leading;
            (source.old_shape[parent], source.old_strides[parent])
        };

        let wanted = target[axis];
        if wanted == size {
            out_shape[axis] = size;
            out_strides[axis] = stride;
        } else if size == 1 {
            out_shape[axis] = wanted;
            out_strides[axis] = 0;
        } else {
            return Err(TensorError::new(
                ErrorKind::Shape,
                "expand size must match or the parent dim must be 1",
            ));
        }
    }

    Ok(())
}

fn permute_order(dims: &[isize], order: &mut [usize]) -> Result<(), TensorError> {
    let rank = dims.len();
    let mut inline_seen = [false; INLINE_RANK];
    let mut heap_seen = Vec::new();

    let seen = if rank <= INLINE_RANK {
        &mut inline_seen[..rank]
    } else {
        heap_seen.resize(rank, false);
        &mut heap_seen
    };

    for (&dim, target) in dims.iter().zip(order) {
        let dim = wrap_dim_for("permute", dim, rank)?;
        if seen[dim] {
            return Err(TensorError::new(
                ErrorKind::Index,
                "permute dims are not unique",
            ));
        }
        seen[dim] = true;
        *target = dim;
    }

    Ok(())
}

fn unsqueeze_stride(
    dim: usize,
    axes: (&[usize], &[isize]),
    element_stride: usize,
) -> Result<isize, TensorError> {
    let (old_shape, old_strides) = axes;

    if dim >= old_shape.len() {
        return isize::try_from(element_stride)
            .map_err(|_| invalid_layout("unsqueeze stride overflowed"));
    }

    let size = i128::try_from(old_shape[dim])
        .map_err(|_| invalid_layout("unsqueeze stride overflowed"))?;
    let stride = old_strides[dim] as i128;
    let product = size
        .checked_mul(stride)
        .ok_or_else(|| invalid_layout("unsqueeze stride overflowed"))?;

    isize::try_from(product).map_err(|_| invalid_layout("unsqueeze stride overflowed"))
}

pub(crate) fn wrap_dim(dim: isize, rank: usize) -> Result<usize, TensorError> {
    wrap_dim_for("wrap_dim", dim, rank)
}

pub(crate) fn wrap_dim_for(operation: &str, dim: isize, rank: usize) -> Result<usize, TensorError> {
    let extent = rank.max(1);

    let out_of_range = || {
        TensorError::new(
            ErrorKind::Index,
            format!(
                "{operation}(): dimension {dim} is out of range; expected [-{extent}, {extent})"
            ),
        )
    };
    let extent = isize::try_from(extent).map_err(|_| out_of_range())?;
    let wrapped = if dim < 0 {
        dim.checked_add(extent)
    } else {
        Some(dim)
    };

    match wrapped {
        Some(value) if value >= 0 && value < extent => Ok(value as usize),
        _ => Err(out_of_range()),
    }
}

fn row_major_with_offset(
    shape: &[usize],
    byte_offset: usize,
    element_stride: usize,
) -> Result<Layout, TensorError> {
    if shape.len() <= INLINE_RANK {
        let mut strides = [0isize; INLINE_RANK];
        fill_row_major(&mut strides[..shape.len()], shape, element_stride)?;
        Layout::with_offset_strides(shape, byte_offset, &strides[..shape.len()], element_stride)
    } else {
        let mut strides = vec![0isize; shape.len()];
        fill_row_major(&mut strides, shape, element_stride)?;
        Layout::with_offset_strides(shape, byte_offset, &strides, element_stride)
    }
}

fn rebuild_axes(
    rebuild: AxisRebuild,
    edit: impl FnOnce(&mut [usize], &mut [isize]) -> Result<(), TensorError>,
) -> Result<Layout, TensorError> {
    if rebuild.rank <= INLINE_RANK {
        let mut shape = [0usize; INLINE_RANK];
        let mut strides = [0isize; INLINE_RANK];
        edit(&mut shape[..rebuild.rank], &mut strides[..rebuild.rank])?;
        Layout::with_offset_strides(
            &shape[..rebuild.rank],
            rebuild.byte_offset,
            &strides[..rebuild.rank],
            rebuild.element_stride,
        )
    } else {
        let mut shape = vec![0usize; rebuild.rank];
        let mut strides = vec![0isize; rebuild.rank];
        edit(&mut shape, &mut strides)?;
        Layout::with_offset_strides(
            &shape,
            rebuild.byte_offset,
            &strides,
            rebuild.element_stride,
        )
    }
}

fn offset_after_start(
    byte_offset: usize,
    start: usize,
    stride: isize,
) -> Result<usize, TensorError> {
    let delta = i128::try_from(start)
        .ok()
        .and_then(|start| start.checked_mul(stride as i128))
        .ok_or_else(span_overflow)?;

    let offset = i128::try_from(byte_offset)
        .ok()
        .and_then(|offset| offset.checked_add(delta))
        .ok_or_else(span_overflow)?;

    usize::try_from(offset).map_err(|_| span_overflow())
}
