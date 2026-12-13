//! Checked basic-index expansion. Metadata only: no element bytes.

use std::mem::size_of;

use super::IndexSpec;
use crate::error::{ErrorKind, TensorError};
use crate::layout::Layout;
use crate::ops::shared::INLINE_RANK;

use crate::ops::shared::small::Small;

const _: () = assert!(size_of::<usize>() == size_of::<i64>());

/// Axes kept in the frame before a spill: a rank-8 parent plus its new axes.
const AXIS_INLINE: usize = 2 * INLINE_RANK;

pub(super) type AxisList = Small<Axis, AXIS_INLINE>;

/// One resolved term of a basic index, in spec order.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
pub(crate) enum Axis {
    /// Fix `parent` at `index` and drop it from the result.
    Pick { parent: usize, index: usize },
    /// Keep `length` coordinates of `parent`: `start`, `start + step`, and so on.
    /// `start` is 0 when `length` is 0.
    Slice {
        parent: usize,
        start: usize,
        step: i64,
        length: usize,
    },
    /// A length-1 result axis that consumes no parent axis.
    Inserted,
}

/// Resolved basic index. Each parent axis is consumed at most once and every
/// slice step is nonzero, so the logical map is injective: a position is
/// written at most once and a gradient sample lands at most once.
#[derive(Clone, Debug, Eq, PartialEq, Hash)]
pub(crate) struct IndexAxes(Box<[Axis]>);

impl IndexAxes {
    #[inline]
    pub(crate) fn axes(&self) -> &[Axis] {
        &self.0
    }
}

impl From<&[Axis]> for IndexAxes {
    #[inline]
    fn from(axes: &[Axis]) -> Self {
        Self(Box::from(axes))
    }
}

/// Axes and the result layout of one index call. Frame-resident up to the
/// inline rank, so an untracked view allocates nothing.
pub(super) struct Resolved {
    pub axes: AxisList,
    pub layout: Layout,
}

pub(super) fn resolve(layout: &Layout, specs: &[IndexSpec]) -> Result<Resolved, TensorError> {
    let axes = bind(layout.shape(), specs)?;
    let layout = view_layout(axes.as_slice(), layout)?;
    Ok(Resolved { axes, layout })
}

/// Result dimensions in order: slice lengths and new axes. Picks drop out.
#[inline]
pub(super) fn region_dims(axes: &[Axis]) -> impl DoubleEndedIterator<Item = usize> + '_ {
    axes.iter().filter_map(|axis| match *axis {
        Axis::Pick { .. } => None,
        Axis::Slice { length, .. } => Some(length),
        Axis::Inserted => Some(1),
    })
}

#[inline]
pub(super) fn region_rank(axes: &[Axis]) -> usize {
    axes.iter()
        .filter(|axis| !matches!(axis, Axis::Pick { .. }))
        .count()
}

#[inline]
pub(super) fn region_numel(axes: &[Axis]) -> usize {
    region_dims(axes).product()
}

struct Census {
    ellipsis: usize,
    specified: usize,
    newaxes: usize,
}

fn census(specs: &[IndexSpec]) -> Census {
    let mut census = Census {
        ellipsis: 0,
        specified: 0,
        newaxes: 0,
    };

    for spec in specs {
        match spec {
            IndexSpec::Ellipsis => census.ellipsis += 1,
            IndexSpec::NewAxis => census.newaxes += 1,
            IndexSpec::Index(_) | IndexSpec::Slice { .. } => census.specified += 1,
        }
    }

    census
}

/// Expand the ellipsis and bind every spec to a parent axis in one pass.
pub(super) fn bind(shape: &[usize], specs: &[IndexSpec]) -> Result<AxisList, TensorError> {
    let census = census(specs);

    if census.ellipsis > 1 {
        return Err(TensorError::index(
            "an index can only have a single ellipsis",
        ));
    }
    if census.specified > shape.len() {
        return Err(TensorError::index("too many indices for tensor"));
    }

    let fill = shape.len() - census.specified;
    let mut axes = AxisList::filled(census.specified + census.newaxes + fill, Axis::Inserted);
    let mut binder = Binder {
        shape,
        axes: axes.as_mut_slice(),
        parent: 0,
        slot: 0,
    };
    let mut saw_ellipsis = false;

    for spec in specs {
        match *spec {
            IndexSpec::Ellipsis => {
                saw_ellipsis = true;
                binder.full(fill);
            }
            IndexSpec::NewAxis => binder.push(Axis::Inserted),
            IndexSpec::Index(index) => binder.pick(index)?,
            IndexSpec::Slice { start, end, step } => binder.slice((start, end, step))?,
        }
    }

    if !saw_ellipsis {
        binder.full(fill);
    }

    Ok(axes)
}

struct Binder<'a> {
    shape: &'a [usize],
    axes: &'a mut [Axis],
    parent: usize,
    slot: usize,
}

impl Binder<'_> {
    #[inline]
    fn push(&mut self, axis: Axis) {
        self.axes[self.slot] = axis;
        self.slot += 1;
    }

    fn full(&mut self, count: usize) {
        for _ in 0..count {
            let length = self.shape[self.parent];
            self.push(Axis::Slice {
                parent: self.parent,
                start: 0,
                step: 1,
                length,
            });
            self.parent += 1;
        }
    }

    fn pick(&mut self, index: i64) -> Result<(), TensorError> {
        let picked = pick(self.shape[self.parent], index)?;
        self.push(Axis::Pick {
            parent: self.parent,
            index: picked,
        });
        self.parent += 1;

        Ok(())
    }

    fn slice(&mut self, bounds: (Option<i64>, Option<i64>, i64)) -> Result<(), TensorError> {
        let (start, length) = normalize_slice(self.shape[self.parent], bounds)?;
        self.push(Axis::Slice {
            parent: self.parent,
            start,
            step: bounds.2,
            length,
        });
        self.parent += 1;

        Ok(())
    }
}

/// The view of `layout` that `axes` select. Shape and strides are built in the
/// frame for results up to the inline rank.
pub(super) fn view_layout(axes: &[Axis], layout: &Layout) -> Result<Layout, TensorError> {
    let rank = region_rank(axes);
    if rank <= INLINE_RANK {
        let mut shape = [0usize; INLINE_RANK];
        let mut strides = [0isize; INLINE_RANK];
        build_view(axes, layout, (&mut shape[..rank], &mut strides[..rank]))
    } else {
        let mut shape = vec![0usize; rank];
        let mut strides = vec![0isize; rank];
        build_view(axes, layout, (&mut shape, &mut strides))
    }
}

fn build_view(
    axes: &[Axis],
    layout: &Layout,
    dims: (&mut [usize], &mut [isize]),
) -> Result<Layout, TensorError> {
    let (shape, strides) = dims;
    let parent_strides = layout.byte_strides();
    let mut offset = layout.byte_offset();
    let mut out = 0usize;

    for axis in axes {
        match *axis {
            Axis::Inserted => {
                shape[out] = 1;
                out += 1;
            }
            Axis::Pick { parent, index } => {
                offset = add_offset(offset, index, parent_strides[parent])?;
            }
            Axis::Slice {
                parent,
                start,
                step,
                length,
            } => {
                let parent_stride = parent_strides[parent];

                if length > 0 {
                    offset = add_offset(offset, start, parent_stride)?;
                }

                shape[out] = length;
                strides[out] = slice_stride(parent_stride, step, length)?;
                out += 1;
            }
        }
    }

    let rank = shape.len();
    let mut out = rank;
    for axis in axes.iter().rev() {
        match axis {
            Axis::Inserted => {
                out -= 1;
                strides[out] = if out + 1 == rank {
                    isize::try_from(layout.element_stride())
                        .map_err(|_| TensorError::layout(OFFSET_OVERFLOWED))?
                } else {
                    mul_stride(shape[out + 1], strides[out + 1])?
                };
            }
            Axis::Slice { .. } => out -= 1,
            Axis::Pick { .. } => {}
        }
    }

    Layout::with_offset_strides(shape, offset, strides, layout.element_stride())
}

/// Byte stride of a kept axis. An axis of at most one element is never stepped,
/// so an unrepresentable `parent_stride * step` is stored as 0 instead of failing.
fn slice_stride(parent_stride: isize, step: i64, length: usize) -> Result<isize, TensorError> {
    match parent_stride.checked_mul(step as isize) {
        Some(stride) => Ok(stride),
        None if length <= 1 => Ok(0),
        None => Err(TensorError::layout(OFFSET_OVERFLOWED)),
    }
}

fn normalize_slice(
    size: usize,
    bounds: (Option<i64>, Option<i64>, i64),
) -> Result<(usize, usize), TensorError> {
    let (start, end, step) = bounds;

    if step == 0 {
        return Err(TensorError::index("slice step must be nonzero"));
    }

    let size =
        i64::try_from(size).map_err(|_| TensorError::index("dimension does not fit an index"))?;
    let negative = step < 0;

    let start = match start {
        None if negative => size.checked_sub(1).ok_or_else(overflow)?,
        None => 0,
        Some(value) => clamp_bound(value, size, negative)?,
    };

    let end = match end {
        None if negative => -1,
        None => size,
        Some(value) => clamp_bound(value, size, negative)?,
    };

    let length = slice_length(start, end, step)?;
    // A nonempty range lies in `0..size`: both ends were clamped there and the
    // last element is strictly before `end`.
    Ok((if length == 0 { 0 } else { start as usize }, length))
}

fn clamp_bound(index: i64, length: i64, negative: bool) -> Result<i64, TensorError> {
    let index = if index < 0 {
        index.checked_add(length).ok_or_else(overflow)?
    } else {
        index
    };

    if index < 0 {
        Ok(if negative { -1 } else { 0 })
    } else if index >= length {
        Ok(if negative {
            length.checked_sub(1).ok_or_else(overflow)?
        } else {
            length
        })
    } else {
        Ok(index)
    }
}

fn slice_length(start: i64, stop: i64, step: i64) -> Result<usize, TensorError> {
    if step > 0 {
        if start >= stop {
            return Ok(0);
        }

        let span = stop
            .checked_sub(start)
            .ok_or_else(overflow)?
            .checked_sub(1)
            .ok_or_else(overflow)?;
        let steps = span.checked_div(step).ok_or_else(overflow)?;

        return fit_len(steps.checked_add(1).ok_or_else(overflow)?);
    }

    if stop >= start {
        return Ok(0);
    }

    let denom = step.checked_neg().ok_or_else(overflow)?;
    let span = start
        .checked_sub(stop)
        .ok_or_else(overflow)?
        .checked_sub(1)
        .ok_or_else(overflow)?;
    let steps = span.checked_div(denom).ok_or_else(overflow)?;

    fit_len(steps.checked_add(1).ok_or_else(overflow)?)
}

fn fit_len(length: i64) -> Result<usize, TensorError> {
    usize::try_from(length).map_err(|_| overflow())
}

fn pick(size: usize, index: i64) -> Result<usize, TensorError> {
    let size =
        i64::try_from(size).map_err(|_| TensorError::index("dimension does not fit an index"))?;

    let wrapped = if index < 0 {
        index
            .checked_add(size)
            .ok_or_else(|| TensorError::index("index is out of range"))?
    } else {
        index
    };

    if wrapped < 0 || wrapped >= size {
        return Err(TensorError::index("index is out of range"));
    }

    Ok(wrapped as usize)
}

fn add_offset(offset: usize, index: usize, stride: isize) -> Result<usize, TensorError> {
    if index == 0 || stride == 0 {
        return Ok(offset);
    }

    let step = isize::try_from(index).map_err(|_| TensorError::layout(OFFSET_OVERFLOWED))?;
    let delta = step
        .checked_mul(stride)
        .ok_or_else(|| TensorError::layout(OFFSET_OVERFLOWED))?;

    offset
        .checked_add_signed(delta)
        .ok_or_else(|| TensorError::layout(OFFSET_OVERFLOWED))
}

fn mul_stride(length: usize, stride: isize) -> Result<isize, TensorError> {
    if length == 0 || stride == 0 {
        return Ok(0);
    }

    let length = i64::try_from(length).map_err(|_| TensorError::layout(OFFSET_OVERFLOWED))?;
    let stride = i64::try_from(stride).map_err(|_| TensorError::layout(OFFSET_OVERFLOWED))?;
    let product = length
        .checked_mul(stride)
        .ok_or_else(|| TensorError::layout(OFFSET_OVERFLOWED))?;
    isize::try_from(product).map_err(|_| TensorError::layout(OFFSET_OVERFLOWED))
}

const OFFSET_OVERFLOWED: &str = "index offset overflowed";

fn overflow() -> TensorError {
    TensorError::new(ErrorKind::Index, "index arithmetic overflowed")
}
