//! Axis set for sum, product, mean, min, and max.
//!
//! Empty `dims` reduces every axis. Negative axes wrap once. Duplicates and
//! out-of-range axes fail before any kernel runs. An empty reduced domain
//! (published outputs, reduced extent 0) is not the same as an output that
//! publishes nothing.

use crate::dtype::F32_DTYPE;
use crate::error::{ErrorKind, TensorError};
use crate::kernel::{
    ConfigurationQuery, ConfigurationSet, IsaLane, KernelSignature, reduction_tree_chunks,
};
use crate::layout::{Layout, wrap_dim};
use crate::runtime::CPU_DEVICE;
use crate::tensor::Tensor;

pub use crate::ops::sum::ReduceOptions;

/// Normalized axes and output shape for one input.
#[derive(Clone, Debug, Eq, PartialEq)]
pub(crate) struct Reduction {
    reduced: Box<[usize]>,
    kept: Box<[usize]>,
    output_shape: Box<[usize]>,
    reduced_extent: usize,
    output_count: usize,
    keepdim: bool,
}

impl Reduction {
    /// Normalize `options` against `shape`.
    ///
    /// # Errors
    ///
    /// [`ErrorKind::Index`] for an axis outside the rank, [`ErrorKind::Shape`]
    /// for a duplicate axis or a size that overflows.
    pub(crate) fn prepare(shape: &[usize], options: &ReduceOptions) -> Result<Self, TensorError> {
        if shape.is_empty() {
            return scalar_plan(options);
        }

        let reduced = normalize_axes(shape.len(), options.dims())?;
        let kept: Box<[usize]> = (0..shape.len())
            .filter(|axis| !reduced.contains(axis))
            .collect();
        let output_shape = output_shape(shape, (&reduced, &kept), options.keepdim);
        let output_count = checked_product(output_shape.iter().copied())?;

        // No reduced elements are visited when there are no output rows. Preserve
        // zero versus nonzero domains without rejecting an unaddressed product.
        let reduced_extent = if output_count == 0 {
            reduced
                .iter()
                .fold(1usize, |extent, axis| extent.saturating_mul(shape[*axis]))
        } else {
            checked_product(reduced.iter().map(|axis| shape[*axis]))?
        };

        Ok(Self {
            reduced,
            kept,
            output_shape,
            reduced_extent,
            output_count,
            keepdim: options.keepdim,
        })
    }

    #[inline]
    pub(crate) fn reduced(&self) -> &[usize] {
        &self.reduced
    }

    #[inline]
    pub(crate) fn kept(&self) -> &[usize] {
        &self.kept
    }

    #[inline]
    pub(crate) fn output_shape(&self) -> &[usize] {
        &self.output_shape
    }

    /// Product of reduced axes, saturated when no outputs are published.
    #[inline]
    pub(crate) const fn reduced_extent(&self) -> usize {
        self.reduced_extent
    }

    #[inline]
    pub(crate) const fn output_count(&self) -> usize {
        self.output_count
    }

    #[inline]
    pub(crate) const fn keepdim(&self) -> bool {
        self.keepdim
    }

    /// Published outputs whose reduced extent is 0.
    #[inline]
    pub(crate) const fn empty_domain(&self) -> bool {
        self.output_count > 0 && self.reduced_extent == 0
    }

    /// Reduced axes are the contiguous trailing suffix of a packed row-major input.
    #[inline]
    pub(crate) fn packed_suffix(&self, layout: &Layout) -> bool {
        if !layout.is_contiguous() {
            return false;
        }

        let rank = layout.rank();
        let count = self.reduced.len();
        count == 0
            || self
                .reduced
                .iter()
                .enumerate()
                .all(|(index, axis)| *axis == rank - count + index)
    }

    /// Adjacent output rows that are contiguous in the packed input at each reduced step.
    #[inline]
    pub(crate) fn inner_rows(&self, layout: &Layout) -> usize {
        if !layout.is_contiguous() || self.reduced.len() != 1 {
            return 1;
        }
        layout.shape()[self.reduced[0] + 1..].iter().product()
    }

    /// Byte offset of reduced step `step` inside output row `row`.
    #[inline]
    pub(crate) fn element_offset(&self, layout: &Layout, index: (usize, usize)) -> usize {
        let (row, step) = index;
        if self.packed_suffix(layout) {
            let linear = row.wrapping_mul(self.reduced_extent).wrapping_add(step);
            return layout
                .byte_offset()
                .wrapping_add(linear.wrapping_mul(layout.element_stride()));
        }

        let strides = layout.byte_strides();
        let shape = layout.shape();
        let mut offset = layout.byte_offset();
        offset = apply_index(offset, step, (shape, strides, &self.reduced));

        apply_index(offset, row, (shape, strides, &self.kept))
    }
}

fn scalar_plan(options: &ReduceOptions) -> Result<Reduction, TensorError> {
    let mut seen = false;

    for dim in options.dims() {
        wrap_dim(*dim, 0)?;
        if seen {
            return Err(duplicate());
        }
        seen = true;
    }

    Ok(Reduction {
        reduced: Box::new([]),
        kept: Box::new([]),
        output_shape: Box::new([]),
        reduced_extent: 1,
        output_count: 1,
        keepdim: options.keepdim,
    })
}

fn normalize_axes(rank: usize, dims: &[isize]) -> Result<Box<[usize]>, TensorError> {
    if dims.is_empty() {
        return Ok((0..rank).collect());
    }

    let mut reduced = Vec::with_capacity(dims.len());
    for dim in dims {
        let axis = wrap_dim(*dim, rank)?;
        if reduced.contains(&axis) {
            return Err(duplicate());
        }
        reduced.push(axis);
    }

    reduced.sort_unstable();
    Ok(reduced.into())
}

fn output_shape(shape: &[usize], axes: (&[usize], &[usize]), keepdim: bool) -> Box<[usize]> {
    let (reduced, kept) = axes;
    if keepdim {
        let mut out = shape.to_vec();
        for axis in reduced {
            out[*axis] = 1;
        }
        return out.into();
    }

    kept.iter().map(|axis| shape[*axis]).collect()
}

fn apply_index(mut offset: usize, index: usize, place: (&[usize], &[isize], &[usize])) -> usize {
    let (shape, strides, axes) = place;

    let mut rest = index;
    for &axis in axes.iter().rev() {
        let dim = shape[axis];
        let coord = if dim == 0 { 0 } else { rest % dim };
        rest /= dim.max(1);
        offset = offset.wrapping_add_signed((coord as isize).wrapping_mul(strides[axis]));
    }

    offset
}

fn checked_product(mut dims: impl Iterator<Item = usize>) -> Result<usize, TensorError> {
    match dims.try_fold(1usize, |acc, dim| acc.checked_mul(dim)) {
        Some(product) => Ok(product),
        None if dims.any(|extent| extent == 0) => Ok(0),
        None => Err(TensorError::new(
            ErrorKind::Shape,
            "reduction size overflowed",
        )),
    }
}

fn duplicate() -> TensorError {
    TensorError::new(ErrorKind::Shape, "duplicate reduction dimension")
}

/// True when `signature` is one F32 CPU input and the contiguous F32 output of `options`.
pub(crate) fn matches_output(options: &ReduceOptions, signature: KernelSignature<'_>) -> bool {
    if super::half_reduce::supports(options, signature) {
        return true;
    }

    let KernelSignature {
        inputs, outputs, ..
    } = signature;
    if inputs.len() != 1 || outputs.len() != 1 {
        return false;
    }
    if inputs
        .iter()
        .chain(outputs.iter())
        .any(|spec| spec.dtype != F32_DTYPE.identity() || spec.device != CPU_DEVICE)
    {
        return false;
    }

    let Ok(plan) = Reduction::prepare(inputs[0].layout.shape(), options) else {
        return false;
    };

    let output = &outputs[0].layout;
    output.shape() == plan.output_shape()
        && output.is_contiguous()
        && output.element_stride() == F32_DTYPE.element_stride()
}

/// Configurations of a reduction kernel: the canonical-tree chunk set for the reduced extent.
///
/// The extent is that of the first input under `options`, or 0 when there is no input or the
/// reduction does not prepare.
#[inline]
pub(crate) fn reduction_extent_configurations(
    options: &ReduceOptions,
    query: ConfigurationQuery<'_>,
    lane: IsaLane,
) -> ConfigurationSet {
    let extent = query
        .signature()
        .inputs
        .first()
        .and_then(|input| Reduction::prepare(input.layout.shape(), options).ok())
        .map(|plan| plan.reduced_extent())
        .unwrap_or(0);
    reduction_tree_chunks(query, lane, extent)
}

/// Unsqueeze dropped axes, then expand the cotangent onto `input_shape`.
///
/// The result is a view of `cotangent` unless a later caller multiplies it.
pub(crate) fn broadcast_cotangent(
    cotangent: &Tensor,
    plan: &Reduction,
    input_shape: &[usize],
) -> Result<Tensor, TensorError> {
    let mut view = cotangent.clone();
    if !plan.keepdim() {
        for &axis in &plan.reduced {
            view = view.unsqueeze(axis as isize)?;
        }
    }
    if view.shape() == input_shape {
        Ok(view)
    } else {
        view.expand(input_shape)
    }
}

/// First-tie choice. `minimum` selects the lesser finite value.
///
/// A NaN beats every finite value. The earlier index wins ties, including
/// signed zero, and wins when both values are NaN.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
pub(crate) struct Winner {
    pub bits: u32,
    pub index: usize,
}

#[inline]
pub(crate) fn better(minimum: bool, left: Winner, right: Winner) -> Winner {
    let left_value = f32::from_bits(left.bits);
    let right_value = f32::from_bits(right.bits);
    if left_value.is_nan() && right_value.is_nan() {
        return if left.index <= right.index {
            left
        } else {
            right
        };
    }

    if left_value.is_nan() {
        return left;
    }
    if right_value.is_nan() {
        return right;
    }

    let take_right = if minimum {
        right_value < left_value
    } else {
        right_value > left_value
    };

    if take_right {
        return right;
    }

    let take_left = if minimum {
        left_value < right_value
    } else {
        left_value > right_value
    };

    if take_left || left.index <= right.index {
        left
    } else {
        right
    }
}

pub(crate) mod arg;
pub(crate) mod extreme;
pub(crate) mod family;
pub(crate) mod mask;
pub(crate) mod rows;
#[cfg(test)]
mod tests;
