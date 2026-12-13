//! Targets (I64/Byte class indices or probabilities) and the optional class weight.

use crate::dtype::DtypeIdentity;
use crate::operation::TensorSpec;
use crate::ops::{
    cross_entropy::kernels::typed_float::{Float, Storage, sum_mapped},
    cross_entropy::kernels::typed_row::Rows,
    cross_entropy::{CrossEntropyOptions, Geometry, logits_dtype, shapes_match},
    shared::canonical::CanonicalFloat,
    shared::span::ReadSpan,
};
use crate::runtime::CPU_DEVICE;
use crate::tensor::Layout;
use crate::{ErrorKind, I64_DTYPE, U8_DTYPE};

/// Checked rows of the loss: every logits axis except the class axis. The shape is not empty.
#[inline]
pub(super) fn row_count(shape: &[usize]) -> Option<usize> {
    if shape.len() == 1 {
        Some(1)
    } else if shape[0] == 0 || shape[2..].contains(&0) {
        Some(0)
    } else {
        shape[2..]
            .iter()
            .try_fold(shape[0], |rows, &extent| rows.checked_mul(extent))
    }
}

/// Size of the class axis. The shape is not empty.
#[inline]
pub(super) fn class_count(shape: &[usize]) -> usize {
    shape[usize::from(shape.len() > 1)]
}

#[inline]
fn is_class_index(dtype: DtypeIdentity) -> bool {
    dtype == I64_DTYPE.identity() || dtype == U8_DTYPE.identity()
}

/// The first reason the operands are refused, shared by inference and kernel selection.
///
/// Probability targets share the logits shape and dtype, as PyTorch requires a floating
/// target of the input's shape; class indices drop the class axis. A class weight is a
/// vector of the logits dtype with one entry per class.
pub(super) fn violation(
    options: &CrossEntropyOptions,
    inputs: &[TensorSpec<&Layout>],
) -> Option<(ErrorKind, &'static str)> {
    let (input, target, weight) = match inputs {
        [input, target] => (input, target, None),
        [input, target, weight] => (input, target, Some(weight)),
        _ => {
            return Some((
                ErrorKind::Shape,
                "cross_entropy requires logits, targets and an optional class weight",
            ));
        }
    };

    if !logits_dtype(input.dtype) {
        return Some((
            ErrorKind::Dtype,
            "cross_entropy requires F32/F64/F16/BF16 logits",
        ));
    }

    let probabilities = target.dtype == input.dtype;
    if !probabilities && !is_class_index(target.dtype) {
        return Some((
            ErrorKind::Dtype,
            "cross_entropy targets are I64 or Byte class indices or probabilities of the logits dtype",
        ));
    }

    if weight.is_some_and(|weight| weight.dtype != input.dtype) {
        return Some((
            ErrorKind::Dtype,
            "cross_entropy class weight must have the logits dtype",
        ));
    }

    if inputs.iter().any(|spec| spec.device != CPU_DEVICE) {
        return Some((ErrorKind::Device, "cross_entropy requires CPU operands"));
    }

    if input.shape().is_empty() {
        return Some((
            ErrorKind::Shape,
            "cross_entropy logits require a class axis",
        ));
    }

    if probabilities && input.shape() != target.shape() {
        // PyTorch reads a floating target of another shape as class indices and refuses its dtype.
        return Some((
            ErrorKind::Dtype,
            "cross_entropy probability targets must have the logits shape",
        ));
    }

    if !probabilities && !shapes_match(input.shape(), target.shape()) {
        return Some((
            ErrorKind::Shape,
            "cross_entropy target shape must remove the class axis",
        ));
    }

    if weight.is_some_and(|weight| weight.shape() != [class_count(input.shape())]) {
        return Some((
            ErrorKind::Shape,
            "cross_entropy class weight must hold one value per class",
        ));
    }

    if probabilities && options.ignore_index() >= 0 {
        return Some((
            ErrorKind::Index,
            "cross_entropy ignore_index must be negative with probability targets",
        ));
    }

    if options.label_smoothing() > 1.0 {
        return Some((ErrorKind::Shape, "label_smoothing must not exceed one"));
    }

    None
}

/// Class indices of either admitted width, read as `i64`.
#[derive(Clone, Copy)]
pub(super) enum Indices<'a> {
    Wide(ReadSpan<'a, i64>),
    Narrow(ReadSpan<'a, u8>),
}

impl Indices<'_> {
    #[inline]
    pub(super) fn get(self, row: usize) -> i64 {
        match self {
            Self::Wide(span) => span.get(row),
            Self::Narrow(span) => i64::from(span.get(row)),
        }
    }
}

/// The realized target operand: one class per row, or one probability per class.
#[derive(Clone, Copy)]
pub(super) enum Targets<'a, S> {
    Index(Indices<'a>),
    Probability(Rows<'a, S>),
}

impl<'a, S: Storage> Targets<'a, S> {
    #[inline]
    pub(super) fn bind(pointer: *const u8, layout: &'a Layout, dtype: DtypeIdentity) -> Self {
        if dtype == I64_DTYPE.identity() {
            Self::Index(Indices::Wide(ReadSpan::new(pointer, layout)))
        } else if dtype == U8_DTYPE.identity() {
            Self::Index(Indices::Narrow(ReadSpan::new(pointer, layout)))
        } else {
            Self::Probability(Rows::new(pointer, layout))
        }
    }

    #[inline]
    pub(super) fn is_probability(self) -> bool {
        matches!(self, Self::Probability(_))
    }

    /// Probability targets never ignore a row.
    #[inline]
    pub(super) fn is_ignored(self, row: usize, ignore_index: i64) -> bool {
        match self {
            Self::Index(indices) => indices.get(row) == ignore_index,
            Self::Probability(_) => false,
        }
    }

    /// Rows that contribute to the loss, after the targets are known to be in range.
    pub(super) fn live_rows(self, ignore_index: i64, rows: usize) -> usize {
        (0..rows)
            .filter(|&row| !self.is_ignored(row, ignore_index))
            .count()
    }

    /// Denominator of the mean reduction.
    ///
    /// Class indices divide by the live rows, or by their summed class weights when a weight
    /// is given. Probability targets divide by the rows, and an empty input has no mean.
    pub(super) fn mean_divisor(
        self,
        weights: ClassWeights<'_, S>,
        (ignore_index, geometry): (i64, Geometry),
    ) -> f64 {
        match self {
            Self::Index(indices) if weights.is_present() => {
                sum_mapped::<S::Float, S::Float>(geometry.rows, |row| {
                    let class = indices.get(row);
                    if class == ignore_index {
                        S::Float::ZERO
                    } else {
                        weights.get(class as usize)
                    }
                })
                .to_f64()
            }
            Self::Index(_) => self.live_rows(ignore_index, geometry.rows) as f64,
            Self::Probability(_) if geometry.classes == 0 || geometry.rows == 0 => f64::NAN,
            Self::Probability(_) => geometry.rows as f64,
        }
    }
}

/// Optional class weight; an absent weight reads as one.
#[derive(Clone, Copy)]
pub(super) struct ClassWeights<'a, S: Storage>(Option<ReadSpan<'a, S>>);

impl<'a, S: Storage> ClassWeights<'a, S> {
    #[inline]
    pub(super) fn bind(weight: Option<(*const u8, &'a Layout)>) -> Self {
        Self(weight.map(|(pointer, layout)| ReadSpan::new(pointer, layout)))
    }

    #[inline]
    pub(super) fn is_present(self) -> bool {
        self.0.is_some()
    }

    #[inline]
    pub(super) fn get(self, class: usize) -> S::Float {
        match self.0 {
            Some(span) => span.get(class).widen(),
            None => S::Float::from_f64(1.0),
        }
    }
}
