//! Stateless cross entropy with compact row normalizers.
//!
//! Targets are I64 or Byte class indices, or probabilities of the logits shape; an optional
//! class weight follows PyTorch's `weight` (summed target weights normalize the index mean;
//! the probability mean divides by the row count).
//! Half probability targets retain the composite's published half log-probabilities,
//! smoothed targets and products; reductions accumulate in F32 and publish half before
//! mean division. The logits adjoint consumes those half log-probabilities.
//!
//! Unweighted half class-index losses preserve the pinned half log-softmax/NLL boundaries:
//! canonical F32 exp sums and their logarithms publish to half before log probabilities;
//! NLL reductions use the fixed half cascade, and backward uses half log probabilities and
//! cotangents. This one row definition is independent of ISA, workers and spatial placement.
//! Mean NLL uses its stored half total weight; smoothing divides by the I64 live-row count
//! converted to F32, without a half count boundary, in both forward and reverse arithmetic.
//! The pinned spatial-axis native path instead retains F32 normalizers; its verified F16
//! spatial conflict has a separate source-bound validation target.

use crate::gradtrack::{
    Differentiation, RequestedDifferentiation, SaveKind, SaveRequirements, SaveSet, SavedOrigin,
    SavedOriginKind, SavedValue,
};
use crate::operation::{
    Arity, DeviceDomain, DtypeDomain, EffectSet, InferredOutputs, Operation, OperationDomain,
    OperationIdentity, OperationKey, OperationSpec, OutputAlias, RankConstraint, TensorSpec,
};
use crate::runtime::CPU_DEVICE;
use crate::tensor::Layout;
use crate::{
    BF16_DTYPE, F16_DTYPE, F32_DTYPE, F64_DTYPE, I64_DTYPE, RuntimeBuilder, Tensor, TensorError,
    U8_DTYPE,
};

mod backward;
mod operand;
mod row;

pub use kernels::cpu::{
    CrossEntropyCpuAvx2Kernel, CrossEntropyCpuAvx512Kernel, CrossEntropyCpuScalarKernel,
    CrossEntropyCpuSseKernel,
};
mod kernels;
#[cfg(test)]
mod tests;

/// How per-target losses are reduced to the cross-entropy result.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq, Hash)]
pub enum LossReduction {
    /// Return each target's loss without reducing.
    None = 0,
    /// Sum the target losses.
    Sum = 2,
    #[default]
    /// Average the target losses: over the targets that are not ignored for class indices (their
    /// summed weight when weighted), over the rows for probabilities.
    Mean = 1,
}

/// Options of [`Tensor::cross_entropy_with`]; the defaults match
/// `torch.nn.functional.cross_entropy` (mean reduction, `ignore_index` -100, no label smoothing).
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
pub struct CrossEntropyOptions {
    reduction: LossReduction,
    ignore_index: i64,
    smoothing_bits: u64,
}

impl Default for CrossEntropyOptions {
    #[inline]
    fn default() -> Self {
        Self::new()
    }
}

impl CrossEntropyOptions {
    #[inline]
    /// Mean reduction, ignored index -100 and no label smoothing.
    pub const fn new() -> Self {
        Self {
            reduction: LossReduction::Mean,
            ignore_index: -100,
            smoothing_bits: 0.0f64.to_bits(),
        }
    }

    #[inline]
    /// How per-target losses are reduced.
    pub const fn reduction(self) -> LossReduction {
        self.reduction
    }

    #[inline]
    /// Class-index target value excluded from the loss.
    pub const fn ignore_index(self) -> i64 {
        self.ignore_index
    }

    #[inline]
    /// Weight of the uniform distribution mixed into the target (label smoothing).
    pub const fn label_smoothing(self) -> f64 {
        f64::from_bits(self.smoothing_bits)
    }

    #[inline]
    /// Sets how per-target losses are reduced.
    pub const fn with_reduction(mut self, reduction: LossReduction) -> Self {
        self.reduction = reduction;
        self
    }

    #[inline]
    /// Sets the class-index target value that is excluded from the loss.
    pub const fn with_ignore_index(mut self, ignore_index: i64) -> Self {
        self.ignore_index = ignore_index;
        self
    }

    #[inline]
    /// Sets the label-smoothing weight. Applying the options rejects a value above one.
    pub const fn with_label_smoothing(mut self, smoothing: f64) -> Self {
        self.smoothing_bits = smoothing.to_bits();
        self
    }

    #[inline]
    pub(super) fn coefficients(self, classes: usize) -> (f32, f32) {
        let smoothing = self.label_smoothing();
        if smoothing > 0.0 {
            (
                (1.0 - smoothing) as f32,
                (smoothing / classes as f64) as f32,
            )
        } else {
            (1.0, 0.0)
        }
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
pub(super) struct CrossEntropy(CrossEntropyOptions);

pub(super) const IDENTITY: OperationIdentity = OperationIdentity {
    name: "cross_entropy",
    version: "1.0.0",
};
const DTYPES: &[crate::dtype::DtypeIdentity] = &[
    F32_DTYPE.identity(),
    F64_DTYPE.identity(),
    F16_DTYPE.identity(),
    BF16_DTYPE.identity(),
    I64_DTYPE.identity(),
    U8_DTYPE.identity(),
];

fn logits_dtype(dtype: crate::dtype::DtypeIdentity) -> bool {
    DTYPES[..4].contains(&dtype)
}

fn statistics_dtype(dtype: crate::dtype::DtypeIdentity) -> &'static crate::Dtype {
    if dtype == F64_DTYPE.identity() {
        &F64_DTYPE
    } else {
        &F32_DTYPE
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
pub(super) struct Geometry {
    pub classes: usize,
    pub spatial: usize,
    pub rows: usize,
}

impl Geometry {
    pub(super) fn bound(shape: &[usize], rows: usize) -> Self {
        Self {
            classes: shape[usize::from(shape.len() > 1)],
            spatial: if shape.len() > 2 && rows > 0 {
                shape[2..].iter().product()
            } else {
                1
            },
            rows,
        }
    }

    #[inline]
    pub(super) fn index(self, row: usize, class: usize) -> usize {
        (row / self.spatial * self.classes + class) * self.spatial + row % self.spatial
    }
}

fn shapes_match(input: &[usize], target: &[usize]) -> bool {
    if input.is_empty() {
        return false;
    }
    if input.len() == 1 {
        return target.is_empty();
    }
    target.len() + 1 == input.len() && target[0] == input[0] && target[1..] == input[2..]
}

/// Shape of the unreduced loss: the logits shape without its class axis.
fn loss_shape(logits: &[usize]) -> Vec<usize> {
    if logits.len() == 1 {
        Vec::new()
    } else {
        [&logits[..1], &logits[2..]].concat()
    }
}

impl Operation for CrossEntropy {
    type Attributes = CrossEntropyOptions;
    type Output = (Tensor, Tensor);
    #[inline]
    fn attributes(&self) -> &Self::Attributes {
        &self.0
    }

    fn infer(
        options: &Self::Attributes,
        inputs: &[TensorSpec<&Layout>],
    ) -> Result<InferredOutputs, TensorError> {
        if let Some((kind, message)) = operand::violation(options, inputs) {
            return Err(TensorError::new(kind, message));
        }

        let input = &inputs[0];
        let rows = operand::row_count(input.shape())
            .ok_or_else(|| TensorError::shape("cross_entropy loss row count overflowed"))?;

        // Class indices already have the unreduced shape. Only probability targets drop an axis.
        let probability_shape = (options.reduction == LossReduction::None
            && inputs[1].dtype == input.dtype)
            .then(|| loss_shape(input.shape()));
        let shape: &[usize] = if options.reduction != LossReduction::None {
            &[]
        } else if let Some(shape) = probability_shape.as_deref() {
            shape
        } else {
            inputs[1].shape()
        };
        let element_bytes = input.layout.element_stride();
        let statistics = statistics_dtype(input.dtype);

        Ok(InferredOutputs::two(
            TensorSpec::new(
                input.dtype,
                Layout::from_shape(shape, element_bytes)?,
                CPU_DEVICE,
            ),
            TensorSpec::new(
                statistics.identity(),
                Layout::from_shape(&[rows, 2], statistics.element_stride())?,
                CPU_DEVICE,
            ),
        ))
    }

    fn key(options: &Self::Attributes) -> Option<OperationKey> {
        let mut bytes = [0u8; 17];
        bytes[0] = options.reduction as u8;
        bytes[1..9].copy_from_slice(&options.ignore_index.to_le_bytes());
        bytes[9..].copy_from_slice(&options.smoothing_bits.to_le_bytes());

        Some(OperationKey::new(bytes))
    }
}

impl Differentiation for CrossEntropy {
    const SAVE: SaveRequirements = SaveRequirements::new(SaveSet::all(3), SaveSet::from_bits(2, 2));
    const EDGES: SaveSet = SaveSet::all(3);
    const REQUESTED: Option<RequestedDifferentiation<Self::Attributes>> =
        Some(RequestedDifferentiation {
            save: |_, demand, origin: SavedOrigin| {
                if demand.is_empty() {
                    return SaveKind::None;
                }
                match (origin.kind(), origin.ordinal()) {
                    (SavedOriginKind::Input, 0) => SaveKind::Tensor,
                    (SavedOriginKind::Input, 1) if demand.contains(0) || demand.contains(2) => {
                        SaveKind::Tensor
                    }
                    (SavedOriginKind::Input, 2) if demand.contains(0) || demand.contains(1) => {
                        SaveKind::Tensor
                    }
                    (SavedOriginKind::Output, 1) if demand.contains(0) => SaveKind::Tensor,
                    _ => SaveKind::None,
                }
            },
            vjp: backward::requested,
        });
    fn vjp(
        options: &Self::Attributes,
        saved: &[SavedValue],
        cotangents: &[Tensor],
    ) -> Result<Vec<Tensor>, TensorError> {
        backward::run(*options, saved, cotangents)
    }
}

pub(crate) fn install(builder: &mut RuntimeBuilder) -> Result<(), TensorError> {
    builder.register_operation::<CrossEntropy>(OperationSpec {
        identity: IDENTITY,
        domain: OperationDomain {
            dtypes: DtypeDomain::OneOf(DTYPES),
            devices: DeviceDomain::OneOf(crate::ops::shared::predicate::CPU_DEVICES),
            ranks: RankConstraint::Any,
        },
        effects: EffectSet::PURE,
        failure: CrossEntropy::FAILURE,
        input_arity: Arity::AtLeast(2),
        aliases: &[OutputAlias::Fresh, OutputAlias::Fresh],
    })?;

    kernels::cpu::install(builder)?;
    builder.register_differentiation::<CrossEntropy>()
}

impl Tensor {
    /// Mean cross entropy of floating CPU logits against class indices or probabilities
    /// (`torch.nn.functional.cross_entropy`).
    ///
    /// Equivalent to [`Self::cross_entropy_with`] with [`CrossEntropyOptions::new`].
    ///
    /// # Errors
    ///
    /// As [`Self::cross_entropy_with`].
    pub fn cross_entropy(&self, target: &Tensor) -> Result<Self, TensorError> {
        self.cross_entropy_with(target, CrossEntropyOptions::new())
    }

    /// Cross entropy with the reduction, ignored index and label smoothing of `options`
    /// (`torch.nn.functional.cross_entropy`).
    ///
    /// `target` holds I64 or Byte class indices without the class axis, or probabilities of
    /// the logits shape and dtype (a negative `ignore_index` is then required). Negative or
    /// NaN smoothing behaves as no smoothing, as in LibTorch. Logits and probability targets
    /// receive gradients; class-index targets do not.
    ///
    /// # Errors
    ///
    /// [`ErrorKind::Shape`](crate::ErrorKind::Shape) if the target does not match the logits or the
    /// smoothing is above one. [`ErrorKind::Dtype`](crate::ErrorKind::Dtype) or
    /// [`ErrorKind::Device`](crate::ErrorKind::Device) for an unsupported dtype or device.
    /// [`ErrorKind::Index`](crate::ErrorKind::Index) for a class index outside the class range or a
    /// non-negative `ignore_index` with probability targets.
    pub fn cross_entropy_with(
        &self,
        target: &Tensor,
        options: CrossEntropyOptions,
    ) -> Result<Self, TensorError> {
        let (output, _) = self.apply_inputs(CrossEntropy(options), &[target])?;
        Ok(output)
    }

    /// Cross entropy with per-class `weight` and the default [`CrossEntropyOptions`]
    /// (`torch.nn.functional.cross_entropy` with `weight`).
    ///
    /// # Errors
    ///
    /// As [`Self::cross_entropy_weighted_with`].
    pub fn cross_entropy_weighted(
        &self,
        target: &Tensor,
        weight: &Tensor,
    ) -> Result<Self, TensorError> {
        self.cross_entropy_weighted_with(target, weight, CrossEntropyOptions::new())
    }

    /// As [`Self::cross_entropy_with`], scaled by a per-class `weight` of the logits dtype
    /// (`torch.nn.functional.cross_entropy` with `weight`).
    ///
    /// The mean divides by the summed weights of the targets that are not ignored (class
    /// indices) or by the number of rows (probabilities), as PyTorch's `weight` does.
    /// Probability targets also differentiate the weight. With class indices, a weight
    /// requiring gradients is refused while gradient recording is enabled, as in PyTorch.
    ///
    /// # Errors
    ///
    /// As [`Self::cross_entropy_with`]; [`ErrorKind::Shape`](crate::ErrorKind::Shape) if `weight`
    /// is not one value per class; [`ErrorKind::Gradient`](crate::ErrorKind::Gradient) for a
    /// tracked `weight` with class-index targets while gradient recording is on.
    #[allow(clippy::too_many_arguments)] // Logits, target, class weight and options form the operation.
    pub fn cross_entropy_weighted_with(
        &self,
        target: &Tensor,
        weight: &Tensor,
        options: CrossEntropyOptions,
    ) -> Result<Self, TensorError> {
        if (target.dtype().identity() == I64_DTYPE.identity()
            || target.dtype().identity() == U8_DTYPE.identity())
            && crate::gradtrack::is_highball()
            && weight.track().is_some()
        {
            return Err(TensorError::new(
                crate::ErrorKind::Gradient,
                "cross_entropy with class indices cannot differentiate the class weight",
            ));
        }

        let (output, _) = self.apply_inputs(CrossEntropy(options), &[target, weight])?;
        Ok(output)
    }
}
