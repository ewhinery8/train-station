//! `start + weight * (end - start)`, with the symmetric form when `|weight| >= 0.5`.
//!
//! The scalar weight is a typed value ([`LerpScalar`]), not a rank-zero tensor. A tensor weight
//! is the third input and broadcasts with `start` and `end`. The forward value matches ATen's
//! scalar `lerp`: `|weight| < 0.5` (complex: real² + imag² < 0.25) uses
//! `start + weight * (end - start)`; every other weight uses
//! `end - (end - start) * (1 - weight)`. Each step rounds once. There is no FMA. Half and BF16
//! compute in f32 and narrow once. In-place [`Tensor::lerp_`] is snapshot rebind.
//!
//! Integer and Bool tensors are refused. A complex scalar weight promotes a real float to the
//! matching complex width.

use std::hash::{Hash, Hasher};

use crate::dtype::NumericKind;
use crate::error::{ErrorKind, TensorError};
use crate::gradtrack::{Differentiation, RequestedDifferentiation, SaveRequirements, SaveSet};
use crate::layout::Layout;
use crate::operation::{
    Arity, DeviceDomain, DtypeDomain, EffectSet, FailureBehavior, InferredOutputs, Operation,
    OperationDomain, OperationIdentity, OperationKey, OperationSpec, OutputAlias, Promotion,
    RankConstraint, TensorSpec,
};
use crate::ops::shared::predicate::{CPU_DEVICES, REAL_FLOAT_COMPLEX_DTYPES};
use crate::runtime::{CPU_DEVICE, RuntimeBuilder};
use crate::tensor::Tensor;

mod formula;
mod infer;
mod scalar;

pub use kernels::cpu::{
    LerpCpuAvx2Kernel, LerpCpuAvx512Kernel, LerpCpuScalarKernel, LerpCpuSseKernel,
};
pub use scalar::{LerpScalar, LerpWeight};

mod backward;
mod forward;
mod kernels;
#[cfg(test)]
mod tests;

pub(super) const LERP: OperationIdentity = OperationIdentity {
    name: "lerp",
    version: "1.0.0",
};

/// Out-of-place linear interpolation `self + weight * (end - self)` (`torch.lerp`).
///
/// Applied through [`Tensor::lerp`] and [`Tensor::lerp_tensor`].
#[derive(Clone, Copy, Debug)]
pub struct Lerp {
    weight: LerpWeight,
}

impl Lerp {
    /// Builds the operation for `weight`, a scalar or a tensor third operand.
    #[inline]
    pub const fn new(weight: LerpWeight) -> Self {
        Self { weight }
    }
}

impl PartialEq for Lerp {
    #[inline]
    fn eq(&self, other: &Self) -> bool {
        self.weight == other.weight
    }
}

impl Eq for Lerp {}

impl Hash for Lerp {
    fn hash<H: Hasher>(&self, state: &mut H) {
        self.weight.hash(state);
    }
}

impl Operation for Lerp {
    const PROMOTION: Promotion = Promotion::Exact;
    const FAILURE: FailureBehavior = FailureBehavior::ContentTotal;
    type Attributes = LerpWeight;
    type Output = Tensor;

    #[inline]
    fn attributes(&self) -> &Self::Attributes {
        &self.weight
    }

    fn infer(
        weight: &Self::Attributes,
        inputs: &[TensorSpec<&Layout>],
    ) -> Result<InferredOutputs, TensorError> {
        let kind = infer::from_specs(inputs, *weight)?;
        let weight_shape = matches!(weight, LerpWeight::Tensor).then(|| inputs[2].shape());
        let layout =
            infer::output_layout((inputs[0].shape(), inputs[1].shape(), weight_shape), kind)?;

        Ok(InferredOutputs::one(TensorSpec::new(
            kind.dtype().identity(),
            layout,
            CPU_DEVICE,
        )))
    }

    fn key(weight: &Self::Attributes) -> Option<OperationKey> {
        let mut bytes = [0; 18];
        let len = weight.write_key(&mut bytes);
        Some(OperationKey::new(&bytes[..len]))
    }
}

impl Differentiation for Lerp {
    const SAVE: SaveRequirements = SaveRequirements::new(SaveSet::all(3), SaveSet::none(1));
    const EDGES: SaveSet = SaveSet::all(3);
    const REQUESTED: Option<RequestedDifferentiation<LerpWeight>> =
        Some(RequestedDifferentiation {
            save: backward::gradient::save,
            vjp: backward::gradient::requested,
        });

    fn vjp(
        weight: &Self::Attributes,
        saved: &[crate::gradtrack::SavedValue],
        cotangents: &[Tensor],
    ) -> Result<Vec<Tensor>, TensorError> {
        backward::gradient::eager(weight, saved, cotangents)
    }
}

pub(crate) fn install_lerp(builder: &mut RuntimeBuilder) -> Result<(), TensorError> {
    builder.register_operation::<Lerp>(OperationSpec {
        identity: LERP,
        domain: OperationDomain {
            dtypes: DtypeDomain::OneOf(REAL_FLOAT_COMPLEX_DTYPES),
            devices: DeviceDomain::OneOf(CPU_DEVICES),
            ranks: RankConstraint::Any,
        },
        effects: EffectSet::PURE,
        failure: FailureBehavior::ContentTotal,
        input_arity: Arity::AtLeast(2),
        aliases: &[OutputAlias::Fresh],
    })?;
    kernels::cpu::install(builder)?;
    builder.register_differentiation::<Lerp>()
}

impl Tensor {
    /// Linear interpolation `self + weight * (end - self)` toward `end` by a scalar `weight`
    /// (`torch.lerp`).
    ///
    /// # Errors
    ///
    /// [`ErrorKind::Shape`] if the operands do not broadcast; [`ErrorKind::Dtype`] if the dtypes
    /// are not supported or cannot be promoted; [`ErrorKind::Device`] for a non-CPU operand.
    pub fn lerp(&self, end: &Tensor, weight: impl Into<LerpScalar>) -> Result<Self, TensorError> {
        self.apply_inputs(Lerp::new(LerpWeight::Scalar(weight.into())), &[end])
    }

    /// Linear interpolation toward `end` by a tensor `weight` (`torch.lerp`).
    ///
    /// # Errors
    ///
    /// As [`Tensor::lerp`].
    pub fn lerp_tensor(&self, end: &Tensor, weight: &Tensor) -> Result<Self, TensorError> {
        self.apply_inputs(Lerp::new(LerpWeight::Tensor), &[end, weight])
    }

    /// In-place [`Tensor::lerp`]: writes the result into `self`.
    ///
    /// # Errors
    ///
    /// As [`Tensor::lerp`], plus [`ErrorKind::Shape`] if the result would expand `self`,
    /// [`ErrorKind::Dtype`] if the result does not have `self`'s dtype, and [`ErrorKind::Gradient`]
    /// if `self` is a requires-grad leaf while gradient recording is on. A failed call leaves
    /// `self` unchanged.
    pub fn lerp_(
        &mut self,
        end: &Tensor,
        weight: impl Into<LerpScalar>,
    ) -> Result<(), TensorError> {
        let weight = LerpWeight::Scalar(weight.into());
        prepare_inplace("lerp_", self, end, weight, None)?;
        crate::gradtrack::pilot(self)?;

        let result = self.apply_inputs(Lerp::new(weight), &[end])?;
        self.commit_snapshot("lerp_", result)
    }

    /// In-place [`Tensor::lerp_tensor`]: writes the result into `self`.
    ///
    /// # Errors
    ///
    /// As [`Tensor::lerp_`].
    pub fn lerp_tensor_(&mut self, end: &Tensor, weight: &Tensor) -> Result<(), TensorError> {
        prepare_inplace("lerp_tensor_", self, end, LerpWeight::Tensor, Some(weight))?;
        crate::gradtrack::pilot(self)?;
        let result = self.apply_inputs(Lerp::new(LerpWeight::Tensor), &[end, weight])?;
        self.commit_snapshot("lerp_tensor_", result)
    }
}

#[allow(
    clippy::too_many_arguments,
    reason = "in-place preflight checks the target, end, scalar weight and tensor weight"
)]
fn prepare_inplace(
    operation: &str,
    target: &Tensor,
    end: &Tensor,
    weight: LerpWeight,
    weight_tensor: Option<&Tensor>,
) -> Result<(), TensorError> {
    if target.device().identity() != CPU_DEVICE || end.device().identity() != CPU_DEVICE {
        return Err(TensorError::new(ErrorKind::Device, "lerp requires cpu"));
    }
    if let Some(weight) = weight_tensor
        && weight.device().identity() != CPU_DEVICE
    {
        return Err(TensorError::new(ErrorKind::Device, "lerp requires cpu"));
    }

    let weight_kind = weight_tensor
        .map(|tensor| Ok((tensor_kind(tensor)?, tensor.rank() == 0)))
        .transpose()?;
    let kind = infer::forward_kind(tensor_kind(target)?, tensor_kind(end)?, weight, weight_kind)?;

    if kind.dtype().identity() != target.dtype().identity() {
        return Err(TensorError::new(
            ErrorKind::Dtype,
            format!(
                "{operation}(): target shape {:?}, dtype {}; end shape {:?}, dtype {}; weight {weight:?}, tensor dtype {:?}; computed dtype {}; in-place update cannot change dtype",
                target.shape(),
                target.dtype().name(),
                end.shape(),
                end.dtype().name(),
                weight_tensor.map(|tensor| tensor.dtype().name()),
                kind.dtype().name()
            ),
        ));
    }

    let layout = infer::output_layout(
        (
            target.shape(),
            end.shape(),
            weight_tensor.map(Tensor::shape),
        ),
        kind,
    )
    .map_err(|error| {
        TensorError::new(
            error.kind(),
            format!(
                "{operation}(): target shape {:?}; end shape {:?}; weight shape {:?}; {}",
                target.shape(),
                end.shape(),
                weight_tensor.map(Tensor::shape),
                error.message()
            ),
        )
    })?;

    if layout.shape() != target.shape() {
        return Err(TensorError::new(
            ErrorKind::Shape,
            format!(
                "{operation}(): target shape {:?}; end shape {:?}; weight shape {:?}; result shape {:?}; in-place update cannot expand the target",
                target.shape(),
                end.shape(),
                weight_tensor.map(Tensor::shape),
                layout.shape()
            ),
        ));
    }

    Ok(())
}

fn tensor_kind(tensor: &Tensor) -> Result<NumericKind, TensorError> {
    NumericKind::from_identity(tensor.dtype().identity()).ok_or_else(|| {
        TensorError::new(
            ErrorKind::Dtype,
            "lerp requires a floating or complex dtype",
        )
    })
}
