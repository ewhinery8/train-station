//! `self + value * t1 * t2`, out of place and in place.
//!
//! The value is a typed scalar ([`AddcmulScalar`]), not a rank-zero tensor. The forward value
//! matches ATen's CPU kernel: `(value * t1) * t2 + self`, with no FMA. Half and BF16 compute that
//! product in f32 and narrow once. An integer wraps to the output width after each multiply and
//! the add. In-place [`Tensor::addcmul_`] is snapshot rebind.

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
use crate::ops::shared::predicate::{CPU_DEVICES, NUMERIC_DTYPES};
use crate::runtime::{CPU_DEVICE, RuntimeBuilder};
use crate::tensor::Tensor;

mod infer;
mod scalar;

pub use kernels::cpu::{
    AddcmulCpuAvx2Kernel, AddcmulCpuAvx512Kernel, AddcmulCpuScalarKernel, AddcmulCpuSseKernel,
};
pub use scalar::AddcmulScalar;

mod backward;
mod forward;
mod kernels;
#[cfg(test)]
mod tests;

pub(super) const ADDCMUL: OperationIdentity = OperationIdentity {
    name: "addcmul",
    version: "1.0.0",
};

/// Out-of-place `addcmul` (`torch.addcmul`): `self + value * t1 * t2`.
///
/// The default `value` is the integer `1`. Applied through [`Tensor::addcmul`] and
/// [`Tensor::addcmul_scaled`].
#[derive(Clone, Copy, Debug)]
pub struct Addcmul {
    value: AddcmulScalar,
}

impl Addcmul {
    /// Builds the operation for `value`.
    #[inline]
    pub const fn new(value: AddcmulScalar) -> Self {
        Self { value }
    }
}

impl PartialEq for Addcmul {
    #[inline]
    fn eq(&self, other: &Self) -> bool {
        self.value == other.value
    }
}

impl Eq for Addcmul {}

impl Hash for Addcmul {
    fn hash<H: Hasher>(&self, state: &mut H) {
        self.value.hash(state);
    }
}

impl Operation for Addcmul {
    const PROMOTION: Promotion = Promotion::Exact;
    const FAILURE: FailureBehavior = FailureBehavior::ContentTotal;
    type Attributes = AddcmulScalar;
    type Output = Tensor;

    #[inline]
    fn attributes(&self) -> &Self::Attributes {
        &self.value
    }

    fn infer(
        value: &Self::Attributes,
        inputs: &[TensorSpec<&Layout>],
    ) -> Result<InferredOutputs, TensorError> {
        let kind = infer::from_specs(inputs, *value)?;
        let layout = infer::output_layout(
            (inputs[0].shape(), inputs[1].shape(), inputs[2].shape()),
            kind,
        )?;

        Ok(InferredOutputs::one(TensorSpec::new(
            kind.dtype().identity(),
            layout,
            CPU_DEVICE,
        )))
    }

    fn key(value: &Self::Attributes) -> Option<OperationKey> {
        let mut bytes = [0; 17];
        let len = value.write_key(&mut bytes);

        Some(OperationKey::new(&bytes[..len]))
    }
}

impl Differentiation for Addcmul {
    const SAVE: SaveRequirements = SaveRequirements::new(SaveSet::all(3), SaveSet::none(1));
    const EDGES: SaveSet = SaveSet::all(3);
    const REQUESTED: Option<RequestedDifferentiation<AddcmulScalar>> =
        Some(RequestedDifferentiation {
            save: backward::gradient::save,
            vjp: backward::gradient::requested,
        });

    fn vjp(
        value: &Self::Attributes,
        saved: &[crate::gradtrack::SavedValue],
        cotangents: &[Tensor],
    ) -> Result<Vec<Tensor>, TensorError> {
        backward::gradient::eager(value, saved, cotangents)
    }
}

pub(crate) fn install_addcmul(builder: &mut RuntimeBuilder) -> Result<(), TensorError> {
    builder.register_operation::<Addcmul>(OperationSpec {
        identity: ADDCMUL,
        domain: OperationDomain {
            dtypes: DtypeDomain::OneOf(NUMERIC_DTYPES),
            devices: DeviceDomain::OneOf(CPU_DEVICES),
            ranks: RankConstraint::Any,
        },
        effects: EffectSet::PURE,
        failure: FailureBehavior::ContentTotal,
        input_arity: Arity::Exact(3),
        aliases: &[OutputAlias::Fresh],
    })?;

    kernels::cpu::install(builder)?;
    builder.register_differentiation::<Addcmul>()
}

impl Tensor {
    /// Out-of-place `self + t1 * t2` (`torch.addcmul` with `value=1`).
    ///
    /// # Errors
    ///
    /// As [`Tensor::addcmul_scaled`].
    #[inline]
    pub fn addcmul(&self, t1: &Tensor, t2: &Tensor) -> Result<Self, TensorError> {
        self.addcmul_scaled(t1, t2, 1i64)
    }

    /// Out-of-place `self + value * t1 * t2` (`torch.addcmul`).
    ///
    /// `value` is an integer, float or complex scalar; see [`AddcmulScalar`] for how it promotes.
    ///
    /// # Errors
    ///
    /// [`ErrorKind::Shape`] if the operands do not broadcast; [`ErrorKind::Dtype`] if the dtypes
    /// are not supported or cannot be promoted; [`ErrorKind::Device`] for a non-CPU operand.
    #[allow(
        clippy::too_many_arguments,
        reason = "addcmul takes self, t1, t2 and the scalar value"
    )]
    pub fn addcmul_scaled(
        &self,
        t1: &Tensor,
        t2: &Tensor,
        value: impl Into<AddcmulScalar>,
    ) -> Result<Self, TensorError> {
        self.apply_inputs(Addcmul::new(value.into()), &[t1, t2])
    }

    /// In-place [`Tensor::addcmul`]: writes the result into `self`.
    ///
    /// # Errors
    ///
    /// As [`Tensor::addcmul_scaled_`].
    #[inline]
    pub fn addcmul_(&mut self, t1: &Tensor, t2: &Tensor) -> Result<(), TensorError> {
        self.addcmul_scaled_(t1, t2, 1i64)
    }

    /// In-place [`Tensor::addcmul_scaled`]: writes the result into `self`.
    ///
    /// # Errors
    ///
    /// As [`Tensor::addcmul_scaled`], plus [`ErrorKind::Shape`] if the result would expand `self`,
    /// [`ErrorKind::Dtype`] if the result does not have `self`'s dtype, and [`ErrorKind::Gradient`]
    /// if `self` is a requires-grad leaf while gradient recording is on. A failed call leaves
    /// `self` unchanged.
    #[allow(
        clippy::too_many_arguments,
        reason = "addcmul_ takes self, t1, t2 and the scalar value"
    )]
    pub fn addcmul_scaled_(
        &mut self,
        t1: &Tensor,
        t2: &Tensor,
        value: impl Into<AddcmulScalar>,
    ) -> Result<(), TensorError> {
        let value = value.into();
        prepare_inplace(self, t1, t2, value)?;

        crate::gradtrack::pilot(self)?;
        let result = self.addcmul_scaled(t1, t2, value)?;

        self.commit_snapshot("addcmul_scaled_", result)
    }
}

#[allow(
    clippy::too_many_arguments,
    reason = "in-place preflight checks self, t1, t2 and the scalar value"
)]
fn prepare_inplace(
    target: &Tensor,
    t1: &Tensor,
    t2: &Tensor,
    value: AddcmulScalar,
) -> Result<(), TensorError> {
    for tensor in [target, t1, t2] {
        if tensor.device().identity() != CPU_DEVICE {
            return Err(TensorError::new(ErrorKind::Device, "addcmul requires cpu"));
        }
    }

    let kind = infer::result_kind(
        [
            (tensor_kind(target)?, target.rank() == 0),
            (tensor_kind(t1)?, t1.rank() == 0),
            (tensor_kind(t2)?, t2.rank() == 0),
        ],
        value,
    )?;

    if kind.dtype().identity() != target.dtype().identity() {
        return Err(TensorError::new(
            ErrorKind::Dtype,
            format!(
                "addcmul_scaled_(): target shape {:?}, dtype {}; first input shape {:?}, dtype {}; second input shape {:?}, dtype {}; computed dtype {}; in-place update cannot change dtype",
                target.shape(),
                target.dtype().name(),
                t1.shape(),
                t1.dtype().name(),
                t2.shape(),
                t2.dtype().name(),
                kind.dtype().name()
            ),
        ));
    }

    let layout = infer::output_layout((target.shape(), t1.shape(), t2.shape()), kind)
        .map_err(|error| TensorError::new(error.kind(), format!(
            "addcmul_scaled_(): target shape {:?}; first input shape {:?}; second input shape {:?}; {}",
            target.shape(), t1.shape(), t2.shape(), error.message()
        )))?;

    if layout.shape() != target.shape() {
        return Err(TensorError::new(
            ErrorKind::Shape,
            format!(
                "addcmul_scaled_(): target shape {:?}; first input shape {:?}; second input shape {:?}; result shape {:?}; in-place update cannot expand the target",
                target.shape(),
                t1.shape(),
                t2.shape(),
                layout.shape()
            ),
        ));
    }

    Ok(())
}

fn tensor_kind(tensor: &Tensor) -> Result<NumericKind, TensorError> {
    NumericKind::from_identity(tensor.dtype().identity())
        .ok_or_else(|| TensorError::new(ErrorKind::Dtype, "addcmul requires a numeric dtype"))
}
