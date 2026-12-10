//! Broadcast `atan2` on real CPU tensors (`self` is y, `other` is x).

use crate::error::{ErrorKind, TensorError};
use crate::layout::Layout;
use crate::operation::{
    Arity, DeviceDomain, DtypeDomain, EffectSet, FailureBehavior, InferredOutputs, Operation,
    OperationDomain, OperationIdentity, OperationKey, OperationSpec, OutputAlias, Promotion,
    RankConstraint, TensorSpec,
};
use crate::ops::shared::broadcast::infer_true_divide;
use crate::ops::shared::predicate::{CPU_DEVICES, NUMERIC_DTYPES, unit_attrs};
use crate::runtime::RuntimeBuilder;
use crate::tensor::Tensor;

mod backward;
mod kernels;
mod math;
#[cfg(test)]
mod tests;

/// Out-of-place broadcast `atan2(y, x)`.
///
/// C99 Annex F specials are values, including signed-zero quadrants. An empty
/// axis broadcasts: shape `0` with `1` yields `0`.
#[derive(Clone, Copy, Debug, Default, Eq, Hash, PartialEq)]
pub struct Atan2;

pub use kernels::cpu::{
    Atan2CpuAvx2Kernel, Atan2CpuAvx512Kernel, Atan2CpuScalarKernel, Atan2CpuSseKernel,
};
pub use kernels::f64::{
    Atan2F64CpuAvx2Kernel, Atan2F64CpuAvx512Kernel, Atan2F64CpuScalarKernel, Atan2F64CpuSseKernel,
};
pub use kernels::int::Atan2IntCpuPortableKernel;

pub(super) const ATAN2: OperationIdentity = OperationIdentity {
    name: "atan2",
    version: "1.0.0",
};

// The numeric table ends with the two complex dtypes, which atan2 refuses.
const REAL_DTYPES: &[crate::dtype::DtypeIdentity] =
    NUMERIC_DTYPES.split_at(NUMERIC_DTYPES.len() - 2).0;

impl Operation for Atan2 {
    const FAILURE: FailureBehavior = FailureBehavior::ContentTotal;
    const PROMOTION: Promotion = Promotion::PairwiseQuotient;
    type Attributes = ();
    type Output = Tensor;

    #[inline]
    fn attributes(&self) -> &Self::Attributes {
        unit_attrs()
    }

    fn infer(
        _attributes: &Self::Attributes,
        inputs: &[TensorSpec<&Layout>],
    ) -> Result<InferredOutputs, TensorError> {
        if inputs
            .iter()
            .any(|input| !REAL_DTYPES.contains(&input.dtype))
        {
            return Err(TensorError::new(
                ErrorKind::Dtype,
                "atan2 requires real operands",
            ));
        }

        infer_true_divide("atan2", inputs)
    }

    fn key(_attributes: &Self::Attributes) -> Option<OperationKey> {
        Some(OperationKey::new([]))
    }
}

pub(crate) fn install_atan2(builder: &mut RuntimeBuilder) -> Result<(), TensorError> {
    builder.register_operation::<Atan2>(OperationSpec {
        identity: ATAN2,
        domain: OperationDomain {
            dtypes: DtypeDomain::OneOf(REAL_DTYPES),
            devices: DeviceDomain::OneOf(CPU_DEVICES),
            ranks: RankConstraint::Any,
        },
        effects: EffectSet::PURE,
        failure: Atan2::FAILURE,
        input_arity: Arity::Exact(2),
        aliases: &[OutputAlias::Fresh],
    })?;

    kernels::cpu::install_kernels(builder)?;
    kernels::f64::install_kernels(builder)?;
    kernels::int::install_int_kernels(builder)?;
    builder.register_differentiation::<Atan2>()
}

impl Tensor {
    /// Out-of-place broadcast `atan2` (`torch.atan2`: `self` is y, `other` is x).
    ///
    /// # Errors
    ///
    /// [`crate::ErrorKind::Dtype`], [`crate::ErrorKind::Device`], or [`crate::ErrorKind::Shape`].
    pub fn atan2(&self, other: &Tensor) -> Result<Self, TensorError> {
        self.apply_inputs(Atan2, &[other])
    }

    /// Snapshot in-place `atan2_`. `other` may broadcast; this handle does not expand.
    ///
    /// # Errors
    ///
    /// [`crate::ErrorKind::Dtype`], [`crate::ErrorKind::Device`], or [`crate::ErrorKind::Shape`].
    pub fn atan2_(&mut self, other: &Tensor) -> Result<(), TensorError> {
        crate::gradtrack::pilot(self)?;
        let result = self.atan2(other)?;
        self.commit_snapshot("atan2_", result)
    }
}
