//! Elementwise `maximum`. Distinct from the reduction `max`.

use crate::error::TensorError;
use crate::layout::Layout;
use crate::operation::{
    Arity, DeviceDomain, DtypeDomain, EffectSet, FailureBehavior, InferredOutputs, Operation,
    OperationDomain, OperationIdentity, OperationKey, OperationSpec, OutputAlias, Promotion,
    RankConstraint, TensorSpec,
};
use crate::ops::shared::int::engine::OutputKind;
use crate::ops::shared::int::infer::{Operands, infer_half_float_or_integer_pair};
use crate::ops::shared::predicate::{CPU_DEVICES, REAL_FLOAT_ALL_INT_DTYPES, unit_attrs};
use crate::runtime::RuntimeBuilder;
use crate::tensor::Tensor;

mod backward;
mod kernels;
mod math;
#[cfg(test)]
pub(super) mod tests;

pub(super) use math::{extremum_f64, extremum_slot_f64};

/// Out-of-place broadcast `maximum` (`torch.maximum`).
///
/// Either NaN yields a canonical quiet NaN. An IEEE tie keeps the left operand's bits, including
/// the sign of zero. Equal inputs split the gradient; unordered inputs pass it to both operands.
/// Real, integer and Bool pairs promote normally.
///
/// Applied through [`Tensor::maximum`].
#[derive(Clone, Copy, Debug, Default, Eq, Hash, PartialEq)]
pub struct Maximum;

pub use kernels::cpu::{
    MaximumCpuAvx2Kernel, MaximumCpuAvx512Kernel, MaximumCpuScalarKernel, MaximumCpuSseKernel,
};
pub use kernels::f64::{
    MaximumF64CpuAvx2Kernel, MaximumF64CpuAvx512Kernel, MaximumF64CpuScalarKernel,
    MaximumF64CpuSseKernel,
};
pub use kernels::int::{
    MaximumIntCpuAvx2Kernel, MaximumIntCpuPortableKernel, MaximumIntCpuSseKernel,
};

pub(super) const MAXIMUM: OperationIdentity = OperationIdentity {
    name: "maximum",
    version: "1.0.0",
};

impl Operation for Maximum {
    const FAILURE: FailureBehavior = FailureBehavior::ContentTotal;
    const PROMOTION: Promotion = Promotion::Pairwise;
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
        infer_half_float_or_integer_pair("maximum", inputs, (Operands::Pair, OutputKind::Input))
    }

    fn key(_attributes: &Self::Attributes) -> Option<OperationKey> {
        Some(OperationKey::new([]))
    }
}

pub(crate) fn install_maximum(builder: &mut RuntimeBuilder) -> Result<(), TensorError> {
    builder.register_operation::<Maximum>(OperationSpec {
        identity: MAXIMUM,
        domain: OperationDomain {
            dtypes: DtypeDomain::OneOf(REAL_FLOAT_ALL_INT_DTYPES),
            devices: DeviceDomain::OneOf(CPU_DEVICES),
            ranks: RankConstraint::Any,
        },
        effects: EffectSet::PURE,
        failure: Maximum::FAILURE,
        input_arity: Arity::Exact(2),
        aliases: &[OutputAlias::Fresh],
    })?;

    kernels::cpu::install_kernels(builder)?;
    kernels::f64::install_kernels(builder)?;
    kernels::int::install_int_kernels(builder)?;

    builder.register_differentiation::<Maximum>()
}

impl Tensor {
    /// Out-of-place broadcast elementwise maximum (`torch.maximum`); for the reduction see
    /// [`Tensor::max_dims`].
    ///
    /// Real, integer and Bool operands are supported; complex operands are refused.
    ///
    /// # Errors
    ///
    /// [`ErrorKind::Shape`](crate::ErrorKind::Shape) if the operands do not broadcast;
    /// [`ErrorKind::Dtype`](crate::ErrorKind::Dtype) if the dtype pair is not supported or cannot
    /// be promoted; [`ErrorKind::Device`](crate::ErrorKind::Device) if the operands are on
    /// different devices or on a device the operation does not support.
    pub fn maximum(&self, other: &Tensor) -> Result<Self, TensorError> {
        self.apply_inputs(Maximum, &[other])
    }
}
