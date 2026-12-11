//! Elementwise `minimum`. Distinct from the reduction `min`.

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
#[cfg(test)]
mod tests;

/// Out-of-place broadcast `minimum` (`torch.minimum`).
///
/// Either NaN yields a canonical quiet NaN. An IEEE tie keeps the left operand's bits, including
/// the sign of zero. Equal inputs split the gradient; unordered inputs pass it to both operands.
/// Real, integer and Bool pairs promote normally.
///
/// Applied through [`Tensor::minimum`].
#[derive(Clone, Copy, Debug, Default, Eq, Hash, PartialEq)]
pub struct Minimum;

pub use kernels::cpu::{
    MinimumCpuAvx2Kernel, MinimumCpuAvx512Kernel, MinimumCpuScalarKernel, MinimumCpuSseKernel,
};
pub use kernels::f64::{
    MinimumF64CpuAvx2Kernel, MinimumF64CpuAvx512Kernel, MinimumF64CpuScalarKernel,
    MinimumF64CpuSseKernel,
};
pub use kernels::int::{
    MinimumIntCpuAvx2Kernel, MinimumIntCpuPortableKernel, MinimumIntCpuSseKernel,
};

pub(super) const MINIMUM: OperationIdentity = OperationIdentity {
    name: "minimum",
    version: "1.0.0",
};

impl Operation for Minimum {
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
        infer_half_float_or_integer_pair("minimum", inputs, (Operands::Pair, OutputKind::Input))
    }

    fn key(_attributes: &Self::Attributes) -> Option<OperationKey> {
        Some(OperationKey::new([]))
    }
}

pub(crate) fn install_minimum(builder: &mut RuntimeBuilder) -> Result<(), TensorError> {
    builder.register_operation::<Minimum>(OperationSpec {
        identity: MINIMUM,
        domain: OperationDomain {
            dtypes: DtypeDomain::OneOf(REAL_FLOAT_ALL_INT_DTYPES),
            devices: DeviceDomain::OneOf(CPU_DEVICES),
            ranks: RankConstraint::Any,
        },
        effects: EffectSet::PURE,
        failure: Minimum::FAILURE,
        input_arity: Arity::Exact(2),
        aliases: &[OutputAlias::Fresh],
    })?;

    kernels::cpu::install_kernels(builder)?;
    kernels::f64::install_kernels(builder)?;
    kernels::int::install_int_kernels(builder)?;

    builder.register_differentiation::<Minimum>()
}

impl Tensor {
    /// Out-of-place broadcast elementwise minimum (`torch.minimum`); for the reduction see
    /// [`Tensor::min_dims`].
    ///
    /// Real, integer and Bool operands are supported; complex operands are refused.
    ///
    /// # Errors
    ///
    /// [`ErrorKind::Shape`](crate::ErrorKind::Shape) if the operands do not broadcast;
    /// [`ErrorKind::Dtype`](crate::ErrorKind::Dtype) if the dtype pair is not supported or cannot
    /// be promoted; [`ErrorKind::Device`](crate::ErrorKind::Device) if the operands are on
    /// different devices or on a device the operation does not support.
    pub fn minimum(&self, other: &Tensor) -> Result<Self, TensorError> {
        self.apply_inputs(Minimum, &[other])
    }
}
