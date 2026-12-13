//! Stable `log(exp(self)+exp(other))` on real CPU tensors.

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
#[cfg(test)]
mod tests;

/// Out-of-place broadcast `log(exp(a) + exp(b))` (`torch.logaddexp`).
///
/// Equal infinities return that infinity and either NaN yields a quiet NaN. At equal finite
/// inputs each derivative receives half the gradient. Applied through [`Tensor::logaddexp`].
#[derive(Clone, Copy, Debug, Default, Eq, Hash, PartialEq)]
pub struct LogAddExp;

pub use kernels::cpu::{
    LogAddExpCpuAvx2Kernel, LogAddExpCpuAvx512Kernel, LogAddExpCpuScalarKernel,
    LogAddExpCpuSseKernel,
};
pub use kernels::f64::{
    LogAddExpF64CpuAvx2Kernel, LogAddExpF64CpuAvx512Kernel, LogAddExpF64CpuScalarKernel,
    LogAddExpF64CpuSseKernel,
};
pub use kernels::int::LogAddExpIntCpuPortableKernel;

pub(super) const LOGADDEXP: OperationIdentity = OperationIdentity {
    name: "logaddexp",
    version: "1.0.0",
};

// The numeric table ends with the two complex dtypes, outside this operation's domain.
const REAL_DTYPES: &[crate::dtype::DtypeIdentity] =
    NUMERIC_DTYPES.split_at(NUMERIC_DTYPES.len() - 2).0;

impl Operation for LogAddExp {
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
            .any(|input| crate::ops::shared::complex::dtype(input.dtype).is_some())
        {
            return infer_true_divide("logaddexp", inputs);
        }

        if inputs
            .iter()
            .any(|input| !REAL_DTYPES.contains(&input.dtype))
        {
            return Err(TensorError::new(
                ErrorKind::Dtype,
                "logaddexp requires real operands",
            ));
        }

        infer_true_divide("logaddexp", inputs)
    }

    fn key(_attributes: &Self::Attributes) -> Option<OperationKey> {
        Some(OperationKey::new([]))
    }
}

pub(crate) fn install_logaddexp(builder: &mut RuntimeBuilder) -> Result<(), TensorError> {
    builder.register_operation::<LogAddExp>(OperationSpec {
        identity: LOGADDEXP,
        domain: OperationDomain {
            dtypes: DtypeDomain::OneOf(NUMERIC_DTYPES),
            devices: DeviceDomain::OneOf(CPU_DEVICES),
            ranks: RankConstraint::Any,
        },
        effects: EffectSet::PURE,
        failure: LogAddExp::FAILURE,
        input_arity: Arity::Exact(2),
        aliases: &[OutputAlias::Fresh],
    })?;
    kernels::cpu::install_kernels(builder)?;
    kernels::f64::install_kernels(builder)?;
    kernels::int::install_int_kernels(builder)?;
    crate::ops::shared::complex::install::<59>(builder, LOGADDEXP, "logaddexp_complex_cpu")?;
    builder.register_differentiation::<LogAddExp>()
}

impl Tensor {
    /// Numerically stable `log(exp(self) + exp(other))` (`torch.logaddexp`), within 1 ULP of the
    /// exact value for every finite F32 pair, including cancelling pairs near zero.
    ///
    /// Integer and Bool pairs convert to F32, which LibTorch's CPU kernel refuses.
    ///
    /// # Errors
    ///
    /// [`ErrorKind::Shape`] if the operands do not broadcast, [`ErrorKind::Dtype`] if the dtype
    /// pair is unsupported, and [`ErrorKind::Device`] for a device mismatch or a non-CPU operand.
    pub fn logaddexp(&self, other: &Tensor) -> Result<Self, TensorError> {
        self.apply_inputs(LogAddExp, &[other])
    }
}
