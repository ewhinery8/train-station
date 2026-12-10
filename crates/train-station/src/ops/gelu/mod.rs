//! `gelu`. `Erf` and `Tanh` are exact attribute variants.

use crate::error::{ErrorKind, TensorError};
use crate::gradtrack::{Differentiation, SaveRequirements, SaveSet, SavedValue};
use crate::operation::{Operation, OperationIdentity, OperationKey};
use crate::ops::shared::adjoint::pointwise::binary_vjp_dtyped;
use crate::ops::shared::attr_unary::{UnaryAttrNames, register_unary_attr, register_unary_attr_in};
use crate::ops::shared::drivers::run::PrioritySlot;
use crate::ops::shared::predicate::REAL_FLOAT_DTYPES;
use crate::ops::shared::unary::owner::{
    UnaryMessages, infer_unary_float_integer, install_registered_over,
};
use crate::runtime::RuntimeBuilder;
use crate::tensor::Tensor;

use kernels::cpu::GeluGrad;

/// Which GELU approximation the kernel evaluates.
///
/// `Erf` is `0.5 * x * (1 + erf(x / sqrt(2)))`. `Tanh` is
/// `0.5 * x * (1 + tanh(sqrt(2/pi) * (x + 0.044715 * x^3)))`. Both are evaluated in the
/// equivalent cancellation-free forms `x * Phi(x)` and `x * sigma(2u)` (see `math_gelu`).
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
pub enum GeluApproximation {
    /// Gaussian error-function definition.
    Erf,
    /// Hyperbolic-tangent approximation with the documented cubic term.
    Tanh,
}

/// Out-of-place GELU. The approximation is an operation attribute.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
pub struct Gelu {
    approximate: GeluApproximation,
}

pub use kernels::cpu::f64_kernels::{
    GeluF64CpuAvx2Kernel, GeluF64CpuAvx512Kernel, GeluF64CpuScalarKernel, GeluF64CpuSseKernel,
};
pub use kernels::cpu::{
    GeluCpuAvx2Kernel, GeluCpuAvx512Kernel, GeluCpuScalarKernel, GeluCpuSseKernel,
};

const GELU: OperationIdentity = OperationIdentity {
    name: "gelu",
    version: "1.0.0",
};

impl Gelu {
    #[inline]
    /// Selects the GELU formula evaluated by the operation.
    pub const fn new(approximate: GeluApproximation) -> Self {
        Self { approximate }
    }

    #[inline]
    /// Formula selected for the forward and derivative operations.
    pub const fn approximate(self) -> GeluApproximation {
        self.approximate
    }
}

impl Operation for Gelu {
    const FAILURE: crate::operation::FailureBehavior =
        crate::operation::FailureBehavior::ContentTotal;
    type Attributes = GeluApproximation;
    type Output = Tensor;

    #[inline]
    fn attributes(&self) -> &Self::Attributes {
        &self.approximate
    }

    fn infer(
        _attributes: &Self::Attributes,
        inputs: &[crate::operation::TensorSpec<&crate::layout::Layout>],
    ) -> Result<crate::operation::InferredOutputs, TensorError> {
        infer_unary_float_integer(
            UnaryMessages {
                shape: "gelu requires one input",
                dtype: "gelu requires a real floating dtype",
                device: "gelu requires cpu",
            },
            (REAL_FLOAT_DTYPES, 0),
            inputs,
        )
    }

    fn key(attributes: &Self::Attributes) -> Option<OperationKey> {
        let tag = match attributes {
            GeluApproximation::Erf => 0u8,
            GeluApproximation::Tanh => 1u8,
        };
        Some(OperationKey::new([tag]))
    }
}

impl Differentiation for Gelu {
    const SAVE: SaveRequirements = SaveRequirements::new(SaveSet::all(1), SaveSet::none(1));
    const EDGES: SaveSet = SaveSet::all(1);

    fn vjp(
        attributes: &Self::Attributes,
        saved: &[SavedValue],
        cotangents: &[Tensor],
    ) -> Result<Vec<Tensor>, TensorError> {
        let seed = cotangents
            .first()
            .ok_or_else(|| TensorError::new(ErrorKind::Gradient, "gelu cotangent is missing"))?;
        let input = saved[0].tensor()?;

        Ok(vec![binary_vjp_dtyped(
            GeluGrad {
                approximate: *attributes,
            },
            seed,
            &input,
        )?])
    }
}

pub(crate) fn install_gelu(builder: &mut RuntimeBuilder) -> Result<(), TensorError> {
    install_registered_over::<Gelu>(builder, (GELU, REAL_FLOAT_DTYPES), install_kernels)
}

fn install_kernels(builder: &mut RuntimeBuilder) -> Result<(), TensorError> {
    register_unary_attr(
        builder,
        GELU,
        UnaryAttrNames {
            scalar: "gelu_cpu_scalar",
            sse: "gelu_cpu_sse",
            avx2: "gelu_cpu_avx2",
            avx512: "gelu_cpu_avx512",
            version: "1.0.0",
        },
        (
            kernels::cpu::GeluCpuScalarKernel,
            kernels::cpu::GeluCpuSseKernel,
            kernels::cpu::GeluCpuAvx2Kernel,
            kernels::cpu::GeluCpuAvx512Kernel,
        ),
    )?;

    register_unary_attr_in(
        builder,
        GELU,
        UnaryAttrNames {
            scalar: "gelu_f64_cpu_scalar",
            sse: "gelu_f64_cpu_sse",
            avx2: "gelu_f64_cpu_avx2",
            avx512: "gelu_f64_cpu_avx512",
            version: "1.0.0",
        },
        PrioritySlot::F64,
        (
            kernels::cpu::f64_kernels::GeluF64CpuScalarKernel,
            kernels::cpu::f64_kernels::GeluF64CpuSseKernel,
            kernels::cpu::f64_kernels::GeluF64CpuAvx2Kernel,
            kernels::cpu::f64_kernels::GeluF64CpuAvx512Kernel,
        ),
    )
}

impl Tensor {
    /// Out-of-place GELU (`gelu`; F32, F64, F16 and BF16 CPU).
    ///
    /// # Errors
    ///
    /// [`ErrorKind::Dtype`], [`ErrorKind::Device`], or [`ErrorKind::Shape`].
    pub fn gelu(&self, approximate: GeluApproximation) -> Result<Self, TensorError> {
        self.apply(Gelu::new(approximate))
    }

    /// Snapshot in-place GELU. The target does not expand.
    ///
    /// # Errors
    ///
    /// [`ErrorKind::Dtype`], [`ErrorKind::Device`], or [`ErrorKind::Shape`].
    pub fn gelu_(&mut self, approximate: GeluApproximation) -> Result<(), TensorError> {
        crate::gradtrack::pilot(self)?;
        let result = self.gelu(approximate)?;
        self.commit_snapshot("gelu_", result)
    }
}

mod kernels;
#[cfg(test)]
mod tests;
