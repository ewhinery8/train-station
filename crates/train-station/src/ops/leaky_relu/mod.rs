//! `leaky_relu`. The slope is an exact f64 attribute, not a tensor.

use crate::dtype::F64_DTYPE;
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

use kernels::cpu::LeakyReluGrad;

/// Out-of-place leaky ReLU (`torch.nn.functional.leaky_relu`) on F32, F64, F16 and BF16 CPU
/// tensors.
///
/// `x > 0` keeps `x`; otherwise the result is `negative_slope * x`. The derivative at 0 is the
/// slope. F64 keeps the slope's precision; F32 and half dtypes convert it to F32. The slope is
/// a scalar and has no gradient. Applied through [`Tensor::leaky_relu`] and
/// [`Tensor::leaky_relu_`].
#[derive(Clone, Copy, Debug)]
pub struct LeakyRelu {
    negative_slope: f64,
}

pub use kernels::cpu::f64_kernels::{
    LeakyReluF64CpuAvx2Kernel, LeakyReluF64CpuAvx512Kernel, LeakyReluF64CpuScalarKernel,
    LeakyReluF64CpuSseKernel,
};
pub use kernels::cpu::{
    LeakyReluCpuAvx2Kernel, LeakyReluCpuAvx512Kernel, LeakyReluCpuScalarKernel,
    LeakyReluCpuSseKernel,
};

const LEAKY_RELU: OperationIdentity = OperationIdentity {
    name: "leaky_relu",
    version: "1.0.0",
};

impl LeakyRelu {
    #[inline]
    /// Uses `negative_slope` as the multiplier on the nonpositive branch.
    pub fn new(negative_slope: impl Into<f64>) -> Self {
        Self {
            negative_slope: negative_slope.into(),
        }
    }

    #[inline]
    /// Multiplier used on the nonpositive branch.
    pub const fn negative_slope(self) -> f64 {
        self.negative_slope
    }
}

impl PartialEq for LeakyRelu {
    #[inline]
    fn eq(&self, other: &Self) -> bool {
        self.negative_slope.to_bits() == other.negative_slope.to_bits()
    }
}

impl Eq for LeakyRelu {}

impl std::hash::Hash for LeakyRelu {
    fn hash<H: std::hash::Hasher>(&self, state: &mut H) {
        self.negative_slope.to_bits().hash(state);
    }
}

impl Operation for LeakyRelu {
    const FAILURE: crate::operation::FailureBehavior =
        crate::operation::FailureBehavior::ContentTotal;
    type Attributes = f64;
    type Output = Tensor;

    #[inline]
    fn attributes(&self) -> &Self::Attributes {
        &self.negative_slope
    }

    fn infer(
        attributes: &Self::Attributes,
        inputs: &[crate::operation::TensorSpec<&crate::layout::Layout>],
    ) -> Result<crate::operation::InferredOutputs, TensorError> {
        let inferred = infer_unary_float_integer(
            UnaryMessages {
                shape: "leaky_relu requires one input",
                dtype: "leaky_relu requires a real floating dtype",
                device: "leaky_relu requires cpu",
            },
            (REAL_FLOAT_DTYPES, 0),
            inputs,
        )?;

        // ATen converts the scalar to double for F64 and to float for F32/half.
        if inputs[0].dtype != F64_DTYPE.identity()
            && attributes.is_finite()
            && attributes.abs() > f64::from(f32::MAX)
        {
            return Err(TensorError::new(
                ErrorKind::Dtype,
                "leaky_relu slope is outside the F32 range",
            ));
        }

        Ok(inferred)
    }

    fn key(attributes: &Self::Attributes) -> Option<OperationKey> {
        Some(OperationKey::new(attributes.to_bits().to_le_bytes()))
    }
}

impl Differentiation for LeakyRelu {
    const SAVE: SaveRequirements = SaveRequirements::new(SaveSet::all(1), SaveSet::none(1));
    const EDGES: SaveSet = SaveSet::all(1);

    fn vjp(
        attributes: &Self::Attributes,
        saved: &[SavedValue],
        cotangents: &[Tensor],
    ) -> Result<Vec<Tensor>, TensorError> {
        let seed = cotangents.first().ok_or_else(|| {
            TensorError::new(ErrorKind::Gradient, "leaky_relu cotangent is missing")
        })?;
        let input = saved[0].tensor()?;

        Ok(vec![binary_vjp_dtyped(
            LeakyReluGrad { slope: *attributes },
            seed,
            &input,
        )?])
    }
}

pub(crate) fn install_leaky_relu(builder: &mut RuntimeBuilder) -> Result<(), TensorError> {
    install_registered_over::<LeakyRelu>(builder, (LEAKY_RELU, REAL_FLOAT_DTYPES), install_kernels)
}

fn install_kernels(builder: &mut RuntimeBuilder) -> Result<(), TensorError> {
    register_unary_attr(
        builder,
        LEAKY_RELU,
        UnaryAttrNames {
            scalar: "leaky_relu_cpu_scalar",
            sse: "leaky_relu_cpu_sse",
            avx2: "leaky_relu_cpu_avx2",
            avx512: "leaky_relu_cpu_avx512",
            version: "1.0.0",
        },
        (
            kernels::cpu::LeakyReluCpuScalarKernel,
            kernels::cpu::LeakyReluCpuSseKernel,
            kernels::cpu::LeakyReluCpuAvx2Kernel,
            kernels::cpu::LeakyReluCpuAvx512Kernel,
        ),
    )?;

    register_unary_attr_in(
        builder,
        LEAKY_RELU,
        UnaryAttrNames {
            scalar: "leaky_relu_f64_cpu_scalar",
            sse: "leaky_relu_f64_cpu_sse",
            avx2: "leaky_relu_f64_cpu_avx2",
            avx512: "leaky_relu_f64_cpu_avx512",
            version: "1.0.0",
        },
        PrioritySlot::F64,
        (
            kernels::cpu::f64_kernels::LeakyReluF64CpuScalarKernel,
            kernels::cpu::f64_kernels::LeakyReluF64CpuSseKernel,
            kernels::cpu::f64_kernels::LeakyReluF64CpuAvx2Kernel,
            kernels::cpu::f64_kernels::LeakyReluF64CpuAvx512Kernel,
        ),
    )
}

impl Tensor {
    /// Out-of-place leaky ReLU (`torch.nn.functional.leaky_relu`); see [`LeakyRelu`].
    ///
    /// # Errors
    ///
    /// [`ErrorKind::Dtype`] for an unsupported dtype and [`ErrorKind::Device`] for a non-CPU
    /// tensor.
    pub fn leaky_relu(&self, negative_slope: impl Into<f64>) -> Result<Self, TensorError> {
        self.apply(LeakyRelu::new(negative_slope))
    }

    /// In-place [`Tensor::leaky_relu`]: writes the result into `self`.
    ///
    /// # Errors
    ///
    /// As [`Tensor::leaky_relu`], plus [`ErrorKind::Gradient`] if `self` is a requires-grad leaf
    /// while gradient recording is on. A failed call leaves `self` unchanged.
    pub fn leaky_relu_(&mut self, negative_slope: impl Into<f64>) -> Result<(), TensorError> {
        crate::gradtrack::pilot(self)?;
        let result = self.leaky_relu(negative_slope)?;
        self.commit_snapshot("leaky_relu_", result)
    }
}

mod kernels;
#[cfg(test)]
mod tests;
