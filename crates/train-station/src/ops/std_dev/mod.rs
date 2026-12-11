//! Standard deviation. `sqrt` of variance, in the same pass.

use super::var::{VarOptions, infer_moment};
use crate::error::TensorError;
use crate::gradtrack::{Differentiation, SaveRequirements, SaveSet, SavedValue};
use crate::operation::{Operation, OperationIdentity, OperationKey};
use crate::ops::shared::attr_unary::{UnaryAttrNames, register_unary_attr};
use crate::runtime::RuntimeBuilder;
use crate::tensor::Tensor;

mod kernels;

pub use kernels::cpu::{StdCpuAvx2Kernel, StdCpuAvx512Kernel, StdCpuScalarKernel, StdCpuSseKernel};

const STD: OperationIdentity = OperationIdentity {
    name: "std",
    version: "1.0.0",
};

/// Standard deviation along the axes in [`VarOptions`] (`torch.std`).
#[derive(Clone, Debug, Eq, PartialEq, Hash)]
pub struct Std {
    options: VarOptions,
}

impl Std {
    #[inline]
    /// Standard deviation with the axes, correction and keep-dimension flag in `options`.
    pub fn new(options: VarOptions) -> Self {
        Self { options }
    }

    #[inline]
    /// The options this operation was built with.
    pub const fn options(&self) -> &VarOptions {
        &self.options
    }
}

impl Operation for Std {
    const FAILURE: crate::operation::FailureBehavior =
        crate::operation::FailureBehavior::ContentTotal;
    type Attributes = VarOptions;
    type Output = Tensor;

    #[inline]
    fn attributes(&self) -> &Self::Attributes {
        &self.options
    }

    fn infer(
        attributes: &Self::Attributes,
        inputs: &[crate::operation::TensorSpec<&crate::layout::Layout>],
    ) -> Result<crate::operation::InferredOutputs, TensorError> {
        infer_moment("std", attributes, inputs)
    }

    fn key(attributes: &Self::Attributes) -> Option<OperationKey> {
        Some(OperationKey::new(attributes.encode()))
    }
}

impl Differentiation for Std {
    const SAVE: SaveRequirements = SaveRequirements::new(SaveSet::all(1), SaveSet::all(1));
    const EDGES: SaveSet = SaveSet::all(1);
    const REQUESTED: Option<crate::gradtrack::RequestedDifferentiation<VarOptions>> =
        Some(super::var::moment_requested::<true>());

    fn vjp(
        attributes: &Self::Attributes,
        saved: &[SavedValue],
        cotangents: &[Tensor],
    ) -> Result<Vec<Tensor>, TensorError> {
        super::var::backward_std(attributes, saved, cotangents)
    }
}

pub(crate) fn install_std(builder: &mut RuntimeBuilder) -> Result<(), TensorError> {
    crate::ops::shared::unary::owner::install_registered_over::<Std>(
        builder,
        (STD, crate::ops::var::MOMENT_DTYPES),
        install_kernels,
    )
}

fn install_kernels(builder: &mut RuntimeBuilder) -> Result<(), TensorError> {
    crate::ops::var::install_complex(
        builder,
        crate::ops::var::ComplexKernel {
            operation: STD,
            name: "std_complex_cpu",
            sqrt: true,
        },
    )?;
    register_unary_attr(
        builder,
        STD,
        UnaryAttrNames {
            scalar: "std_cpu_scalar",
            sse: "std_cpu_sse",
            avx2: "std_cpu_avx2",
            avx512: "std_cpu_avx512",
            version: "1.0.0",
        },
        (
            kernels::cpu::StdCpuScalarKernel,
            kernels::cpu::StdCpuSseKernel,
            kernels::cpu::StdCpuAvx2Kernel,
            kernels::cpu::StdCpuAvx512Kernel,
        ),
    )
}

impl Tensor {
    /// Sample standard deviation of every element (`torch.std`, correction 1).
    ///
    /// # Errors
    ///
    /// As for [`Self::std_dims`].
    pub fn std(&self) -> Result<Self, TensorError> {
        self.std_dims(&VarOptions::new([], false, 1))
    }

    /// Sample standard deviation along one axis (`torch.std` with `dim`, correction 1).
    ///
    /// Use [`Self::std_dims`] to choose the axes and the correction.
    ///
    /// # Errors
    ///
    /// As for [`Self::std_dims`].
    pub fn std_dim(&self, dim: isize, keepdim: bool) -> Result<Self, TensorError> {
        self.std_dims(&VarOptions::new([dim], keepdim, 1))
    }

    /// Standard deviation along the axes in `options` (`torch.std`).
    ///
    /// Defined for real floating dtypes. F64 computes in F64; half computes in F32 and rounds once
    /// to the input dtype. The square root of the variance is taken before the half rounding, so a
    /// half variance cannot overflow in between. With `n` elements per reduced lane,
    /// `n <= correction` gives +Inf for a positive sum of squares and NaN otherwise. The gradient
    /// is the variance gradient of `grad / (2 * std)`, where `grad` is the incoming gradient, and
    /// zero where `std` is zero. It is therefore NaN at `n == correction` over a spread lane and
    /// zero when `n < correction`.
    ///
    /// # Errors
    ///
    /// [`ErrorKind::Index`](crate::ErrorKind::Index) for an axis outside the rank.
    /// [`ErrorKind::Shape`](crate::ErrorKind::Shape) for a duplicate axis.
    /// [`ErrorKind::Dtype`](crate::ErrorKind::Dtype) or
    /// [`ErrorKind::Device`](crate::ErrorKind::Device) for an unsupported dtype or device.
    pub fn std_dims(&self, options: &VarOptions) -> Result<Self, TensorError> {
        self.apply(Std::new(options.clone()))
    }
}
