//! Cumulative sum. The axis is a sequential scan; other axes use the team.

use crate::error::{ErrorKind, TensorError};
use crate::gradtrack::{Differentiation, SaveRequirements, SaveSet, SavedValue};
use crate::layout::Layout;
use crate::operation::{Operation, OperationIdentity, OperationKey, TensorSpec};
use crate::ops::shared::unary::owner::{UnaryMessages, install_registered_over};
use crate::runtime::RuntimeBuilder;
use crate::tensor::Tensor;

mod reverse;
pub(crate) mod scan;

pub(crate) mod backward;
pub(crate) mod kernels;
#[cfg(test)]
pub(crate) mod tests;

pub use kernels::cpu::{
    CumSumCpuAvx2Kernel, CumSumCpuAvx512Kernel, CumSumCpuScalarKernel, CumSumCpuSseKernel,
    CumSumF64CpuAvx2Kernel, CumSumF64CpuAvx512Kernel, CumSumF64CpuScalarKernel,
    CumSumF64CpuSseKernel,
};

/// Cumulative sum along one axis.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
pub struct CumSum {
    dim: i64,
}

const CUMSUM: OperationIdentity = OperationIdentity {
    name: "cumsum",
    version: "1.0.0",
};

impl CumSum {
    #[inline]
    /// Selects the axis for cumulative sum; negative dimensions wrap at application.
    pub const fn new(dim: isize) -> Self {
        Self { dim: dim as i64 }
    }

    #[inline]
    /// Requested axis, before negative-dimension normalization.
    pub const fn dim(self) -> isize {
        self.dim as isize
    }
}

impl Operation for CumSum {
    const FAILURE: crate::operation::FailureBehavior =
        crate::operation::FailureBehavior::ContentTotal;
    type Attributes = i64;
    type Output = Tensor;

    #[inline]
    fn attributes(&self) -> &Self::Attributes {
        &self.dim
    }

    fn infer(
        attributes: &Self::Attributes,
        inputs: &[TensorSpec<&Layout>],
    ) -> Result<crate::operation::InferredOutputs, TensorError> {
        kernels::wide::infer(
            UnaryMessages {
                shape: "cumsum requires one input",
                dtype: "cumsum requires a real, integer, bool, or complex dtype",
                device: "cumsum requires cpu",
            },
            *attributes,
            inputs,
        )
    }

    fn key(attributes: &Self::Attributes) -> Option<OperationKey> {
        Some(OperationKey::new(attributes.to_le_bytes()))
    }
}

impl Differentiation for CumSum {
    const SAVE: SaveRequirements = SaveRequirements::new(SaveSet::none(1), SaveSet::none(1));
    const EDGES: SaveSet = SaveSet::all(1);

    fn vjp(
        attributes: &Self::Attributes,
        _saved: &[SavedValue],
        cotangents: &[Tensor],
    ) -> Result<Vec<Tensor>, TensorError> {
        let seed = cotangents
            .first()
            .ok_or_else(|| TensorError::new(ErrorKind::Gradient, "cumsum cotangent is missing"))?;
        Ok(vec![backward::adjoint::reverse_cumsum(seed, *attributes)?])
    }
}

pub(crate) fn install_cumsum(builder: &mut RuntimeBuilder) -> Result<(), TensorError> {
    install_registered_over::<CumSum>(builder, (CUMSUM, kernels::wide::DTYPES), install_kernels)
}

fn install_kernels(builder: &mut RuntimeBuilder) -> Result<(), TensorError> {
    crate::ops::shared::attr_unary::register_unary_attr(
        builder,
        CUMSUM,
        crate::ops::shared::attr_unary::UnaryAttrNames {
            scalar: "cumsum_cpu_scalar",
            sse: "cumsum_cpu_sse",
            avx2: "cumsum_cpu_avx2",
            avx512: "cumsum_cpu_avx512",
            version: "1.0.0",
        },
        (
            kernels::cpu::CumSumCpuScalarKernel,
            kernels::cpu::CumSumCpuSseKernel,
            kernels::cpu::CumSumCpuAvx2Kernel,
            kernels::cpu::CumSumCpuAvx512Kernel,
        ),
    )?;
    crate::ops::shared::attr_unary::register_unary_attr_in(
        builder,
        CUMSUM,
        crate::ops::shared::attr_unary::UnaryAttrNames {
            scalar: "cumsum_f64_cpu_scalar",
            sse: "cumsum_f64_cpu_sse",
            avx2: "cumsum_f64_cpu_avx2",
            avx512: "cumsum_f64_cpu_avx512",
            version: "1.0.0",
        },
        crate::ops::shared::drivers::register::PrioritySlot::F64,
        (
            kernels::cpu::CumSumF64CpuScalarKernel,
            kernels::cpu::CumSumF64CpuSseKernel,
            kernels::cpu::CumSumF64CpuAvx2Kernel,
            kernels::cpu::CumSumF64CpuAvx512Kernel,
        ),
    )?;
    kernels::wide::install::<false>(builder, CUMSUM, ("cumsum_int_cpu", "cumsum_complex_cpu"))
}

impl Tensor {
    /// Cumulative sum along an axis, with an optional computation and result dtype.
    ///
    /// An absent dtype keeps today's scan. A requested dtype converts each loaded
    /// element, accumulates in that dtype's carry, and publishes that dtype.
    ///
    /// # Errors
    ///
    /// [`ErrorKind::Index`] when the axis is out of range, or [`ErrorKind::Dtype`],
    /// [`ErrorKind::Device`], or [`ErrorKind::Shape`].
    pub fn cumsum_with(&self, options: &crate::tensor::AxisOptions) -> Result<Self, TensorError> {
        if let Some(dtype) = options.dtype() {
            let axes = crate::ReduceOptions::new([options.dim()], false);
            return crate::ops::sum::kernels::dtyped::apply::<
                { crate::ops::sum::kernels::dtyped::CUMSUM },
            >(self, (&axes, dtype), 0.0);
        }

        self.cumsum(options.dim())
    }

    /// Cumulative sum along `dim` on CPU tensors.
    ///
    /// Real carries use F64 for F32/F64 and F32 for F16/BF16. Complex carries use
    /// `complex128` and round once on store. Bool and integers through 64 bits promote
    /// to I64 and wrap; 128-bit integers keep their width and wrap. An empty axis
    /// writes nothing.
    ///
    /// # Errors
    ///
    /// [`ErrorKind::Index`] when `dim` is out of range, or [`ErrorKind::Dtype`],
    /// [`ErrorKind::Device`], or [`ErrorKind::Shape`].
    pub fn cumsum(&self, dim: isize) -> Result<Self, TensorError> {
        self.apply(CumSum::new(dim))
    }
}
