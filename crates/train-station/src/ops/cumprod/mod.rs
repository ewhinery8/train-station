//! Cumulative product. The axis is a sequential scan; zeros have a defined VJP.

use crate::error::{ErrorKind, TensorError};
use crate::gradtrack::{Differentiation, SaveRequirements, SaveSet, SavedOrigin, SavedValue};
use crate::layout::Layout;
use crate::operation::{Operation, OperationIdentity, OperationKey, TensorSpec};
use crate::ops::shared::unary::owner::{UnaryMessages, install_registered_over};
use crate::runtime::RuntimeBuilder;
use crate::tensor::Tensor;

mod backward;
mod kernels;
#[cfg(test)]
mod tests;

pub use kernels::cpu::{
    CumProdCpuAvx2Kernel, CumProdCpuAvx512Kernel, CumProdCpuScalarKernel, CumProdCpuSseKernel,
    CumProdF64CpuAvx2Kernel, CumProdF64CpuAvx512Kernel, CumProdF64CpuScalarKernel,
    CumProdF64CpuSseKernel,
};

/// Cumulative product along one axis.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
pub struct CumProd {
    dim: i64,
}

const CUMPROD: OperationIdentity = OperationIdentity {
    name: "cumprod",
    version: "1.0.0",
};

impl CumProd {
    #[inline]
    /// Selects the axis for cumulative product; negative dimensions wrap at application.
    pub const fn new(dim: isize) -> Self {
        Self { dim: dim as i64 }
    }

    #[inline]
    /// Requested axis, before negative-dimension normalization.
    pub const fn dim(self) -> isize {
        self.dim as isize
    }
}

impl Operation for CumProd {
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
        crate::ops::cumsum::kernels::wide::infer(
            UnaryMessages {
                shape: "cumprod requires one input",
                dtype: "cumprod requires a real, integer, bool, or complex dtype",
                device: "cumprod requires cpu",
            },
            *attributes,
            inputs,
        )
    }

    fn key(attributes: &Self::Attributes) -> Option<OperationKey> {
        Some(OperationKey::new(attributes.to_le_bytes()))
    }
}

impl Differentiation for CumProd {
    const SAVE: SaveRequirements = SaveRequirements::new(SaveSet::all(1), SaveSet::all(1));
    const EDGES: SaveSet = SaveSet::all(1);

    fn vjp(
        attributes: &Self::Attributes,
        saved: &[SavedValue],
        cotangents: &[Tensor],
    ) -> Result<Vec<Tensor>, TensorError> {
        let seed = cotangents
            .first()
            .ok_or_else(|| TensorError::new(ErrorKind::Gradient, "cumprod cotangent is missing"))?;
        let input = saved
            .iter()
            .find(|value| value.origin() == SavedOrigin::input(0))
            .ok_or_else(|| TensorError::new(ErrorKind::Gradient, "cumprod input is missing"))?
            .tensor()?;
        let output = saved
            .iter()
            .find(|value| value.origin() == SavedOrigin::output(0))
            .ok_or_else(|| TensorError::new(ErrorKind::Gradient, "cumprod output is missing"))?
            .tensor()?;

        Ok(vec![backward::adjoint::cumprod_vjp(
            seed,
            (&input, &output),
            *attributes,
        )?])
    }
}

pub(crate) fn install_cumprod(builder: &mut RuntimeBuilder) -> Result<(), TensorError> {
    install_registered_over::<CumProd>(
        builder,
        (CUMPROD, crate::ops::cumsum::kernels::wide::DTYPES),
        install_kernels,
    )
}

fn install_kernels(builder: &mut RuntimeBuilder) -> Result<(), TensorError> {
    crate::ops::shared::attr_unary::register_unary_attr(
        builder,
        CUMPROD,
        crate::ops::shared::attr_unary::UnaryAttrNames {
            scalar: "cumprod_cpu_scalar",
            sse: "cumprod_cpu_sse",
            avx2: "cumprod_cpu_avx2",
            avx512: "cumprod_cpu_avx512",
            version: "1.0.0",
        },
        (
            kernels::cpu::CumProdCpuScalarKernel,
            kernels::cpu::CumProdCpuSseKernel,
            kernels::cpu::CumProdCpuAvx2Kernel,
            kernels::cpu::CumProdCpuAvx512Kernel,
        ),
    )?;
    crate::ops::shared::attr_unary::register_unary_attr_in(
        builder,
        CUMPROD,
        crate::ops::shared::attr_unary::UnaryAttrNames {
            scalar: "cumprod_f64_cpu_scalar",
            sse: "cumprod_f64_cpu_sse",
            avx2: "cumprod_f64_cpu_avx2",
            avx512: "cumprod_f64_cpu_avx512",
            version: "1.0.0",
        },
        crate::ops::shared::drivers::register::PrioritySlot::F64,
        (
            kernels::cpu::CumProdF64CpuScalarKernel,
            kernels::cpu::CumProdF64CpuSseKernel,
            kernels::cpu::CumProdF64CpuAvx2Kernel,
            kernels::cpu::CumProdF64CpuAvx512Kernel,
        ),
    )?;
    crate::ops::cumsum::kernels::wide::install::<true>(
        builder,
        CUMPROD,
        ("cumprod_int_cpu", "cumprod_complex_cpu"),
    )
}

impl Tensor {
    /// Cumulative product along an axis, with an optional computation and result dtype.
    ///
    /// An absent dtype keeps today's scan. A requested dtype converts each loaded
    /// element, accumulates in that dtype's carry, and publishes that dtype.
    ///
    /// # Errors
    ///
    /// [`ErrorKind::Index`] when the axis is out of range, or [`ErrorKind::Dtype`],
    /// [`ErrorKind::Device`], or [`ErrorKind::Shape`].
    pub fn cumprod_with(&self, options: &crate::tensor::AxisOptions) -> Result<Self, TensorError> {
        if let Some(dtype) = options.dtype() {
            let axes = crate::ReduceOptions::new([options.dim()], false);
            return crate::ops::sum::kernels::dtyped::apply::<
                { crate::ops::sum::kernels::dtyped::CUMPROD },
            >(self, (&axes, dtype), 0.0);
        }

        self.cumprod(options.dim())
    }

    /// Cumulative product along `dim` on CPU tensors.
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
    pub fn cumprod(&self, dim: isize) -> Result<Self, TensorError> {
        self.apply(CumProd::new(dim))
    }
}
