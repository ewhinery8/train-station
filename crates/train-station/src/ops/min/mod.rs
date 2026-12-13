//! Minimum along named axes. Ties and NaNs keep the first row-major value.
//!
//! Backward splits the cotangent across ties, as in `amin`. Forward retains
//! the first NaN payload and signed zero for configuration-independent results.

mod output;
mod overload;
mod real;
mod scatter;
mod tiles;

pub(crate) use backward::gradient::extreme_vjp;
pub(crate) use overload::install_max_overloads;
pub use overload::{
    MaxAllCpuScalarKernel, MaxAllIntCpuAvx2Kernel, MaxAllIntCpuSseKernel, MaxDimCpuScalarKernel,
    MaxDimIntCpuAvx2Kernel, MaxDimIntCpuSseKernel, MinAllCpuScalarKernel, MinAllIntCpuAvx2Kernel,
    MinAllIntCpuSseKernel, MinDimCpuScalarKernel, MinDimIntCpuAvx2Kernel, MinDimIntCpuSseKernel,
};
pub(crate) use real::{
    execute_index, execute_real_extreme, extreme_configurations, infer_real_arg,
    infer_real_extreme, matches_real_index, matches_real_output,
};

pub(crate) use kernels::lanes::{lane_width, scan_independent, scan_packed};

use crate::error::TensorError;
use crate::gradtrack::{Differentiation, SaveRequirements, SaveSet, SavedValue};
use crate::kernel::{KernelCall, KernelOutcome};
use crate::layout::Layout;
use crate::operation::{
    FailureBehavior, InferredOutputs, Operation, OperationIdentity, OperationKey, TensorSpec,
};
use crate::ops::shared::attr_unary::UnaryAttrNames;
use crate::ops::shared::predicate::REAL_FLOAT_ALL_INT_DTYPES;
use crate::ops::shared::reduction::ReduceOptions;
use crate::ops::shared::reduction::family::{first_cotangent, install_reduction};
use crate::ops::shared::row_walk::impl_reduction_kernels;
use crate::ops::shared::simd::Isa;
use crate::runtime::RuntimeBuilder;
use crate::tensor::Tensor;

/// Minimum along the axes in [`ReduceOptions`] (`torch.amin`).
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct Min {
    options: ReduceOptions,
}

/// CPU scalar kernel for [`Min`].
#[derive(Clone, Copy, Debug, Default, Eq, Hash, PartialEq)]
pub struct MinCpuScalarKernel;

/// AVX-512 entry for [`Min`]. The body is the same indexed scan as the scalar kernel.
#[derive(Clone, Copy, Debug, Default, Eq, Hash, PartialEq)]
pub struct MinCpuAvx512Kernel;

/// AVX2 entry for [`Min`].
#[derive(Clone, Copy, Debug, Default, Eq, Hash, PartialEq)]
pub struct MinCpuAvx2Kernel;

/// SSE2 entry for [`Min`].
#[derive(Clone, Copy, Debug, Default, Eq, Hash, PartialEq)]
pub struct MinCpuSseKernel;

const MIN: OperationIdentity = OperationIdentity {
    name: "min",
    version: "1.0.0",
};

impl Min {
    #[inline]
    /// The minimum reduction with the axes, keep-dimension flag and dtype in `options`.
    pub fn new(options: ReduceOptions) -> Self {
        Self { options }
    }

    #[inline]
    /// The options this operation was built with.
    pub const fn options(&self) -> &ReduceOptions {
        &self.options
    }
}

impl Operation for Min {
    const FAILURE: FailureBehavior = FailureBehavior::ContentTotal;
    type Attributes = ReduceOptions;
    type Output = Tensor;

    #[inline]
    fn attributes(&self) -> &Self::Attributes {
        &self.options
    }

    fn infer(
        attributes: &Self::Attributes,
        inputs: &[TensorSpec<&Layout>],
    ) -> Result<InferredOutputs, TensorError> {
        infer_real_extreme("min", attributes, inputs)
    }

    fn key(attributes: &Self::Attributes) -> Option<OperationKey> {
        Some(OperationKey::new(attributes.encode()))
    }
}

impl Differentiation for Min {
    const SAVE: SaveRequirements = SaveRequirements::new(SaveSet::all(1), SaveSet::none(1));
    const EDGES: SaveSet = SaveSet::all(1);

    fn vjp(
        attributes: &Self::Attributes,
        saved: &[SavedValue],
        cotangents: &[Tensor],
    ) -> Result<Vec<Tensor>, TensorError> {
        let cotangent = first_cotangent(cotangents, "min")?;
        let input = saved[0].tensor()?;
        extreme_vjp((cotangent, &input), attributes, true).map(|grad| vec![grad])
    }
}

fn run_min(
    attributes: &ReduceOptions,
    call: &mut KernelCall<'_>,
    isa: Option<Isa>,
) -> Result<KernelOutcome, TensorError> {
    execute_real_extreme(call, attributes, (true, isa))?;
    Ok(KernelOutcome::Ready)
}

impl_reduction_kernels!(
    with_isa ReduceOptions,
    matches_real_output,
    extreme_configurations,
    run_min,
    MinCpuScalarKernel,
    MinCpuSseKernel,
    MinCpuAvx2Kernel,
    MinCpuAvx512Kernel
);

pub(crate) fn install_min(builder: &mut RuntimeBuilder) -> Result<(), TensorError> {
    install_reduction::<Min>(
        builder,
        MIN,
        REAL_FLOAT_ALL_INT_DTYPES,
        UnaryAttrNames {
            scalar: "min_cpu_scalar",
            sse: "min_cpu_sse",
            avx2: "min_cpu_avx2",
            avx512: "min_cpu_avx512",
            version: "1.0.0",
        },
        (
            MinCpuScalarKernel,
            MinCpuSseKernel,
            MinCpuAvx2Kernel,
            MinCpuAvx512Kernel,
        ),
    )?;
    overload::install::<true>(builder)
}

impl Tensor {
    /// Minimum along the axes in `options` (`torch.amin`).
    ///
    /// Empty `dims` reduces every axis. An empty reduced domain is an error because the minimum has
    /// no identity; a zero-element output over a non-empty reduced extent succeeds. Ties, including
    /// signed zero, keep the first value in row-major order of the reduced axes, and the first
    /// NaN's bits are the result. The gradient splits the incoming gradient across ties. A dtype in
    /// `options` is rejected.
    ///
    /// # Errors
    ///
    /// [`ErrorKind::Execution`](crate::ErrorKind::Execution) for an empty reduced domain.
    /// [`ErrorKind::Index`](crate::ErrorKind::Index) for an axis outside the rank.
    /// [`ErrorKind::Shape`](crate::ErrorKind::Shape) for a duplicate axis.
    /// [`ErrorKind::Dtype`](crate::ErrorKind::Dtype) for an unsupported dtype or a dtype in
    /// `options`, [`ErrorKind::Device`](crate::ErrorKind::Device) for a non-CPU device.
    pub fn min_dims(&self, options: &ReduceOptions) -> Result<Self, TensorError> {
        options.require_no_dtype("min")?;
        self.apply(Min::new(options.clone()))
    }
}

mod backward;
mod kernels;
#[cfg(test)]
mod tests;
