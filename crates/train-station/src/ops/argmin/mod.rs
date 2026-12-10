//! Index of the minimum along one axis. Ties and NaNs keep the first index.
//!
//! The comparison is [`crate::ops::shared::reduction`] `better`: a NaN beats a
//! finite value, and a tie (including signed zero, or two NaNs) keeps the
//! earlier logical index. That matches PyTorch 2.14 `LessOrNan`. The result
//! is native [`i64`]. The operation is nondifferentiable.

use crate::error::TensorError;
use crate::gradtrack::{Differentiation, SaveRequirements, SaveSet, SavedValue};
use crate::kernel::{KernelCall, KernelOutcome};
use crate::layout::Layout;
use crate::operation::{
    FailureBehavior, InferredOutputs, Operation, OperationIdentity, OperationKey, TensorSpec,
};
use crate::ops::min::{execute_index, extreme_configurations, infer_real_arg, matches_real_index};
use crate::ops::shared::attr_unary::UnaryAttrNames;
use crate::ops::shared::predicate::REAL_FLOAT_ALL_INT_DTYPES;
use crate::ops::shared::reduction::ReduceOptions;
use crate::ops::shared::reduction::family::install_reduction;
use crate::ops::shared::row_walk::impl_reduction_kernels;
use crate::ops::shared::simd::Isa;
use crate::runtime::RuntimeBuilder;
use crate::tensor::Tensor;

/// Index of the minimum along one axis in [`ReduceOptions`].
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct ArgMin {
    options: ReduceOptions,
}

/// CPU scalar kernel for [`ArgMin`].
#[derive(Clone, Copy, Debug, Default, Eq, Hash, PartialEq)]
pub struct ArgMinCpuScalarKernel;

/// AVX-512 entry for [`ArgMin`]. The body is the same indexed scan as the scalar kernel.
#[derive(Clone, Copy, Debug, Default, Eq, Hash, PartialEq)]
pub struct ArgMinCpuAvx512Kernel;

/// AVX2 entry for [`ArgMin`].
#[derive(Clone, Copy, Debug, Default, Eq, Hash, PartialEq)]
pub struct ArgMinCpuAvx2Kernel;

/// SSE2 entry for [`ArgMin`].
#[derive(Clone, Copy, Debug, Default, Eq, Hash, PartialEq)]
pub struct ArgMinCpuSseKernel;

const ARGMIN: OperationIdentity = OperationIdentity {
    name: "argmin",
    version: "1.0.0",
};

impl ArgMin {
    #[inline]
    /// Builds the minimum-index reduction with the supplied axes and output policy.
    pub fn new(options: ReduceOptions) -> Self {
        Self { options }
    }

    #[inline]
    /// Axis, keep-dimension and output dtype policy captured by this operation.
    pub const fn options(&self) -> &ReduceOptions {
        &self.options
    }
}

impl Operation for ArgMin {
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
        infer_real_arg("argmin", attributes, inputs)
    }

    fn key(attributes: &Self::Attributes) -> Option<OperationKey> {
        Some(OperationKey::new(attributes.encode()))
    }
}

impl Differentiation for ArgMin {
    const SAVE: SaveRequirements = SaveRequirements::new(SaveSet::none(1), SaveSet::none(1));
    const EDGES: SaveSet = SaveSet::none(1);

    fn vjp(
        _attributes: &Self::Attributes,
        saved: &[SavedValue],
        cotangents: &[Tensor],
    ) -> Result<Vec<Tensor>, TensorError> {
        let _ = (saved, cotangents);
        Ok(Vec::new())
    }
}

fn run_argmin(
    attributes: &ReduceOptions,
    call: &mut KernelCall<'_>,
    isa: Option<Isa>,
) -> Result<KernelOutcome, TensorError> {
    execute_index(call, attributes, (true, isa))?;
    Ok(KernelOutcome::Ready)
}

impl_reduction_kernels!(
    with_isa ReduceOptions,
    matches_real_index,
    extreme_configurations,
    run_argmin,
    ArgMinCpuScalarKernel,
    ArgMinCpuSseKernel,
    ArgMinCpuAvx2Kernel,
    ArgMinCpuAvx512Kernel
);

pub(crate) fn install_argmin(builder: &mut RuntimeBuilder) -> Result<(), TensorError> {
    install_reduction::<ArgMin>(
        builder,
        ARGMIN,
        REAL_FLOAT_ALL_INT_DTYPES,
        UnaryAttrNames {
            scalar: "argmin_cpu_scalar",
            sse: "argmin_cpu_sse",
            avx2: "argmin_cpu_avx2",
            avx512: "argmin_cpu_avx512",
            version: "1.0.0",
        },
        (
            ArgMinCpuScalarKernel,
            ArgMinCpuSseKernel,
            ArgMinCpuAvx2Kernel,
            ArgMinCpuAvx512Kernel,
        ),
    )
}

impl Tensor {
    /// Index of the minimum along `dim` (`argmin`, ordered CPU input to I64).
    ///
    /// `None` reduces all axes and returns a flattened row-major index;
    /// `keepdim` retains every reduced axis at size one. Bool is a superset
    /// of PyTorch's accepted input domain.
    /// The first logical index wins ties, including signed zero and a pair of
    /// NaNs. A NaN beats every finite value. An empty reduced domain is
    /// [`crate::ErrorKind::Execution`]. A zero-element output over a non-empty reduced extent succeeds. Nondifferentiable:
    /// a tracked input still runs, and the output does not record a grad edge.
    ///
    /// # Errors
    ///
    /// [`crate::ErrorKind::Execution`] for an empty reduced domain, [`crate::ErrorKind::Index`]
    /// for an axis outside the rank, or [`crate::ErrorKind::Dtype`] / [`crate::ErrorKind::Device`].
    pub fn argmin(&self, dim: Option<isize>, keepdim: bool) -> Result<Self, TensorError> {
        let dims: Vec<isize> = dim.into_iter().collect();
        self.apply(ArgMin::new(ReduceOptions::new(dims, keepdim)))
    }
}

#[cfg(test)]
mod tests;
