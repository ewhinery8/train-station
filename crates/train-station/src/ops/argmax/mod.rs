//! Index of the maximum along one axis. Ties and NaNs keep the first index.
//!
//! The comparison is the same `better` rule as argmin, with the greater finite
//! value winning. That matches PyTorch 2.14 `GreaterOrNan`. The result is
//! native [`i64`]. The operation is nondifferentiable.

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

/// Index of the maximum along one axis (`torch.argmax`).
///
/// The axis and keep-dimension policy come from [`ReduceOptions`]. Applied through
/// [`Tensor::argmax`].
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct ArgMax {
    options: ReduceOptions,
}

/// CPU scalar kernel for [`ArgMax`].
#[derive(Clone, Copy, Debug, Default, Eq, Hash, PartialEq)]
pub struct ArgMaxCpuScalarKernel;

/// AVX-512 entry for [`ArgMax`]. The body is the same indexed scan as the scalar kernel.
#[derive(Clone, Copy, Debug, Default, Eq, Hash, PartialEq)]
pub struct ArgMaxCpuAvx512Kernel;

/// AVX2 entry for [`ArgMax`].
#[derive(Clone, Copy, Debug, Default, Eq, Hash, PartialEq)]
pub struct ArgMaxCpuAvx2Kernel;

/// SSE2 entry for [`ArgMax`].
#[derive(Clone, Copy, Debug, Default, Eq, Hash, PartialEq)]
pub struct ArgMaxCpuSseKernel;

const ARGMAX: OperationIdentity = OperationIdentity {
    name: "argmax",
    version: "1.0.0",
};

impl ArgMax {
    #[inline]
    /// Builds the reduction over the axes and keep-dimension policy in `options`.
    pub fn new(options: ReduceOptions) -> Self {
        Self { options }
    }

    #[inline]
    /// Axis, keep-dimension and output dtype policy captured by this operation.
    pub const fn options(&self) -> &ReduceOptions {
        &self.options
    }
}

impl Operation for ArgMax {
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
        infer_real_arg("argmax", attributes, inputs)
    }

    fn key(attributes: &Self::Attributes) -> Option<OperationKey> {
        Some(OperationKey::new(attributes.encode()))
    }
}

impl Differentiation for ArgMax {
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

fn run_argmax(
    attributes: &ReduceOptions,
    call: &mut KernelCall<'_>,
    isa: Option<Isa>,
) -> Result<KernelOutcome, TensorError> {
    execute_index(call, attributes, (false, isa))?;
    Ok(KernelOutcome::Ready)
}

impl_reduction_kernels!(
    with_isa ReduceOptions,
    matches_real_index,
    extreme_configurations,
    run_argmax,
    ArgMaxCpuScalarKernel,
    ArgMaxCpuSseKernel,
    ArgMaxCpuAvx2Kernel,
    ArgMaxCpuAvx512Kernel
);

pub(crate) fn install_argmax(builder: &mut RuntimeBuilder) -> Result<(), TensorError> {
    install_reduction::<ArgMax>(
        builder,
        ARGMAX,
        REAL_FLOAT_ALL_INT_DTYPES,
        UnaryAttrNames {
            scalar: "argmax_cpu_scalar",
            sse: "argmax_cpu_sse",
            avx2: "argmax_cpu_avx2",
            avx512: "argmax_cpu_avx512",
            version: "1.0.0",
        },
        (
            ArgMaxCpuScalarKernel,
            ArgMaxCpuSseKernel,
            ArgMaxCpuAvx2Kernel,
            ArgMaxCpuAvx512Kernel,
        ),
    )
}

impl Tensor {
    /// Index of the maximum along `dim` (`torch.argmax`; the result is I64).
    ///
    /// `None` reduces all axes and returns a row-major index into the flattened tensor;
    /// `keepdim` keeps every reduced axis at size one. Bool input is accepted, which PyTorch
    /// does not do. The first logical index wins ties, including signed zero and a pair of NaNs,
    /// and a NaN beats every finite value. The result is nondifferentiable: a tracked input
    /// still runs and the output records no gradient edge.
    ///
    /// # Errors
    ///
    /// [`ErrorKind::Execution`](crate::ErrorKind::Execution) when the reduced domain is empty (an
    /// output with zero elements over a non-empty reduced extent succeeds),
    /// [`ErrorKind::Index`](crate::ErrorKind::Index) for an axis outside the rank, and
    /// [`ErrorKind::Dtype`](crate::ErrorKind::Dtype) or
    /// [`ErrorKind::Device`](crate::ErrorKind::Device) for an unsupported dtype or device.
    pub fn argmax(&self, dim: Option<isize>, keepdim: bool) -> Result<Self, TensorError> {
        let dims: Vec<isize> = dim.into_iter().collect();
        self.apply(ArgMax::new(ReduceOptions::new(dims, keepdim)))
    }
}
