//! Maximum along named axes. Ties and NaNs keep the first row-major value.
//!
//! Backward splits the cotangent across ties, as in `amax`. Forward retains
//! the first NaN payload and signed zero for configuration-independent results.

use crate::error::TensorError;
use crate::gradtrack::{Differentiation, SaveRequirements, SaveSet, SavedValue};
use crate::kernel::{KernelCall, KernelOutcome};
use crate::layout::Layout;
use crate::operation::{
    FailureBehavior, InferredOutputs, Operation, OperationIdentity, OperationKey, TensorSpec,
};
use crate::ops::min::{
    execute_real_extreme, extreme_configurations, extreme_vjp, infer_real_extreme,
    matches_real_output,
};
use crate::ops::shared::attr_unary::UnaryAttrNames;
use crate::ops::shared::predicate::REAL_FLOAT_ALL_INT_DTYPES;
use crate::ops::shared::reduction::ReduceOptions;
use crate::ops::shared::reduction::family::{first_cotangent, install_reduction};
use crate::ops::shared::row_walk::impl_reduction_kernels;
use crate::ops::shared::simd::Isa;
use crate::runtime::RuntimeBuilder;
use crate::tensor::Tensor;

/// Maximum along the axes in [`ReduceOptions`] (`torch.amax`).
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct Max {
    options: ReduceOptions,
}

/// CPU scalar kernel for [`Max`].
#[derive(Clone, Copy, Debug, Default, Eq, Hash, PartialEq)]
pub struct MaxCpuScalarKernel;

/// AVX-512 entry for [`Max`]. The body is the same indexed scan as the scalar kernel.
#[derive(Clone, Copy, Debug, Default, Eq, Hash, PartialEq)]
pub struct MaxCpuAvx512Kernel;

/// AVX2 entry for [`Max`].
#[derive(Clone, Copy, Debug, Default, Eq, Hash, PartialEq)]
pub struct MaxCpuAvx2Kernel;

/// SSE2 entry for [`Max`].
#[derive(Clone, Copy, Debug, Default, Eq, Hash, PartialEq)]
pub struct MaxCpuSseKernel;

const MAX: OperationIdentity = OperationIdentity {
    name: "max",
    version: "1.0.0",
};

impl Max {
    #[inline]
    /// The maximum reduction with the axes, keep-dimension flag and dtype in `options`.
    pub fn new(options: ReduceOptions) -> Self {
        Self { options }
    }

    #[inline]
    /// The options this operation was built with.
    pub const fn options(&self) -> &ReduceOptions {
        &self.options
    }
}

impl Operation for Max {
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
        infer_real_extreme("max", attributes, inputs)
    }

    fn key(attributes: &Self::Attributes) -> Option<OperationKey> {
        Some(OperationKey::new(attributes.encode()))
    }
}

impl Differentiation for Max {
    const SAVE: SaveRequirements = SaveRequirements::new(SaveSet::all(1), SaveSet::none(1));
    const EDGES: SaveSet = SaveSet::all(1);

    fn vjp(
        attributes: &Self::Attributes,
        saved: &[SavedValue],
        cotangents: &[Tensor],
    ) -> Result<Vec<Tensor>, TensorError> {
        let cotangent = first_cotangent(cotangents, "max")?;
        let input = saved[0].tensor()?;
        extreme_vjp((cotangent, &input), attributes, false).map(|grad| vec![grad])
    }
}

fn run_max(
    attributes: &ReduceOptions,
    call: &mut KernelCall<'_>,
    isa: Option<Isa>,
) -> Result<KernelOutcome, TensorError> {
    execute_real_extreme(call, attributes, (false, isa))?;
    Ok(KernelOutcome::Ready)
}

impl_reduction_kernels!(
    with_isa ReduceOptions,
    matches_real_output,
    extreme_configurations,
    run_max,
    MaxCpuScalarKernel,
    MaxCpuSseKernel,
    MaxCpuAvx2Kernel,
    MaxCpuAvx512Kernel
);

pub(crate) fn install_max(builder: &mut RuntimeBuilder) -> Result<(), TensorError> {
    install_reduction::<Max>(
        builder,
        MAX,
        REAL_FLOAT_ALL_INT_DTYPES,
        UnaryAttrNames {
            scalar: "max_cpu_scalar",
            sse: "max_cpu_sse",
            avx2: "max_cpu_avx2",
            avx512: "max_cpu_avx512",
            version: "1.0.0",
        },
        (
            MaxCpuScalarKernel,
            MaxCpuSseKernel,
            MaxCpuAvx2Kernel,
            MaxCpuAvx512Kernel,
        ),
    )?;
    crate::ops::min::install_max_overloads(builder)
}

impl Tensor {
    /// Maximum along the axes in `options` (`torch.amax`).
    ///
    /// Empty `dims` reduces every axis. An empty reduced domain is an error because the maximum has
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
    pub fn max_dims(&self, options: &ReduceOptions) -> Result<Self, TensorError> {
        options.require_no_dtype("max")?;
        self.apply(Max::new(options.clone()))
    }
}
