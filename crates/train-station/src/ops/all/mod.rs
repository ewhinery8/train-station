//! Whether every element along selected axes is true.
//!
//! Values are true when nonzero, including NaN; both signed zeros are false.
//! Complex truth tests either component. An empty reduced domain is true.
//! `dim: None` reduces every axis; `keepdim` then publishes ones. Nondifferentiable.

mod contract;

pub(crate) use contract::{infer_mask, matches_mask};
pub(crate) use forward::execute::execute_mask;

use crate::error::TensorError;
use crate::gradtrack::{Differentiation, SaveRequirements, SaveSet, SavedValue};
use crate::kernel::{ConfigurationQuery, ConfigurationSet, IsaLane, KernelCall, KernelOutcome};
use crate::layout::Layout;
use crate::operation::{
    FailureBehavior, InferredOutputs, Operation, OperationIdentity, OperationKey, TensorSpec,
};
use crate::ops::shared::attr_unary::UnaryAttrNames;
use crate::ops::shared::predicate::NUMERIC_DTYPES;
use crate::ops::shared::reduction::family::install_reduction;
use crate::ops::shared::reduction::{ReduceOptions, reduction_extent_configurations};
use crate::ops::shared::row_walk::impl_reduction_kernels;
use crate::ops::shared::simd::Isa;
use crate::runtime::RuntimeBuilder;
use crate::tensor::Tensor;

/// Boolean all reduction (`torch.all`): true when every reduced element is nonzero.
///
/// Applied through [`Tensor::all`], [`Tensor::all_dim`] and [`Tensor::all_dims`].
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct All {
    options: ReduceOptions,
}

/// CPU scalar kernel for [`All`].
#[derive(Clone, Copy, Debug, Default, Eq, Hash, PartialEq)]
pub struct AllCpuScalarKernel;

/// AVX-512 entry for [`All`]. The body is the same scan as the scalar kernel.
#[derive(Clone, Copy, Debug, Default, Eq, Hash, PartialEq)]
pub struct AllCpuAvx512Kernel;

/// AVX2 entry for [`All`].
#[derive(Clone, Copy, Debug, Default, Eq, Hash, PartialEq)]
pub struct AllCpuAvx2Kernel;

/// SSE2 entry for [`All`].
#[derive(Clone, Copy, Debug, Default, Eq, Hash, PartialEq)]
pub struct AllCpuSseKernel;

const ALL: OperationIdentity = OperationIdentity {
    name: "all",
    version: "1.0.0",
};

impl All {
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

impl Operation for All {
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
        infer_mask("all", attributes, inputs)
    }

    fn key(attributes: &Self::Attributes) -> Option<OperationKey> {
        Some(OperationKey::new(attributes.encode()))
    }
}

impl Differentiation for All {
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

fn configurations(
    options: &ReduceOptions,
    query: ConfigurationQuery<'_>,
    isa: IsaLane,
) -> ConfigurationSet {
    reduction_extent_configurations(options, query, isa)
}

fn run_all(
    attributes: &ReduceOptions,
    call: &mut KernelCall<'_>,
    isa: Option<Isa>,
) -> Result<KernelOutcome, TensorError> {
    execute_mask(call, attributes, (true, isa))?;
    Ok(KernelOutcome::Ready)
}

impl_reduction_kernels!(
    with_isa ReduceOptions,
    matches_mask,
    configurations,
    run_all,
    AllCpuScalarKernel,
    AllCpuSseKernel,
    AllCpuAvx2Kernel,
    AllCpuAvx512Kernel
);

pub(crate) fn install_all(builder: &mut RuntimeBuilder) -> Result<(), TensorError> {
    install_reduction::<All>(
        builder,
        ALL,
        NUMERIC_DTYPES,
        UnaryAttrNames {
            scalar: "all_cpu_scalar",
            sse: "all_cpu_sse",
            avx2: "all_cpu_avx2",
            avx512: "all_cpu_avx512",
            version: "1.0.0",
        },
        (
            AllCpuScalarKernel,
            AllCpuSseKernel,
            AllCpuAvx2Kernel,
            AllCpuAvx512Kernel,
        ),
    )
}

impl Tensor {
    /// Whether every element is nonzero, reducing every axis (`torch.all`).
    ///
    /// U8 input returns U8; other inputs return Bool. An empty reduction is true.
    /// Truth is nonzero: NaN is true and both signed zeros are false. The result is
    /// nondifferentiable.
    ///
    /// # Errors
    ///
    /// [`ErrorKind::Dtype`](crate::ErrorKind::Dtype) or
    /// [`ErrorKind::Device`](crate::ErrorKind::Device) for an unsupported dtype or device.
    pub fn all(&self) -> Result<Self, TensorError> {
        self.apply(All::new(ReduceOptions::all()))
    }

    /// Reduces truth values along `dim` (`torch.all`), as [`Tensor::all`] does for every axis.
    ///
    /// A negative `dim` counts from the last axis; `keepdim` keeps the reduced axis at size one.
    ///
    /// # Errors
    ///
    /// [`ErrorKind::Index`](crate::ErrorKind::Index) if `dim` is outside the rank, otherwise as
    /// [`Tensor::all`].
    pub fn all_dim(&self, dim: isize, keepdim: bool) -> Result<Self, TensorError> {
        self.apply(All::new(ReduceOptions::new([dim], keepdim)))
    }

    /// Reduces truth values along the axes in `options` (`torch.all`).
    ///
    /// Unlike other reductions, an empty axis list converts each element to truth without
    /// reducing its shape, matching PyTorch; use [`Tensor::all`] to reduce every axis. U8 input
    /// returns U8; other inputs return Bool. An empty reduced domain is true. A complex value
    /// is true when either component is nonzero. The result is nondifferentiable.
    ///
    /// # Errors
    ///
    /// [`ErrorKind::Index`](crate::ErrorKind::Index) for an axis outside the rank,
    /// [`ErrorKind::Shape`](crate::ErrorKind::Shape) for a duplicate axis,
    /// [`ErrorKind::Dtype`](crate::ErrorKind::Dtype) if `options` sets an output dtype (there is no
    /// `dtype=` argument) or the input dtype is unsupported, and
    /// [`ErrorKind::Device`](crate::ErrorKind::Device) for an unsupported device.
    pub fn all_dims(&self, options: &ReduceOptions) -> Result<Self, TensorError> {
        options.require_no_dtype("all")?;
        if options.dims().is_empty() {
            return self.unsqueeze(-1)?.all_dim(-1, false);
        }
        self.apply(All::new(options.clone()))
    }
}

mod forward;
mod kernels;
#[cfg(test)]
mod tests;
