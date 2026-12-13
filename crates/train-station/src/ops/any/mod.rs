//! Whether any element along selected axes is true.
//!
//! Values are true when nonzero, including NaN; both signed zeros are false.
//! Complex truth tests either component. An empty reduced domain is false.
//! `dim: None` reduces every axis; `keepdim` then publishes ones. Nondifferentiable.

use crate::error::TensorError;
use crate::gradtrack::{Differentiation, SaveRequirements, SaveSet, SavedValue};
use crate::kernel::{ConfigurationQuery, ConfigurationSet, IsaLane, KernelCall, KernelOutcome};
use crate::layout::Layout;
use crate::operation::{
    FailureBehavior, InferredOutputs, Operation, OperationIdentity, OperationKey, TensorSpec,
};
use crate::ops::all::{execute_mask, infer_mask, matches_mask};
use crate::ops::shared::attr_unary::UnaryAttrNames;
use crate::ops::shared::predicate::NUMERIC_DTYPES;
use crate::ops::shared::reduction::family::install_reduction;
use crate::ops::shared::reduction::{ReduceOptions, reduction_extent_configurations};
use crate::ops::shared::row_walk::impl_reduction_kernels;
use crate::ops::shared::simd::Isa;
use crate::runtime::RuntimeBuilder;
use crate::tensor::Tensor;

/// Boolean any reduction (`torch.any`): true when any reduced element is nonzero.
///
/// Applied through [`Tensor::any`], [`Tensor::any_dim`] and [`Tensor::any_dims`].
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct Any {
    options: ReduceOptions,
}

/// CPU scalar kernel for [`Any`].
#[derive(Clone, Copy, Debug, Default, Eq, Hash, PartialEq)]
pub struct AnyCpuScalarKernel;

/// AVX-512 entry for [`Any`]. The body is the same scan as the scalar kernel.
#[derive(Clone, Copy, Debug, Default, Eq, Hash, PartialEq)]
pub struct AnyCpuAvx512Kernel;

/// AVX2 entry for [`Any`].
#[derive(Clone, Copy, Debug, Default, Eq, Hash, PartialEq)]
pub struct AnyCpuAvx2Kernel;

/// SSE2 entry for [`Any`].
#[derive(Clone, Copy, Debug, Default, Eq, Hash, PartialEq)]
pub struct AnyCpuSseKernel;

const ANY: OperationIdentity = OperationIdentity {
    name: "any",
    version: "1.0.0",
};

impl Any {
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

impl Operation for Any {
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
        infer_mask("any", attributes, inputs)
    }

    fn key(attributes: &Self::Attributes) -> Option<OperationKey> {
        Some(OperationKey::new(attributes.encode()))
    }
}

impl Differentiation for Any {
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

fn run_any(
    attributes: &ReduceOptions,
    call: &mut KernelCall<'_>,
    isa: Option<Isa>,
) -> Result<KernelOutcome, TensorError> {
    execute_mask(call, attributes, (false, isa))?;
    Ok(KernelOutcome::Ready)
}

impl_reduction_kernels!(
    with_isa ReduceOptions,
    matches_mask,
    configurations,
    run_any,
    AnyCpuScalarKernel,
    AnyCpuSseKernel,
    AnyCpuAvx2Kernel,
    AnyCpuAvx512Kernel
);

pub(crate) fn install_any(builder: &mut RuntimeBuilder) -> Result<(), TensorError> {
    install_reduction::<Any>(
        builder,
        ANY,
        NUMERIC_DTYPES,
        UnaryAttrNames {
            scalar: "any_cpu_scalar",
            sse: "any_cpu_sse",
            avx2: "any_cpu_avx2",
            avx512: "any_cpu_avx512",
            version: "1.0.0",
        },
        (
            AnyCpuScalarKernel,
            AnyCpuSseKernel,
            AnyCpuAvx2Kernel,
            AnyCpuAvx512Kernel,
        ),
    )
}

impl Tensor {
    /// Whether any element is nonzero, reducing every axis (`torch.any`).
    ///
    /// U8 input returns U8; other inputs return Bool. An empty reduction is false.
    /// Truth is nonzero: NaN is true and both signed zeros are false. The result is
    /// nondifferentiable.
    ///
    /// # Errors
    ///
    /// [`ErrorKind::Dtype`](crate::ErrorKind::Dtype) or
    /// [`ErrorKind::Device`](crate::ErrorKind::Device) for an unsupported dtype or device.
    pub fn any(&self) -> Result<Self, TensorError> {
        self.apply(Any::new(ReduceOptions::all()))
    }

    /// Reduces truth values along `dim` (`torch.any`), as [`Tensor::any`] does for every axis.
    ///
    /// A negative `dim` counts from the last axis; `keepdim` keeps the reduced axis at size one.
    ///
    /// # Errors
    ///
    /// [`ErrorKind::Index`](crate::ErrorKind::Index) if `dim` is outside the rank, otherwise as
    /// [`Tensor::any`].
    pub fn any_dim(&self, dim: isize, keepdim: bool) -> Result<Self, TensorError> {
        self.apply(Any::new(ReduceOptions::new([dim], keepdim)))
    }

    /// Reduces truth values along the axes in `options` (`torch.any`).
    ///
    /// Unlike other reductions, an empty axis list converts each element to truth without
    /// reducing its shape, matching PyTorch; use [`Tensor::any`] to reduce every axis. U8 input
    /// returns U8; other inputs return Bool. An empty reduced domain is false. A complex value
    /// is true when either component is nonzero. The result is nondifferentiable.
    ///
    /// # Errors
    ///
    /// [`ErrorKind::Index`](crate::ErrorKind::Index) for an axis outside the rank,
    /// [`ErrorKind::Shape`](crate::ErrorKind::Shape) for a duplicate axis,
    /// [`ErrorKind::Dtype`](crate::ErrorKind::Dtype) if `options` sets an output dtype (there is no
    /// `dtype=` argument) or the input dtype is unsupported, and
    /// [`ErrorKind::Device`](crate::ErrorKind::Device) for an unsupported device.
    pub fn any_dims(&self, options: &ReduceOptions) -> Result<Self, TensorError> {
        options.require_no_dtype("any")?;
        if options.dims().is_empty() {
            return self.unsqueeze(-1)?.any_dim(-1, false);
        }
        self.apply(Any::new(options.clone()))
    }
}

#[cfg(test)]
mod tests;
