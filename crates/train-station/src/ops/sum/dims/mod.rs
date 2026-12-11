//! Dim and keepdim sum. Full rank-0 reduce stays on [`super::Sum`].

use crate::dtype::{F32_DTYPE, F64_DTYPE};
use crate::error::{ErrorKind, TensorError};
use crate::gradtrack::{Differentiation, SaveRequirements, SaveSet, SavedValue};
use crate::kernel::{
    ConfigurationQuery, ConfigurationSet, IsaLane, Kernel, KernelCall, KernelOutcome,
    KernelSignature,
};
use crate::layout::Layout;
use crate::operation::{
    Arity, DeviceDomain, DtypeDomain, EffectSet, FailureBehavior, InferredOutputs, Operation,
    OperationDomain, OperationIdentity, OperationKey, OperationSpec, OutputAlias, RankConstraint,
    TensorSpec,
};
use crate::ops::shared::attr_unary::{UnaryAttrNames, register_unary_attr};
use crate::ops::shared::canonical::LeafKind;
use crate::ops::shared::predicate::CPU_DEVICES;
use crate::ops::shared::reduction::family::{first_cotangent, restore_saved_dtype};
use crate::ops::shared::reduction::{
    ReduceOptions, Reduction, broadcast_cotangent, matches_output, reduction_extent_configurations,
};
use crate::ops::shared::simd::Isa;
use crate::runtime::{CPU_DEVICE, RuntimeBuilder};
use crate::tensor::Tensor;

use crate::ops::shared::reduction::rows::{RowJob, map_rows, row_schedules};

/// Sum along the axes in [`ReduceOptions`] (`torch.sum`).
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct SumDims {
    options: ReduceOptions,
}

/// CPU scalar kernel for [`SumDims`].
#[derive(Clone, Copy, Debug, Default, Eq, Hash, PartialEq)]
pub struct SumDimsCpuScalarKernel;

/// AVX-512 leaf for [`SumDims`]. Same canonical tree as the scalar kernel.
#[derive(Clone, Copy, Debug, Default, Eq, Hash, PartialEq)]
pub struct SumDimsCpuAvx512Kernel;

/// AVX2 leaf for [`SumDims`].
#[derive(Clone, Copy, Debug, Default, Eq, Hash, PartialEq)]
pub struct SumDimsCpuAvx2Kernel;

/// SSE2 leaf for [`SumDims`].
#[derive(Clone, Copy, Debug, Default, Eq, Hash, PartialEq)]
pub struct SumDimsCpuSseKernel;

pub(super) const SUM_DIMS: OperationIdentity = OperationIdentity {
    name: "sum_dims",
    version: "1.0.0",
};

const VERSION: &str = "1.0.0";
impl SumDims {
    #[inline]
    /// The sum reduction with the axes, keep-dimension flag and dtype in `options`.
    pub fn new(options: ReduceOptions) -> Self {
        Self { options }
    }

    #[inline]
    /// The options this operation was built with.
    pub const fn options(&self) -> &ReduceOptions {
        &self.options
    }
}

impl Operation for SumDims {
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
        if let Some(dtype) = attributes.dtype() {
            let request = crate::ops::sum::kernels::dtyped::Request::new(attributes, dtype, 0.0);
            return crate::ops::sum::kernels::dtyped::infer::<
                { crate::ops::sum::kernels::dtyped::SUM },
            >(&request, inputs);
        }

        if let [input] = inputs
            && crate::ops::shared::complex::dtype(input.dtype).is_some()
        {
            return super::kernels::complex::infer(input, attributes);
        }

        if let [input] = inputs
            && let Some(dtype) = crate::ops::shared::half_reduce::result_dtype(input.dtype)
        {
            return crate::ops::shared::half_reduce::infer_output(input, attributes, dtype, "sum");
        }

        if let [input] = inputs
            && input.dtype == F64_DTYPE.identity()
        {
            if input.device != CPU_DEVICE {
                return Err(TensorError::new(ErrorKind::Device, "sum_dims requires cpu"));
            }
            let plan = Reduction::prepare(input.shape(), attributes)?;
            let layout = Layout::from_shape(plan.output_shape(), F64_DTYPE.element_stride())?;
            return Ok(InferredOutputs::one(TensorSpec::new(
                F64_DTYPE.identity(),
                layout,
                CPU_DEVICE,
            )));
        }

        if let [input] = inputs
            && input.dtype != F32_DTYPE.identity()
        {
            return crate::ops::shared::int::reduce::infer(input, attributes, false);
        }

        let input = one_f32(inputs, "sum_dims")?;
        let plan = Reduction::prepare(input.shape(), attributes)?;
        let layout = Layout::from_shape(plan.output_shape(), F32_DTYPE.element_stride())?;
        Ok(InferredOutputs::one(TensorSpec::new(
            F32_DTYPE.identity(),
            layout,
            CPU_DEVICE,
        )))
    }

    fn key(attributes: &Self::Attributes) -> Option<OperationKey> {
        Some(OperationKey::new(attributes.encode()))
    }
}

impl Differentiation for SumDims {
    const SAVE: SaveRequirements = SaveRequirements::new(SaveSet::none(1), SaveSet::none(1));
    const EDGES: SaveSet = SaveSet::all(1);
    const HIGHER_ORDER: bool = true;
    fn vjp_graph(
        attributes: &Self::Attributes,
        request: crate::HigherOrderVjp<'_>,
    ) -> Result<Vec<crate::InputGradient>, TensorError> {
        crate::gradtrack::higher::linear_formula::<Self>(attributes, request)
    }

    fn vjp(
        attributes: &Self::Attributes,
        saved: &[SavedValue],
        cotangents: &[Tensor],
    ) -> Result<Vec<Tensor>, TensorError> {
        if let Some(dtype) = attributes.dtype() {
            let request = crate::ops::sum::kernels::dtyped::Request::new(attributes, dtype, 0.0);
            return crate::ops::sum::backward::dtype::vjp::<
                { crate::ops::sum::kernels::dtyped::SUM },
            >(&request, saved, cotangents);
        }

        let cotangent = first_cotangent(cotangents, "sum_dims")?;
        let widened = crate::ops::shared::half_reduce::widened_seed(cotangent)?;
        let cotangent = widened.as_ref().unwrap_or(cotangent);

        let shape = saved[0].layout().shape();
        let plan = Reduction::prepare(shape, attributes)?;
        broadcast_cotangent(cotangent, &plan, shape)
            .and_then(|expanded| restore_saved_dtype(expanded, &saved[0]))
            .map(|expanded| vec![expanded])
    }
}

fn one_f32<'a>(
    inputs: &'a [TensorSpec<&Layout>],
    name: &str,
) -> Result<&'a TensorSpec<&'a Layout>, TensorError> {
    let [input] = inputs else {
        return Err(TensorError::new(
            ErrorKind::Shape,
            format!("{name} requires one input"),
        ));
    };

    if input.dtype != F32_DTYPE.identity() {
        return Err(TensorError::new(
            ErrorKind::Dtype,
            format!("{name} requires f32"),
        ));
    }

    if input.device != CPU_DEVICE {
        return Err(TensorError::new(
            ErrorKind::Device,
            format!("{name} requires cpu"),
        ));
    }

    Ok(input)
}

pub(super) fn sum_dims_supports(options: &ReduceOptions, signature: KernelSignature<'_>) -> bool {
    matches_output(options, signature)
}

fn configurations(
    options: &ReduceOptions,
    query: ConfigurationQuery<'_>,
    isa: IsaLane,
) -> ConfigurationSet {
    row_schedules(
        options,
        query,
        reduction_extent_configurations(options, query, isa),
    )
}

fn finish_sum(total: f32, _extent: usize) -> f32 {
    total
}

// SAFETY: F32 and half CPU output is fully written. Half accumulates in F32 and
// rounds once on store. Empty domains write 0 and do not read.
unsafe impl Kernel for SumDimsCpuScalarKernel {
    type Attributes = ReduceOptions;

    fn supports(&self, attributes: &ReduceOptions, signature: KernelSignature<'_>) -> bool {
        sum_dims_supports(attributes, signature)
    }

    fn configurations(
        &self,
        attributes: &ReduceOptions,
        query: ConfigurationQuery<'_>,
    ) -> ConfigurationSet {
        configurations(attributes, query, IsaLane::Scalar)
    }

    fn run(
        &self,
        attributes: &ReduceOptions,
        mut call: KernelCall<'_>,
    ) -> Result<KernelOutcome, TensorError> {
        let plan = Reduction::prepare(call.inputs()[0].spec().layout.shape(), attributes)?;
        map_rows(
            &mut call,
            &plan,
            RowJob {
                kind: LeafKind::Scalar,
                mean: false,
                finish: finish_sum,
            },
        )?;
        Ok(KernelOutcome::Ready)
    }
}

macro_rules! sum_dims_isa {
    ($ty:ident, $isa:expr, $leaf:expr) => {
        // SAFETY: same contract as the scalar kernel. The leaf is the canonical tree.
        unsafe impl Kernel for $ty {
            type Attributes = ReduceOptions;

            fn supports(&self, attributes: &ReduceOptions, signature: KernelSignature<'_>) -> bool {
                $isa.host_available() && sum_dims_supports(attributes, signature)
            }

            fn configurations(
                &self,
                attributes: &ReduceOptions,
                query: ConfigurationQuery<'_>,
            ) -> ConfigurationSet {
                configurations(attributes, query, $isa.lane())
            }

            fn run(
                &self,
                attributes: &ReduceOptions,
                mut call: KernelCall<'_>,
            ) -> Result<KernelOutcome, TensorError> {
                let plan = Reduction::prepare(call.inputs()[0].spec().layout.shape(), attributes)?;
                map_rows(
                    &mut call,
                    &plan,
                    RowJob {
                        kind: $leaf,
                        mean: false,
                        finish: finish_sum,
                    },
                )?;
                Ok(KernelOutcome::Ready)
            }
        }
    };
}

sum_dims_isa!(SumDimsCpuAvx512Kernel, Isa::Avx512, LeafKind::Avx512);
sum_dims_isa!(SumDimsCpuAvx2Kernel, Isa::Avx2, LeafKind::Avx2);
sum_dims_isa!(SumDimsCpuSseKernel, Isa::Sse, LeafKind::Sse);

pub(super) fn install(builder: &mut RuntimeBuilder) -> Result<(), TensorError> {
    builder.register_operation::<SumDims>(OperationSpec {
        identity: SUM_DIMS,
        domain: OperationDomain {
            dtypes: DtypeDomain::OneOf(crate::ops::shared::predicate::NUMERIC_DTYPES),
            devices: DeviceDomain::OneOf(CPU_DEVICES),
            ranks: RankConstraint::Any,
        },
        effects: EffectSet::PURE,
        failure: FailureBehavior::ContentTotal,
        input_arity: Arity::Exact(1),
        aliases: &[OutputAlias::Fresh],
    })?;

    super::kernels::f64_native::register::<{ super::kernels::dtyped::SUM }>(
        builder,
        SUM_DIMS,
        "sum_dims_f64_cpu",
    )?;
    crate::ops::sum::kernels::dtyped::install_options::<
        _,
        { crate::ops::sum::kernels::dtyped::SUM },
    >(
        builder,
        (SUM_DIMS, "sum_options_dtype_cpu_scalar"),
        crate::ops::sum::kernels::dtyped::reduction_request,
    )?;

    register_unary_attr(
        builder,
        SUM_DIMS,
        UnaryAttrNames {
            scalar: "sum_dims_cpu_scalar",
            sse: "sum_dims_cpu_sse",
            avx2: "sum_dims_cpu_avx2",
            avx512: "sum_dims_cpu_avx512",
            version: VERSION,
        },
        (
            SumDimsCpuScalarKernel,
            SumDimsCpuSseKernel,
            SumDimsCpuAvx2Kernel,
            SumDimsCpuAvx512Kernel,
        ),
    )
}

#[cfg(test)]
mod tests;
