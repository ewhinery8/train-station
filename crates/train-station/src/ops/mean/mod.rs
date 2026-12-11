//! Mean along named axes, with canonical sums and native-width complex output.

use crate::dtype::{F32_DTYPE, F64_DTYPE};
use crate::error::{ErrorKind, TensorError};
use crate::gradtrack::{Differentiation, SaveRequirements, SaveSet, SavedValue};
use crate::kernel::{ConfigurationQuery, ConfigurationSet, IsaLane, KernelCall, KernelOutcome};
use crate::layout::Layout;
use crate::operation::{
    FailureBehavior, InferredOutputs, Operation, OperationIdentity, OperationKey, TensorSpec,
};
use crate::ops::shared::attr_unary::UnaryAttrNames;
use crate::ops::shared::canonical::LeafKind;
use crate::ops::shared::reduction::family::{
    first_cotangent, install_reduction, reduced_output, restore_saved_dtype, saved_dtype,
};
use crate::ops::shared::reduction::rows::{RowJob, map_rows, row_schedules};
use crate::ops::shared::reduction::{
    ReduceOptions, Reduction, broadcast_cotangent, matches_output, reduction_extent_configurations,
};
use crate::ops::shared::row_walk::impl_reduction_kernels;
use crate::ops::shared::simd::Isa;
use crate::runtime::{CPU_DEVICE, RuntimeBuilder};
use crate::tensor::Tensor;

pub use kernels::complex::MeanComplexCpuKernel;

/// Mean along the axes in [`ReduceOptions`] (`torch.mean`).
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct Mean {
    options: ReduceOptions,
}

/// CPU scalar kernel for [`Mean`].
#[derive(Clone, Copy, Debug, Default, Eq, Hash, PartialEq)]
pub struct MeanCpuScalarKernel;

/// AVX-512 canonical-sum leaf for [`Mean`].
#[derive(Clone, Copy, Debug, Default, Eq, Hash, PartialEq)]
pub struct MeanCpuAvx512Kernel;

/// AVX2 canonical-sum leaf for [`Mean`].
#[derive(Clone, Copy, Debug, Default, Eq, Hash, PartialEq)]
pub struct MeanCpuAvx2Kernel;

/// SSE2 canonical-sum leaf for [`Mean`].
#[derive(Clone, Copy, Debug, Default, Eq, Hash, PartialEq)]
pub struct MeanCpuSseKernel;

const MEAN: OperationIdentity = OperationIdentity {
    name: "mean",
    version: "1.0.0",
};

impl Mean {
    #[inline]
    /// The mean reduction with the axes, keep-dimension flag and dtype in `options`.
    pub fn new(options: ReduceOptions) -> Self {
        Self { options }
    }

    #[inline]
    /// The options this operation was built with.
    pub const fn options(&self) -> &ReduceOptions {
        &self.options
    }
}

impl Operation for Mean {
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
                { crate::ops::sum::kernels::dtyped::MEAN },
            >(&request, inputs);
        }

        let [input] = inputs else {
            return Err(TensorError::new(
                ErrorKind::Shape,
                "mean requires one input",
            ));
        };

        if crate::ops::shared::complex::dtype(input.dtype).is_some() {
            return kernels::complex::infer(input, attributes);
        }

        if let Some(dtype) = crate::ops::shared::half_reduce::result_dtype(input.dtype) {
            return crate::ops::shared::half_reduce::infer_output(input, attributes, dtype, "mean");
        }

        if input.dtype == F64_DTYPE.identity() {
            if input.device != CPU_DEVICE {
                return Err(TensorError::new(ErrorKind::Device, "mean requires cpu"));
            }

            let plan = Reduction::prepare(input.shape(), attributes)?;
            return reduced_output(&plan, &F64_DTYPE);
        }

        if input.dtype != F32_DTYPE.identity() {
            return crate::ops::shared::int::reduce::infer(input, attributes, true);
        }

        if input.device != CPU_DEVICE {
            return Err(TensorError::new(ErrorKind::Device, "mean requires cpu"));
        }

        let plan = Reduction::prepare(input.shape(), attributes)?;
        reduced_output(&plan, &F32_DTYPE)
    }

    fn key(attributes: &Self::Attributes) -> Option<OperationKey> {
        Some(OperationKey::new(attributes.encode()))
    }
}

impl Differentiation for Mean {
    const SAVE: SaveRequirements = SaveRequirements::new(SaveSet::none(1), SaveSet::none(1));
    const EDGES: SaveSet = SaveSet::all(1);

    fn vjp(
        attributes: &Self::Attributes,
        saved: &[SavedValue],
        cotangents: &[Tensor],
    ) -> Result<Vec<Tensor>, TensorError> {
        if let Some(dtype) = attributes.dtype() {
            let request = crate::ops::sum::kernels::dtyped::Request::new(attributes, dtype, 0.0);
            return crate::ops::sum::backward::dtype::vjp::<
                { crate::ops::sum::kernels::dtyped::MEAN },
            >(&request, saved, cotangents);
        }

        let cotangent = first_cotangent(cotangents, "mean")?;
        let widened = crate::ops::shared::half_reduce::widened_seed(cotangent)?;
        let cotangent = widened.as_ref().unwrap_or(cotangent);

        if crate::ops::shared::complex::dtype(saved[0].dtype()).is_some() {
            return kernels::complex::vjp(cotangent, &saved[0], attributes)
                .map(|gradient| vec![gradient]);
        }

        if saved[0].dtype() == F64_DTYPE.identity() {
            let request = crate::ops::sum::kernels::dtyped::Request::new(
                attributes,
                F64_DTYPE.identity(),
                0.0,
            );
            return crate::ops::sum::backward::dtype::vjp::<
                { crate::ops::sum::kernels::dtyped::MEAN },
            >(&request, saved, cotangents);
        }

        let shape = saved[0].layout().shape();
        let plan = Reduction::prepare(shape, attributes)?;

        if plan.reduced_extent() == 0 {
            return Tensor::zeros_for(shape, saved_dtype(&saved[0])).map(|grad| vec![grad]);
        }

        // Half seeds were widened above. Both half formats then divide in F32 and
        // round once when the gradient is cast back to the saved input.
        let scaled = if saved[0].layout().element_stride() == size_of::<crate::F16>() {
            cotangent.div(&Tensor::scalar(plan.reduced_extent() as f32)?)?
        } else {
            let scale = (1.0f64 / plan.reduced_extent() as f64) as f32;
            let factor = Tensor::full(cotangent.shape(), scale)?;
            cotangent.mul(&factor)?
        };

        broadcast_cotangent(&scaled, &plan, shape)
            .and_then(|expanded| restore_saved_dtype(expanded, &saved[0]))
            .map(|expanded| vec![expanded])
    }
}

fn finish_mean(total: f32, extent: usize) -> f32 {
    if extent == 0 {
        f32::NAN
    } else {
        (f64::from(total) / extent as f64) as f32
    }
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

#[inline(always)]
fn run_mean(
    attributes: &ReduceOptions,
    call: &mut KernelCall<'_>,
    isa: Option<Isa>,
) -> Result<KernelOutcome, TensorError> {
    let kind = match isa {
        None => LeafKind::Scalar,
        Some(Isa::Sse) => LeafKind::Sse,
        Some(Isa::Avx2) => LeafKind::Avx2,
        Some(Isa::Avx512) => LeafKind::Avx512,
    };

    let plan = Reduction::prepare(call.inputs()[0].spec().layout.shape(), attributes)?;
    map_rows(
        call,
        &plan,
        RowJob {
            kind,
            mean: true,
            finish: finish_mean,
        },
    )?;

    Ok(KernelOutcome::Ready)
}

impl_reduction_kernels!(
    with_isa ReduceOptions,
    matches_output,
    configurations,
    run_mean,
    MeanCpuScalarKernel,
    MeanCpuSseKernel,
    MeanCpuAvx2Kernel,
    MeanCpuAvx512Kernel
);

pub(crate) fn install_mean(builder: &mut RuntimeBuilder) -> Result<(), TensorError> {
    install_reduction::<Mean>(
        builder,
        MEAN,
        crate::ops::shared::predicate::NUMERIC_DTYPES,
        UnaryAttrNames {
            scalar: "mean_cpu_scalar",
            sse: "mean_cpu_sse",
            avx2: "mean_cpu_avx2",
            avx512: "mean_cpu_avx512",
            version: "1.0.0",
        },
        (
            MeanCpuScalarKernel,
            MeanCpuSseKernel,
            MeanCpuAvx2Kernel,
            MeanCpuAvx512Kernel,
        ),
    )?;
    crate::ops::sum::kernels::dtyped::install_options::<
        _,
        { crate::ops::sum::kernels::dtyped::MEAN },
    >(
        builder,
        (MEAN, "mean_options_dtype_cpu_scalar"),
        crate::ops::sum::kernels::dtyped::reduction_request,
    )?;
    kernels::complex::install(builder)?;
    crate::ops::sum::kernels::f64_native::register::<{ crate::ops::sum::kernels::dtyped::MEAN }>(
        builder,
        MEAN,
        "mean_f64_cpu",
    )
}

impl Tensor {
    /// Mean of every element (`torch.mean`).
    ///
    /// # Errors
    ///
    /// As for [`Self::mean_dims`].
    pub fn mean(&self) -> Result<Self, TensorError> {
        self.mean_dims(&ReduceOptions::all())
    }

    /// Mean along one axis (`torch.mean` with `dim`).
    ///
    /// Use [`Self::mean_dims`] for several axes or a dtype.
    ///
    /// # Errors
    ///
    /// As for [`Self::mean_dims`].
    pub fn mean_dim(&self, dim: isize, keepdim: bool) -> Result<Self, TensorError> {
        self.mean_dims(&ReduceOptions::new([dim], keepdim))
    }

    /// Mean along the axes in `options` (`torch.mean`).
    ///
    /// Empty `dims` reduces every axis. An empty reduced domain gives NaN.
    /// Floating sums use the canonical tree (see [`Tensor::sum_dims`]). Half inputs
    /// accumulate in F32 and round once to that half; `dtype=F32` keeps the F32 total.
    /// Complex output keeps the input dtype and uses complex division for a nonfinite
    /// sum. Integer inputs sum as in [`Tensor::sum_dims`], divide in F64 and round once
    /// to F32.
    ///
    /// # Errors
    ///
    /// [`ErrorKind::Index`] for an axis outside the rank. [`ErrorKind::Shape`] for a
    /// duplicate axis. [`ErrorKind::Dtype`] or [`ErrorKind::Device`] for an unsupported
    /// dtype or device.
    pub fn mean_dims(&self, options: &ReduceOptions) -> Result<Self, TensorError> {
        if let Some(dtype) = options.dtype() {
            return crate::ops::sum::kernels::dtyped::apply::<
                { crate::ops::sum::kernels::dtyped::MEAN },
            >(self, (options, dtype), 0.0);
        }

        self.apply(Mean::new(options.clone()))
    }
}

pub(crate) mod kernels;
#[cfg(test)]
mod tests;
