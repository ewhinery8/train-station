//! Out-of-place full-reduce sum. Matches `torch.sum` / ATen `sum` (not `nansum`).

use crate::dtype::{F32_DTYPE, F64_DTYPE};
use crate::error::{ErrorKind, TensorError};
use crate::gradtrack::{Differentiation, SaveRequirements, SaveSet, SavedValue};
use crate::kernel::{
    ConfigurationQuery, ConfigurationSet, DEFAULT_KERNEL_PRIORITY, IsaLane, Kernel, KernelCall,
    KernelIdentity, KernelOutcome, KernelSignature, KernelSpec, reduction_tree,
};
use crate::layout::Layout;
use crate::operation::{
    Arity, DeviceDomain, DtypeDomain, EffectSet, FailureBehavior, InferredOutputs, Operation,
    OperationDomain, OperationIdentity, OperationKey, OperationSpec, OutputAlias, RankConstraint,
    TensorSpec,
};
use crate::ops::{
    shared::predicate::{CPU_DEVICES, unit_attrs},
    shared::reduction::family::{first_cotangent, restore_saved_dtype},
};
use crate::runtime::{BuiltinCpuProvider, CPU_DEVICE, ProviderIdentity, RuntimeBuilder};
use crate::tensor::Tensor;

mod dims;
mod options;
#[cfg(test)]
mod tests;
pub use options::ReduceOptions;
pub(crate) use options::{decode_dtype, encode_dtype};
pub(crate) mod backward;
pub(crate) mod kernels;
pub(crate) mod producer;

pub use dims::{
    SumDims, SumDimsCpuAvx2Kernel, SumDimsCpuAvx512Kernel, SumDimsCpuScalarKernel,
    SumDimsCpuSseKernel,
};
pub use kernels::f64::{
    SumF64CpuAvx2Kernel, SumF64CpuAvx512Kernel, SumF64CpuScalarKernel, SumF64CpuSseKernel,
};
pub use kernels::simd::{SumCpuAvx2Kernel, SumCpuAvx512Kernel, SumCpuSseKernel};

/// Sum of every element to a rank-0 tensor (`torch.sum`; not `nansum`).
///
/// Integers of at most 64 bits, Bool included, widen to I64 as ATen promotes them to
/// `kLong` (128-bit integers keep their width) and accumulate modulo the result width.
/// [`SumDims`] covers the axis forms.
#[derive(Clone, Copy, Debug, Default, Eq, Hash, PartialEq)]
pub struct Sum;

/// CPU scalar kernel for [`Sum`].
#[derive(Clone, Copy, Debug, Default, Eq, Hash, PartialEq)]
pub struct SumCpuScalarKernel;

const SUM: OperationIdentity = OperationIdentity {
    name: "sum",
    version: "1.0.0",
};

const KERNEL_VERSION: &str = "1.0.0";

impl Operation for Sum {
    const FAILURE: FailureBehavior = FailureBehavior::ContentTotal;
    type Attributes = ();
    type Output = Tensor;

    #[inline]
    fn attributes(&self) -> &Self::Attributes {
        unit_attrs()
    }

    fn infer(
        _attributes: &Self::Attributes,
        inputs: &[TensorSpec<&Layout>],
    ) -> Result<InferredOutputs, TensorError> {
        let [input] = inputs else {
            return Err(TensorError::new(ErrorKind::Shape, "sum requires one input"));
        };

        if crate::ops::shared::complex::dtype(input.dtype).is_some() {
            return kernels::complex::infer(input, &crate::ReduceOptions::all());
        }

        let dtype = if let Some(dtype) = crate::ops::shared::half_reduce::result_dtype(input.dtype)
        {
            dtype
        } else if input.dtype == F32_DTYPE.identity() {
            &F32_DTYPE
        } else if input.dtype == F64_DTYPE.identity() {
            &F64_DTYPE
        } else {
            return crate::ops::shared::int::reduce::infer(
                input,
                &crate::ReduceOptions::all(),
                false,
            );
        };

        if input.device != CPU_DEVICE {
            return Err(TensorError::new(ErrorKind::Device, "sum requires cpu"));
        }

        let layout = Layout::scalar(dtype.element_stride())?;
        Ok(InferredOutputs::one(TensorSpec::new(
            dtype.identity(),
            layout,
            CPU_DEVICE,
        )))
    }

    fn key(_attributes: &Self::Attributes) -> Option<OperationKey> {
        Some(OperationKey::new([]))
    }
}

impl Differentiation for Sum {
    const SAVE: SaveRequirements = SaveRequirements::new(SaveSet::none(1), SaveSet::none(1));
    const EDGES: SaveSet = SaveSet::all(1);
    const HIGHER_ORDER: bool = true;

    fn vjp_graph(
        attributes: &Self::Attributes,
        request: crate::gradtrack::HigherOrderVjp<'_>,
    ) -> Result<Vec<crate::gradtrack::InputGradient>, TensorError> {
        crate::gradtrack::higher::linear_formula::<Self>(attributes, request)
    }

    fn vjp(
        _attributes: &Self::Attributes,
        saved: &[SavedValue],
        cotangents: &[Tensor],
    ) -> Result<Vec<Tensor>, TensorError> {
        let gy = first_cotangent(cotangents, "sum")?;
        let widened = crate::ops::shared::half_reduce::widened_seed(gy)?;
        let gy = widened.as_ref().unwrap_or(gy);

        gy.expand(saved[0].layout().shape())
            .and_then(|expanded| restore_saved_dtype(expanded, &saved[0]))
            .map(|expanded| vec![expanded])
    }
}

// SAFETY: F32 and half CPU; supports admits one input and a rank-0 packed output.
// Half accumulates in F32 and rounds once on store. The dest is fully initialized;
// empty inputs write identity 0 and do not read.
unsafe impl Kernel for SumCpuScalarKernel {
    type Attributes = ();

    fn supports(&self, _attributes: &(), signature: KernelSignature<'_>) -> bool {
        let KernelSignature {
            inputs, outputs, ..
        } = signature;

        if crate::ops::shared::half_reduce::supports(&crate::ReduceOptions::all(), signature) {
            return true;
        }

        inputs.len() == 1
            && outputs.len() == 1
            && inputs
                .iter()
                .chain(outputs.iter())
                .all(|spec| spec.dtype == F32_DTYPE.identity() && spec.device == CPU_DEVICE)
            && outputs[0].layout.is_contiguous()
            && outputs[0].layout.byte_offset() == 0
            && outputs[0].layout.element_stride() == F32_DTYPE.element_stride()
            && outputs[0].layout.rank() == 0
    }

    fn configurations(&self, _attributes: &(), query: ConfigurationQuery<'_>) -> ConfigurationSet {
        reduction_tree(query, IsaLane::Scalar)
    }

    fn run(
        &self,
        _attributes: &(),
        mut call: KernelCall<'_>,
    ) -> Result<KernelOutcome, TensorError> {
        kernels::cpu::execute_sum(&mut call, crate::ops::shared::canonical::LeafKind::Scalar)?;
        Ok(KernelOutcome::Ready)
    }
}

pub(crate) fn install_sum(builder: &mut RuntimeBuilder) -> Result<(), TensorError> {
    builder.register_operation::<Sum>(OperationSpec {
        identity: SUM,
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

    builder.register_kernel(
        KernelSpec {
            operation: SUM,
            identity: KernelIdentity {
                name: "sum_cpu_scalar",
                version: KERNEL_VERSION,
            },
            priority: DEFAULT_KERNEL_PRIORITY,
            provider: ProviderIdentity::of::<BuiltinCpuProvider>("1.0.0"),
        },
        SumCpuScalarKernel,
    )?;

    kernels::simd::install(builder)?;
    kernels::f64::install_kernels(builder)?;
    builder.register_differentiation::<Sum>()?;
    dims::install(builder)?;
    kernels::dtyped::install(builder)?;
    kernels::complex::install(builder)?;
    builder.register_differentiation::<dims::SumDims>()
}

impl Tensor {
    /// Sum of every element, as a rank-0 tensor (`torch.sum`; not `nansum`).
    ///
    /// An empty tensor sums to zero. This is [`Self::sum_dims`] with no axes and
    /// `keepdim` false.
    ///
    /// # Errors
    ///
    /// As for [`Self::sum_dims`].
    pub fn sum(&self) -> Result<Self, TensorError> {
        self.sum_dims(&crate::ops::shared::reduction::ReduceOptions::all())
    }

    /// Sum along one axis (`torch.sum` with `dim`).
    ///
    /// `keepdim` keeps the reduced axis as size 1. Use [`Self::sum_dims`] for several
    /// axes or a dtype.
    ///
    /// # Errors
    ///
    /// As for [`Self::sum_dims`].
    pub fn sum_dim(&self, dim: isize, keepdim: bool) -> Result<Self, TensorError> {
        self.sum_dims(&crate::ReduceOptions::new([dim], keepdim))
    }

    /// Sum along the axes in `options` (`torch.sum`).
    ///
    /// Empty `dims` reduces every axis. An empty reduced domain gives `0`. Floating
    /// sums use one fixed canonical reduction order, so results do not depend on
    /// layout, instruction set or worker count. Half inputs accumulate in F32 and
    /// round once to that half; `dtype=F32` keeps the F32 total.
    ///
    /// # Errors
    ///
    /// [`ErrorKind::Index`] for an axis outside the rank. [`ErrorKind::Shape`] for a
    /// duplicate axis. [`ErrorKind::Dtype`] or [`ErrorKind::Device`] for an unsupported
    /// dtype or device.
    ///
    /// # Examples
    ///
    /// ```
    /// use train_station::{ReduceOptions, Tensor};
    ///
    /// let matrix = Tensor::from_iter([1.0_f32, 2.0, 3.0, 4.0, 5.0, 6.0], &[2, 3])?;
    /// let row_sums = matrix.sum_dims(&ReduceOptions::new([1_isize], false))?;
    /// assert_eq!(row_sums.to_vec::<f32>()?, vec![6.0, 15.0]);
    /// # Ok::<(), train_station::TensorError>(())
    /// ```
    pub fn sum_dims(
        &self,
        options: &crate::ops::shared::reduction::ReduceOptions,
    ) -> Result<Self, TensorError> {
        if let Some(dtype) = options.dtype() {
            return kernels::dtyped::apply::<{ kernels::dtyped::SUM }>(self, (options, dtype), 0.0);
        }
        if options.dims().is_empty() && !options.keepdim() {
            return self.apply(Sum);
        }
        self.apply(dims::SumDims::new(options.clone()))
    }
}
