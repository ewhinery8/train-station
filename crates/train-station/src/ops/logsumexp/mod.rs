//! Stable log-sum-exp over a canonical reduced subspace, promoting integers to F32.

use crate::dtype::{BF16_DTYPE, C64_DTYPE, C128_DTYPE, F16_DTYPE, F32_DTYPE, F64_DTYPE};
use crate::error::{ErrorKind, TensorError};
use crate::gradtrack::{
    Differentiation, RequestedDifferentiation, SaveRequirements, SaveSet, SavedValue,
};
use crate::kernel::{ConfigurationQuery, ConfigurationSet, IsaLane, KernelSignature};
use crate::layout::Layout;
use crate::operation::{
    Arity, DeviceDomain, DtypeDomain, EffectSet, FailureBehavior, InferredOutputs, Operation,
    OperationDomain, OperationIdentity, OperationKey, OperationSpec, OutputAlias, RankConstraint,
    TensorSpec,
};
use crate::ops::shared::attr_unary::{UnaryAttrNames, register_unary_attr};
use crate::ops::shared::int::dispatch::IntLane;
use crate::ops::shared::predicate::{CPU_DEVICES, NUMERIC_DTYPES};
use crate::ops::shared::reduction::{ReduceOptions, Reduction};
use crate::runtime::{CPU_DEVICE, RuntimeBuilder};
use crate::tensor::Tensor;

mod backward;
mod tree;

mod kernels;
#[cfg(test)]
mod tests;

pub use kernels::cpu::{
    LogSumExpCpuAvx2Kernel, LogSumExpCpuAvx512Kernel, LogSumExpCpuScalarKernel,
    LogSumExpCpuSseKernel,
};

/// One reduction axis and a keep-dimension flag.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
pub struct AxisKeep {
    dim: i64,
    keepdim: bool,
}

const LOGSUMEXP: OperationIdentity = OperationIdentity {
    name: "logsumexp",
    version: "1.0.0",
};

impl AxisKeep {
    #[inline]
    /// Captures one axis and whether it remains as a singleton in the output.
    pub const fn new(dim: isize, keepdim: bool) -> Self {
        Self {
            dim: dim as i64,
            keepdim,
        }
    }

    #[inline]
    /// The requested axis, as given (a negative value is not yet resolved).
    pub const fn dim(self) -> isize {
        self.dim as isize
    }

    #[inline]
    /// Whether the reduced axis remains as a singleton dimension.
    pub const fn keepdim(self) -> bool {
        self.keepdim
    }

    fn reduce(self) -> ReduceOptions {
        ReduceOptions::new([self.dim as isize], self.keepdim)
    }

    /// Serializes to 9 bytes: the axis as a little-endian `i64`, then the keep-dimension flag.
    #[inline]
    pub fn encode(self) -> [u8; 9] {
        let mut bytes = [0u8; 9];
        bytes[..8].copy_from_slice(&self.dim.to_le_bytes());
        bytes[8] = u8::from(self.keepdim);
        bytes
    }

    /// Inverse of [`Self::encode`].
    ///
    /// # Errors
    ///
    /// [`ErrorKind::Shape`] when the byte string is not 9 bytes.
    pub fn decode(bytes: &[u8]) -> Result<Self, TensorError> {
        let bytes: [u8; 9] = bytes.try_into().map_err(|_| {
            TensorError::new(ErrorKind::Shape, "logsumexp attributes are truncated")
        })?;
        let dim = i64::from_le_bytes(bytes[..8].try_into().unwrap());
        Ok(Self {
            dim,
            keepdim: bytes[8] != 0,
        })
    }
}

/// Log-sum-exp over one or several axes (`torch.logsumexp`).
///
/// Applied through [`Tensor::logsumexp_dim`] and [`Tensor::logsumexp_dims`].
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct LogSumExp {
    options: ReduceOptions,
}

impl LogSumExp {
    #[inline]
    /// Reduces the single axis `dim`; `keepdim` keeps it at size one.
    pub fn new(dim: isize, keepdim: bool) -> Self {
        Self::with_options(AxisKeep::new(dim, keepdim).reduce())
    }

    #[inline]
    /// Reduces the axes, keep-dimension flag and output dtype in `options`.
    pub const fn with_options(options: ReduceOptions) -> Self {
        Self { options }
    }

    #[inline]
    /// The reduction options of this operation.
    pub const fn options(&self) -> &ReduceOptions {
        &self.options
    }
}

impl Operation for LogSumExp {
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
        let [input] = inputs else {
            return Err(TensorError::new(
                ErrorKind::Shape,
                "logsumexp requires one input",
            ));
        };

        let dtype = if IntLane::of(input.dtype).is_some() {
            &F32_DTYPE
        } else {
            [
                &F32_DTYPE,
                &F64_DTYPE,
                &F16_DTYPE,
                &BF16_DTYPE,
                &C64_DTYPE,
                &C128_DTYPE,
            ]
            .into_iter()
            .find(|dtype| dtype.identity() == input.dtype)
            .ok_or_else(|| {
                TensorError::new(
                    ErrorKind::Dtype,
                    "logsumexp requires a built-in numeric dtype",
                )
            })?
        };

        if input.device != CPU_DEVICE {
            return Err(TensorError::new(
                ErrorKind::Device,
                "logsumexp requires cpu",
            ));
        }

        let plan = Reduction::prepare(input.shape(), attributes)?;
        let layout = Layout::from_shape(plan.output_shape(), dtype.element_stride())?;

        Ok(InferredOutputs::one(TensorSpec::new(
            dtype.identity(),
            layout,
            CPU_DEVICE,
        )))
    }

    fn key(attributes: &Self::Attributes) -> Option<OperationKey> {
        Some(OperationKey::new(attributes.encode()))
    }
}

impl Differentiation for LogSumExp {
    const SAVE: SaveRequirements = SaveRequirements::new(SaveSet::all(1), SaveSet::all(1));
    const EDGES: SaveSet = SaveSet::all(1);
    const REQUESTED: Option<RequestedDifferentiation<ReduceOptions>> =
        Some(RequestedDifferentiation {
            save: backward::requested_save,
            vjp: backward::requested_vjp,
        });

    fn vjp(
        attributes: &Self::Attributes,
        saved: &[SavedValue],
        cotangents: &[Tensor],
    ) -> Result<Vec<Tensor>, TensorError> {
        backward::logsumexp_vjp(attributes, saved, cotangents)
    }
}

pub(super) fn logsumexp_supports(options: &ReduceOptions, signature: KernelSignature<'_>) -> bool {
    let ([input], [output]) = (signature.inputs, signature.outputs) else {
        return false;
    };
    let integer = IntLane::of(input.dtype);
    let dtype = integer.map(IntLane::dtype).or_else(|| {
        [&F32_DTYPE, &F64_DTYPE, &F16_DTYPE, &BF16_DTYPE]
            .into_iter()
            .find(|dtype| dtype.identity() == input.dtype)
    });
    let Some(dtype) = dtype else {
        return false;
    };

    input.device == CPU_DEVICE
        && output.device == CPU_DEVICE
        && output.dtype
            == if integer.is_some() {
                F32_DTYPE.identity()
            } else {
                input.dtype
            }
        && input.layout.element_stride() == dtype.element_stride()
        && output.layout.element_stride()
            == if integer.is_some() {
                4
            } else {
                dtype.element_stride()
            }
        && output.layout.is_contiguous()
        && Reduction::prepare(input.shape(), options)
            .is_ok_and(|plan| output.shape() == plan.output_shape())
}

pub(super) fn configurations(
    options: &ReduceOptions,
    query: ConfigurationQuery<'_>,
    lane: IsaLane,
) -> ConfigurationSet {
    let extent = query
        .signature()
        .inputs
        .first()
        .and_then(|input| Reduction::prepare(input.shape(), options).ok())
        .map_or(0, |plan| plan.reduced_extent());
    crate::kernel::mapped_reduction_tree_chunks(query, lane, extent)
}

pub(crate) fn install_logsumexp(builder: &mut RuntimeBuilder) -> Result<(), TensorError> {
    builder.register_operation::<LogSumExp>(OperationSpec {
        identity: LOGSUMEXP,
        domain: OperationDomain {
            dtypes: DtypeDomain::OneOf(NUMERIC_DTYPES),
            devices: DeviceDomain::OneOf(CPU_DEVICES),
            ranks: RankConstraint::Any,
        },
        effects: EffectSet::PURE,
        failure: FailureBehavior::ContentTotal,
        input_arity: Arity::Exact(1),
        aliases: &[OutputAlias::Fresh],
    })?;
    register_unary_attr(
        builder,
        LOGSUMEXP,
        UnaryAttrNames {
            scalar: "logsumexp_cpu_scalar",
            sse: "logsumexp_cpu_sse",
            avx2: "logsumexp_cpu_avx2",
            avx512: "logsumexp_cpu_avx512",
            version: "1.0.0",
        },
        (
            kernels::cpu::LogSumExpCpuScalarKernel,
            kernels::cpu::LogSumExpCpuSseKernel,
            kernels::cpu::LogSumExpCpuAvx2Kernel,
            kernels::cpu::LogSumExpCpuAvx512Kernel,
        ),
    )?;
    kernels::complex::install(builder)?;
    builder.register_differentiation::<LogSumExp>()
}

impl Tensor {
    /// Numerically stable log-sum-exp along `dim` (`torch.logsumexp`). Integer and Bool inputs
    /// promote to F32.
    ///
    /// An empty reduced axis gives `-Inf`. A row containing `+Inf` gives `+Inf` unless it also
    /// contains NaN, a row of only `-Inf` gives `-Inf`, and NaN propagates.
    ///
    /// # Errors
    ///
    /// [`ErrorKind::Index`] if `dim` is outside the rank, [`ErrorKind::Dtype`] for an
    /// unsupported dtype and [`ErrorKind::Device`] for a non-CPU tensor. [`ErrorKind::Shape`] if
    /// the output size overflows.
    pub fn logsumexp_dim(&self, dim: isize, keepdim: bool) -> Result<Self, TensorError> {
        self.apply(LogSumExp::new(dim, keepdim))
    }

    /// Numerically stable log-sum-exp over the axes in `options` (`torch.logsumexp`); an empty
    /// axis list reduces every axis.
    ///
    /// Half inputs accumulate in F32 and round once to the input dtype. Values for empty and
    /// non-finite rows are as in [`Self::logsumexp_dim`].
    ///
    /// # Errors
    ///
    /// [`ErrorKind::Index`] for an axis outside the rank, [`ErrorKind::Shape`] for a duplicate
    /// axis or an output size that overflows, [`ErrorKind::Dtype`] for an unsupported dtype and
    /// [`ErrorKind::Device`] for a non-CPU tensor.
    pub fn logsumexp_dims(&self, options: &ReduceOptions) -> Result<Self, TensorError> {
        options.require_no_dtype("logsumexp")?;
        self.apply(LogSumExp::with_options(options.clone()))
    }
}
