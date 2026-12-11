//! Variance. An empty domain is NaN; `count <= correction` divides by zero, so a positive sum of
//! squares gives +Inf and a zero or NaN one gives NaN, as in ATen.

use crate::error::{ErrorKind, TensorError};
use crate::gradtrack::{Differentiation, SaveRequirements, SaveSet, SavedValue};
use crate::kernel::{ConfigurationQuery, ConfigurationSet, IsaLane};
use crate::layout::Layout;
use crate::operation::{
    FailureBehavior, InferredOutputs, Operation, OperationIdentity, OperationKey, TensorSpec,
};
use crate::ops::shared::attr_unary::UnaryAttrNames;
use crate::ops::shared::broadcast::real_float_dtype;
use crate::ops::shared::reduction::family::{
    install_reduction, reduced_output, require_cpu, single_input,
};
use crate::ops::shared::reduction::{ReduceOptions, Reduction};
use crate::runtime::RuntimeBuilder;
use crate::tensor::Tensor;

mod backward;
pub(crate) mod kernels;
mod storage;
#[cfg(test)]
mod tests;

pub(crate) use backward::requested as moment_requested;
pub(crate) use kernels::cpu::fill_moment;
pub use kernels::cpu::{VarCpuAvx2Kernel, VarCpuAvx512Kernel, VarCpuScalarKernel, VarCpuSseKernel};

/// Axes, keep-dimension flag and correction for variance and standard deviation.
///
/// Empty `dims` reduces every axis. The divisor is the element count minus `correction`
/// (1 gives the sample estimate).
#[derive(Clone, Debug, Eq, PartialEq, Hash)]
pub struct VarOptions {
    /// Reduction axes; an empty list selects every axis.
    pub dims: Box<[isize]>,
    /// Preserve reduced axes as singleton dimensions.
    pub keepdim: bool,
    /// Degrees of freedom subtracted from the reduction count.
    pub correction: usize,
}

const VAR: OperationIdentity = OperationIdentity {
    name: "var",
    version: "1.0.0",
};

impl VarOptions {
    #[inline]
    /// Options for the axes `dims` with the given `correction`.
    pub fn new(dims: impl Into<Box<[isize]>>, keepdim: bool, correction: usize) -> Self {
        Self {
            dims: dims.into(),
            keepdim,
            correction,
        }
    }

    #[inline]
    /// The axes as given, before negative axes are wrapped.
    pub fn dims(&self) -> &[isize] {
        &self.dims
    }

    #[inline]
    /// Whether reduced axes remain singleton output dimensions.
    pub const fn keepdim(&self) -> bool {
        self.keepdim
    }

    #[inline]
    /// Degrees of freedom subtracted from the reduction count.
    pub const fn correction(&self) -> usize {
        self.correction
    }

    pub(crate) fn reduce(&self) -> ReduceOptions {
        ReduceOptions::new(self.dims.clone(), self.keepdim)
    }

    /// Serializes the options: the little-endian correction, then the
    /// [`ReduceOptions::encode`] bytes.
    pub fn encode(&self) -> Vec<u8> {
        let mut bytes = (self.correction as u64).to_le_bytes().to_vec();
        bytes.extend(self.reduce().encode());
        bytes
    }

    /// Inverse of [`Self::encode`].
    ///
    /// # Errors
    ///
    /// [`ErrorKind::Shape`] when the byte string is truncated or the correction does not fit.
    pub fn decode(bytes: &[u8]) -> Result<Self, TensorError> {
        if bytes.len() < 8 {
            return Err(TensorError::new(
                ErrorKind::Shape,
                "variance attributes are truncated",
            ));
        }

        let mut word = [0u8; 8];
        word.copy_from_slice(&bytes[..8]);
        let correction = usize::try_from(u64::from_le_bytes(word))
            .map_err(|_| TensorError::new(ErrorKind::Shape, "variance correction does not fit"))?;

        let reduce = ReduceOptions::decode(&bytes[8..])?;
        Ok(Self::new(
            reduce.dims().to_vec(),
            reduce.keepdim(),
            correction,
        ))
    }
}

/// Variance along the axes in [`VarOptions`] (`torch.var`).
#[derive(Clone, Debug, Eq, PartialEq, Hash)]
pub struct Var {
    options: VarOptions,
}

impl Var {
    #[inline]
    /// Variance with the axes, correction and keep-dimension flag in `options`.
    pub fn new(options: VarOptions) -> Self {
        Self { options }
    }

    #[inline]
    /// The options this operation was built with.
    pub const fn options(&self) -> &VarOptions {
        &self.options
    }
}

impl Operation for Var {
    const FAILURE: FailureBehavior = FailureBehavior::ContentTotal;
    type Attributes = VarOptions;
    type Output = Tensor;

    #[inline]
    fn attributes(&self) -> &Self::Attributes {
        &self.options
    }

    fn infer(
        attributes: &Self::Attributes,
        inputs: &[TensorSpec<&Layout>],
    ) -> Result<InferredOutputs, TensorError> {
        infer_moment("var", attributes, inputs)
    }

    fn key(attributes: &Self::Attributes) -> Option<OperationKey> {
        Some(OperationKey::new(attributes.encode()))
    }
}

impl Differentiation for Var {
    const SAVE: SaveRequirements = SaveRequirements::new(SaveSet::all(1), SaveSet::none(1));
    const EDGES: SaveSet = SaveSet::all(1);
    const REQUESTED: Option<crate::gradtrack::RequestedDifferentiation<VarOptions>> =
        Some(backward::requested::<false>());

    fn vjp(
        attributes: &Self::Attributes,
        saved: &[SavedValue],
        cotangents: &[Tensor],
    ) -> Result<Vec<Tensor>, TensorError> {
        backward::moment_vjp::<false>(attributes, saved, cotangents)
    }
}

pub(crate) fn infer_moment(
    name: &'static str,
    attributes: &VarOptions,
    inputs: &[TensorSpec<&Layout>],
) -> Result<InferredOutputs, TensorError> {
    let input = single_input(inputs, name)?;

    if let Some(complex) = crate::ops::shared::complex::dtype(input.dtype) {
        require_cpu(input, name)?;
        let plan = Reduction::prepare(input.shape(), &attributes.reduce())?;

        let real = if complex.identity() == crate::C64_DTYPE.identity() {
            &crate::F32_DTYPE
        } else {
            &crate::F64_DTYPE
        };

        return reduced_output(&plan, real);
    }

    let dtype = real_float_dtype(input.dtype).ok_or_else(|| {
        TensorError::new(
            ErrorKind::Dtype,
            format!("{name} requires a real floating dtype"),
        )
    })?;
    require_cpu(input, name)?;
    let plan = Reduction::prepare(input.shape(), &attributes.reduce())?;

    reduced_output(&plan, dtype)
}

pub(crate) fn moment_supports(
    options: &VarOptions,
    signature: crate::kernel::KernelSignature<'_>,
) -> bool {
    let ([input], [output]) = (signature.inputs, signature.outputs) else {
        return false;
    };
    let Some(dtype) = real_float_dtype(input.dtype) else {
        return false;
    };

    input.device == crate::CPU_DEVICE
        && output.device == crate::CPU_DEVICE
        && output.dtype == input.dtype
        && input.layout.element_stride() == dtype.element_stride()
        && output.layout.element_stride() == dtype.element_stride()
        && output.layout.is_contiguous()
        && Reduction::prepare(input.shape(), &options.reduce())
            .is_ok_and(|plan| plan.output_shape() == output.shape())
}

pub(crate) fn moment_configs(
    options: &VarOptions,
    query: ConfigurationQuery<'_>,
    lane: IsaLane,
) -> ConfigurationSet {
    let extent = query
        .signature()
        .inputs
        .first()
        .and_then(|input| Reduction::prepare(input.shape(), &options.reduce()).ok())
        .map_or(0, |plan| plan.reduced_extent());

    crate::kernel::mapped_reduction_tree_chunks(query, lane, extent)
}

pub(crate) fn backward_std(
    options: &VarOptions,
    saved: &[SavedValue],
    cotangents: &[Tensor],
) -> Result<Vec<Tensor>, TensorError> {
    backward::moment_vjp::<true>(options, saved, cotangents)
}

pub(crate) fn install_var(builder: &mut RuntimeBuilder) -> Result<(), TensorError> {
    install_reduction::<Var>(
        builder,
        VAR,
        MOMENT_DTYPES,
        UnaryAttrNames {
            scalar: "var_cpu_scalar",
            sse: "var_cpu_sse",
            avx2: "var_cpu_avx2",
            avx512: "var_cpu_avx512",
            version: "1.0.0",
        },
        (
            kernels::cpu::VarCpuScalarKernel,
            kernels::cpu::VarCpuSseKernel,
            kernels::cpu::VarCpuAvx2Kernel,
            kernels::cpu::VarCpuAvx512Kernel,
        ),
    )?;

    kernels::complex::install(
        builder,
        kernels::complex::ComplexKernel {
            operation: VAR,
            name: "var_complex_cpu",
            sqrt: false,
        },
    )
}

pub(crate) use kernels::complex::ComplexKernel;

pub(crate) fn install_complex(
    builder: &mut RuntimeBuilder,
    kernel: ComplexKernel,
) -> Result<(), TensorError> {
    kernels::complex::install(builder, kernel)
}

pub(crate) const MOMENT_DTYPES: &[crate::dtype::DtypeIdentity] = &[
    crate::F32_DTYPE.identity(),
    crate::F64_DTYPE.identity(),
    crate::F16_DTYPE.identity(),
    crate::BF16_DTYPE.identity(),
    crate::C64_DTYPE.identity(),
    crate::C128_DTYPE.identity(),
];

impl Tensor {
    /// Sample variance of every element (`torch.var`, correction 1).
    ///
    /// # Errors
    ///
    /// As for [`Self::var_dims`].
    pub fn var(&self) -> Result<Self, TensorError> {
        self.var_dims(&VarOptions::new([], false, 1))
    }

    /// Sample variance along one axis (`torch.var` with `dim`, correction 1).
    ///
    /// Use [`Self::var_dims`] to choose the axes and the correction.
    ///
    /// # Errors
    ///
    /// As for [`Self::var_dims`].
    pub fn var_dim(&self, dim: isize, keepdim: bool) -> Result<Self, TensorError> {
        self.var_dims(&VarOptions::new([dim], keepdim, 1))
    }

    /// Variance along the axes in `options` (`torch.var`).
    ///
    /// Defined for real floating dtypes. The result is the sum of squared deviations from
    /// the mean divided by `max(0, n - correction)`, where `n` is the element count per
    /// reduced lane. Sums use the canonical reduction order of [`Tensor::sum_dims`]. F64
    /// computes in F64; half computes in F32 and rounds once to its input dtype. An empty
    /// domain gives NaN. When `n <= correction` the divisor is zero: a positive sum gives
    /// +Inf and a zero or NaN sum gives NaN. The correction is a non-negative integer;
    /// PyTorch also accepts negative and fractional ones.
    ///
    /// # Errors
    ///
    /// [`ErrorKind::Index`] for an axis outside the rank. [`ErrorKind::Shape`] for a
    /// duplicate axis. [`ErrorKind::Dtype`] or [`ErrorKind::Device`] for an unsupported
    /// dtype or device.
    pub fn var_dims(&self, options: &VarOptions) -> Result<Self, TensorError> {
        self.apply(Var::new(options.clone()))
    }
}
