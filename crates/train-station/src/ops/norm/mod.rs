//! Vector p-norm. `p == 2.0` bits use the square-sum path.

use crate::dtype::{BF16_DTYPE, Dtype, DtypeIdentity, F16_DTYPE, F32_DTYPE, F64_DTYPE};
use crate::error::{ErrorKind, TensorError};
use crate::gradtrack::{Differentiation, SaveRequirements, SaveSet, SavedValue};
use crate::kernel::{ConfigurationQuery, ConfigurationSet, IsaLane};
use crate::layout::Layout;
use crate::operation::{
    Arity, DeviceDomain, DtypeDomain, EffectSet, FailureBehavior, InferredOutputs, Operation,
    OperationDomain, OperationIdentity, OperationKey, OperationSpec, OutputAlias, RankConstraint,
    TensorSpec,
};
use crate::ops::shared::attr_unary::{UnaryAttrNames, register_unary_attr};
use crate::ops::shared::predicate::CPU_DEVICES;
use crate::ops::shared::reduction::{ReduceOptions, Reduction};
use crate::runtime::{CPU_DEVICE, RuntimeBuilder};
use crate::tensor::Tensor;

mod backward;
pub(crate) use backward::fill_loaded;
pub(crate) use element::NormFloat;
pub(crate) use kernels::complex::{execute as execute_complex, gradient_with as complex_gradient};
mod element;
mod kernels;
mod row;
#[cfg(test)]
mod tests;

pub use kernels::cpu::{
    NormCpuAvx2Kernel, NormCpuAvx512Kernel, NormCpuScalarKernel, NormCpuSseKernel,
};

/// Order, axes, keep-dimension flag and dtype for a vector p-norm.
///
/// `dims: None` reduces every axis. Equality compares the bits of `p`, so equal NaN
/// orders compare equal.
#[derive(Clone, Debug)]
#[allow(clippy::min_ident_chars)]
pub struct NormOptions {
    /// Order of the vector norm, including zero and signed infinity.
    pub p: f32,
    /// Requested reduction axes; `None` reduces all axes.
    pub dims: Option<Box<[isize]>>,
    /// Preserve reduced axes as singleton dimensions.
    pub keepdim: bool,
    /// Convert input elements to this dtype. Complex requests return its real counterpart.
    pub dtype: Option<DtypeIdentity>,
}

const NORM: OperationIdentity = OperationIdentity {
    name: "norm",
    version: "1.0.0",
};

fn descriptor(identity: DtypeIdentity) -> Option<&'static Dtype> {
    [&F32_DTYPE, &F64_DTYPE, &F16_DTYPE, &BF16_DTYPE]
        .into_iter()
        .find(|dtype| dtype.identity() == identity)
}

impl PartialEq for NormOptions {
    #[inline]
    fn eq(&self, other: &Self) -> bool {
        self.p.to_bits() == other.p.to_bits()
            && self.dims == other.dims
            && self.keepdim == other.keepdim
            && self.dtype == other.dtype
    }
}

impl Eq for NormOptions {}

impl NormOptions {
    #[inline]
    #[allow(clippy::min_ident_chars)]
    /// Options for the order `p` norm over `dims` (`None` for every axis), with no dtype set.
    pub fn new(p: f32, dims: Option<Box<[isize]>>, keepdim: bool) -> Self {
        Self {
            p,
            dims,
            keepdim,
            dtype: None,
        }
    }

    /// Converts the input to `dtype` before accumulating; a complex `dtype` returns its real
    /// counterpart. Complex inputs require a complex dtype that does not narrow them.
    #[inline]
    pub fn with_dtype(mut self, dtype: &Dtype) -> Self {
        self.dtype = Some(dtype.identity());
        self
    }

    /// The requested input conversion dtype, if any.
    #[inline]
    pub const fn dtype(&self) -> Option<DtypeIdentity> {
        self.dtype
    }

    #[inline]
    /// Requested vector-norm order.
    pub const fn p(&self) -> f32 {
        self.p
    }

    #[inline]
    /// Requested axes before normalization; `None` selects every axis.
    pub fn dims(&self) -> Option<&[isize]> {
        self.dims.as_deref()
    }

    #[inline]
    /// Whether reduced axes remain singleton output dimensions.
    pub const fn keepdim(&self) -> bool {
        self.keepdim
    }

    pub(crate) fn reduce(&self) -> ReduceOptions {
        let mut options = ReduceOptions::new(self.dims.clone().unwrap_or_default(), self.keepdim);
        options.dtype = self.dtype;
        options
    }

    /// Little-endian `p` bits, then [`ReduceOptions`] bytes.
    pub fn encode(&self) -> Vec<u8> {
        let mut bytes = self.p.to_le_bytes().to_vec();
        bytes.extend(self.reduce().encode());
        bytes
    }

    /// Inverse of [`Self::encode`].
    ///
    /// # Errors
    ///
    /// [`ErrorKind::Shape`] when the byte string is truncated.
    pub fn decode(bytes: &[u8]) -> Result<Self, TensorError> {
        if bytes.len() < 4 {
            return Err(TensorError::new(
                ErrorKind::Shape,
                "norm attributes are truncated",
            ));
        }

        #[allow(clippy::min_ident_chars)]
        let p = f32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]);
        let reduce = ReduceOptions::decode(&bytes[4..])?;

        let dims = if reduce.dims().is_empty() {
            None
        } else {
            Some(reduce.dims().to_vec().into_boxed_slice())
        };

        let mut options = Self::new(p, dims, reduce.keepdim());
        options.dtype = reduce.dtype();
        Ok(options)
    }
}

/// Vector p-norm over the axes in [`NormOptions`] (`torch.linalg.vector_norm`).
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct Norm {
    options: NormOptions,
}

impl Norm {
    #[inline]
    /// The norm reduction with the order, axes, keep-dimension flag and dtype in `options`.
    pub fn new(options: NormOptions) -> Self {
        Self { options }
    }

    #[inline]
    /// The options this operation was built with.
    pub const fn options(&self) -> &NormOptions {
        &self.options
    }
}

impl Operation for Norm {
    const FAILURE: FailureBehavior = FailureBehavior::ContentTotal;
    type Attributes = NormOptions;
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
            let request = crate::ops::sum::kernels::dtyped::Request::new(
                &attributes.reduce(),
                dtype,
                attributes.p(),
            );
            return crate::ops::sum::kernels::dtyped::infer::<
                { crate::ops::sum::kernels::dtyped::NORM },
            >(&request, inputs);
        }

        let [input] = inputs else {
            return Err(TensorError::new(
                ErrorKind::Shape,
                "norm requires one input",
            ));
        };

        if let Some(complex) = crate::ops::shared::complex::dtype(input.dtype) {
            if input.device != CPU_DEVICE {
                return Err(TensorError::new(ErrorKind::Device, "norm requires cpu"));
            }

            if !attributes.p().is_finite()
                && attributes.p() != f32::INFINITY
                && attributes.p() != f32::NEG_INFINITY
            {
                return Err(TensorError::new(
                    ErrorKind::Execution,
                    "norm order is not a real number",
                ));
            }

            let plan = Reduction::prepare(input.shape(), &attributes.reduce())?;

            if plan.reduced_extent() == 0 && lacks_identity(attributes.p()) {
                return Err(TensorError::new(
                    ErrorKind::Execution,
                    "norm of an empty reduction has no identity",
                ));
            }

            let real = if complex.identity() == crate::C64_DTYPE.identity() {
                &crate::F32_DTYPE
            } else {
                &crate::F64_DTYPE
            };

            let layout = Layout::from_shape(plan.output_shape(), real.element_stride())?;
            return Ok(InferredOutputs::one(TensorSpec::new(
                real.identity(),
                layout,
                CPU_DEVICE,
            )));
        }

        let dtype = descriptor(input.dtype).ok_or_else(|| {
            TensorError::new(ErrorKind::Dtype, "norm requires f32, f64, f16 or bf16")
        })?;

        if input.device != CPU_DEVICE {
            return Err(TensorError::new(ErrorKind::Device, "norm requires cpu"));
        }

        if !attributes.p().is_finite()
            && attributes.p() != f32::INFINITY
            && attributes.p() != f32::NEG_INFINITY
        {
            return Err(TensorError::new(
                ErrorKind::Execution,
                "norm order is not a real number",
            ));
        }

        let plan = Reduction::prepare(input.shape(), &attributes.reduce())?;

        if plan.reduced_extent() == 0 && lacks_identity(attributes.p()) {
            return Err(TensorError::new(
                ErrorKind::Execution,
                "norm of an empty reduction has no identity",
            ));
        }

        let layout = Layout::from_shape(plan.output_shape(), dtype.element_stride())?;
        Ok(InferredOutputs::one(TensorSpec::new(
            input.dtype,
            layout,
            CPU_DEVICE,
        )))
    }

    fn key(attributes: &Self::Attributes) -> Option<OperationKey> {
        Some(OperationKey::new(attributes.encode()))
    }
}

impl Differentiation for Norm {
    const SAVE: SaveRequirements = SaveRequirements::new(SaveSet::all(1), SaveSet::all(1));
    const EDGES: SaveSet = SaveSet::all(1);
    const REQUESTED: Option<crate::gradtrack::RequestedDifferentiation<NormOptions>> =
        Some(crate::gradtrack::RequestedDifferentiation {
            save: backward::save,
            vjp: backward::requested,
        });

    fn vjp(
        attributes: &Self::Attributes,
        saved: &[SavedValue],
        cotangents: &[Tensor],
    ) -> Result<Vec<Tensor>, TensorError> {
        if let Some(dtype) = attributes.dtype() {
            let request = crate::ops::sum::kernels::dtyped::Request::new(
                &attributes.reduce(),
                dtype,
                attributes.p(),
            );
            return crate::ops::sum::backward::dtype::vjp::<
                { crate::ops::sum::kernels::dtyped::NORM },
            >(&request, saved, cotangents);
        }

        if saved
            .first()
            .is_some_and(|value| crate::ops::shared::complex::dtype(value.dtype()).is_some())
        {
            return kernels::complex::vjp(attributes, saved, cotangents);
        }

        backward::norm_vjp(attributes, saved, cotangents)
    }
}

#[allow(clippy::min_ident_chars)]
pub(crate) fn lacks_identity(p: f32) -> bool {
    p < 0.0 || p == f32::INFINITY
}

pub(super) fn norm_supports(
    options: &NormOptions,
    signature: crate::kernel::KernelSignature<'_>,
) -> bool {
    let ([input], [output]) = (signature.inputs, signature.outputs) else {
        return false;
    };
    let Some(dtype) = descriptor(input.dtype) else {
        return false;
    };

    input.device == CPU_DEVICE
        && output.device == CPU_DEVICE
        && input.dtype == output.dtype
        && input.layout.element_stride() == dtype.element_stride()
        && output.layout.element_stride() == dtype.element_stride()
        && output.layout.is_contiguous()
        && Reduction::prepare(input.shape(), &options.reduce()).is_ok_and(|plan| {
            plan.output_shape() == output.shape()
                && !(plan.reduced_extent() == 0 && lacks_identity(options.p()))
        })
}

pub(super) fn configurations(
    options: &NormOptions,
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

pub(crate) fn install_norm(builder: &mut RuntimeBuilder) -> Result<(), TensorError> {
    builder.register_operation::<Norm>(OperationSpec {
        identity: NORM,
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
    crate::ops::sum::kernels::dtyped::install_options::<
        _,
        { crate::ops::sum::kernels::dtyped::NORM },
    >(
        builder,
        (NORM, "norm_options_dtype_cpu_scalar"),
        crate::ops::sum::kernels::dtyped::norm_request,
    )?;
    register_unary_attr(
        builder,
        NORM,
        UnaryAttrNames {
            scalar: "norm_cpu_scalar",
            sse: "norm_cpu_sse",
            avx2: "norm_cpu_avx2",
            avx512: "norm_cpu_avx512",
            version: "1.0.0",
        },
        (
            kernels::cpu::NormCpuScalarKernel,
            kernels::cpu::NormCpuSseKernel,
            kernels::cpu::NormCpuAvx2Kernel,
            kernels::cpu::NormCpuAvx512Kernel,
        ),
    )?;
    kernels::complex::install(builder)?;
    builder.register_differentiation::<Norm>()
}

impl Tensor {
    /// Euclidean norm of every element (`torch.linalg.vector_norm`, order 2).
    ///
    /// # Errors
    ///
    /// As for [`Self::norm_dims`].
    pub fn norm(&self) -> Result<Self, TensorError> {
        self.norm_dims(&NormOptions::new(2.0, None, false))
    }

    /// Euclidean norm along one axis (`torch.linalg.vector_norm`, order 2).
    ///
    /// Use [`Self::norm_dims`] for another order, several axes or a dtype.
    ///
    /// # Errors
    ///
    /// As for [`Self::norm_dims`].
    pub fn norm_dim(&self, dim: isize, keepdim: bool) -> Result<Self, TensorError> {
        self.norm_dims(&NormOptions::new(2.0, Some(Box::new([dim])), keepdim))
    }

    /// Vector p-norm over the axes in `options` (`torch.linalg.vector_norm`).
    ///
    /// Defined for floating and complex dtypes. An empty reduction with `p < 0` or
    /// `p = ±Inf` has no identity and is an error. A zero element at finite negative `p`
    /// makes the norm 0. Complex inputs give the corresponding real dtype. `dtype` selects
    /// the computation dtype; a complex input requires a complex request that does not
    /// narrow. Real results use the requested dtype, or the input dtype when none is
    /// given. Half inputs accumulate in F32 and round once to the result. Half
    /// gradients also compute in F32 and round once.
    ///
    /// # Errors
    ///
    /// [`ErrorKind::Execution`] for a NaN order or an empty reduction without an identity.
    /// [`ErrorKind::Index`] for an axis outside the rank. [`ErrorKind::Shape`] for a
    /// duplicate axis. [`ErrorKind::Dtype`] or [`ErrorKind::Device`] for an unsupported
    /// dtype, `dtype` request or device.
    pub fn norm_dims(&self, options: &NormOptions) -> Result<Self, TensorError> {
        if let Some(dtype) = options.dtype() {
            return crate::ops::sum::kernels::dtyped::apply::<
                { crate::ops::sum::kernels::dtyped::NORM },
            >(self, (&options.reduce(), dtype), options.p());
        }

        self.apply(Norm::new(options.clone()))
    }
}
