//! Out-of-place matmul. Matches `torch.matmul` / ATen `matmul`, not `mm`/`bmm`/`dot`/`linear`.

use crate::dtype::{Dtype, F32_DTYPE, F64_DTYPE};
use crate::error::{ErrorKind, TensorError};
use crate::kernel::{
    ConfigurationQuery, ConfigurationSet, DEFAULT_KERNEL_PRIORITY, IsaLane, Kernel, KernelCall,
    KernelIdentity, KernelOutcome, KernelSignature, KernelSpec,
};
use crate::layout::Layout;
use crate::operation::{
    Arity, DeviceDomain, DtypeDomain, EffectSet, FailureBehavior, InferredOutputs, Operation,
    OperationDomain, OperationIdentity, OperationKey, OperationSpec, OutputAlias, RankConstraint,
    TensorSpec,
};
use crate::ops::shared::half_reduce::is_half;
use crate::runtime::{BuiltinCpuProvider, CPU_DEVICE, ProviderIdentity, RuntimeBuilder};
use crate::tensor::Tensor;

use self::axes::{infer_matmul_layout, matmul_axes, matmul_output_equals};

mod axes;
mod backward;
mod batch;
pub(crate) mod chain;
mod column;
mod column_split;
mod contract;
pub(crate) mod epilogue;
mod finish;
mod kernels;
mod orient;
mod project;
#[cfg(test)]
mod tests;
mod whole;

pub use kernels::complex::MatmulComplexPackedCpuKernel;
pub(crate) use kernels::complex::execute as execute_complex;
pub(crate) use kernels::cpu::{ContractionExtent, contraction_spec};
pub use kernels::f64::MatmulF64CpuKernel;
pub(crate) use kernels::gemm::setup::folded_rows;
pub(crate) use kernels::int::schedule::configurations as integer_configurations;
pub(crate) use kernels::int::{MATMUL_DTYPES, integer_contraction_dtype, run_linear, run_pair};
pub(crate) use kernels::microkernel::{
    GemmElement, MicroPanel as PackedPanel, MicroPath as PackedPath,
};
pub use kernels::simd::{MatmulCpuAvx2Kernel, MatmulCpuAvx512Kernel, MatmulCpuSseKernel};
pub(crate) use orient::{Facts, Projection, row_tree};

/// Out-of-place matrix product (`torch.matmul`; not `mm`, `bmm`, `dot` or `linear`).
///
/// A rank-1 operand gains a matrix axis for the contraction and loses it from the output;
/// the operation records which operands were rank-1 for its gradient.
///
/// F32 NaN results are `0xffc00000` on every kernel and layout.
/// Other results keep the bits of the contraction: the ascending-K FMA chain, including
/// signed zero, or the fused sum tree when the product has one output column
/// ([`Numerics`](crate::operation::Numerics)). The Matmul contractions used by its VJP follow the
/// same rule.
#[derive(Clone, Copy, Debug, Default, Eq, Hash, PartialEq)]
pub struct Matmul {
    left_vector: bool,
    right_vector: bool,
    conjugate_left: bool,
    conjugate_right: bool,
    /// Internal half VJP products retain F32 until the canonical prefix sum finishes.
    accumulate_f32: bool,
}

/// CPU scalar kernel for [`Matmul`].
#[derive(Clone, Copy, Debug, Default, Eq, Hash, PartialEq)]
pub struct MatmulCpuScalarKernel;

const MATMUL: OperationIdentity = OperationIdentity {
    name: "matmul",
    version: "1.0.0",
};

const KERNEL_VERSION: &str = "1.0.0";

impl Matmul {
    /// Matrix product for operands of which `left_vector` and `right_vector` are rank-1.
    #[inline]
    pub const fn new(left_vector: bool, right_vector: bool) -> Self {
        Self {
            left_vector,
            right_vector,
            conjugate_left: false,
            conjugate_right: false,
            accumulate_f32: false,
        }
    }

    /// The contraction flags as one stable byte, for tuning keys.
    #[inline]
    pub(crate) const fn bits(self) -> u8 {
        self.left_vector as u8
            | (self.right_vector as u8) << 1
            | (self.conjugate_left as u8) << 2
            | (self.conjugate_right as u8) << 3
            | (self.accumulate_f32 as u8) << 4
    }

    /// Internal adjoints bind conjugation into the live numeric input reads.
    #[inline]
    pub(super) const fn with_conjugation(mut self, left: bool, right: bool) -> Self {
        self.conjugate_left = left;
        self.conjugate_right = right;
        self
    }

    /// Whether the left operand was rank-1 (a leading `1` is added, then removed).
    #[inline]
    pub const fn left_vector(&self) -> bool {
        self.left_vector
    }

    /// Whether the right operand was rank-1 (a trailing `1` is added, then removed).
    #[inline]
    pub const fn right_vector(&self) -> bool {
        self.right_vector
    }
}

impl Operation for Matmul {
    const FAILURE: FailureBehavior = FailureBehavior::ContentTotal;
    type Attributes = Matmul;
    type Output = Tensor;

    #[inline]
    fn attributes(&self) -> &Self::Attributes {
        self
    }

    fn infer(
        attributes: &Self::Attributes,
        inputs: &[TensorSpec<&Layout>],
    ) -> Result<InferredOutputs, TensorError> {
        let [left, right] = inputs else {
            return Err(TensorError::new(
                ErrorKind::Shape,
                "matmul requires two inputs",
            ));
        };

        let dtype = kernels::int::contraction_dtype("matmul", [left, right])?;

        if !left.device.same_as(right.device) {
            return Err(TensorError::new(
                ErrorKind::Device,
                "matmul requires operands in the same device context",
            ));
        }

        let axes = matmul_axes(left.shape(), right.shape())?;

        if attributes.left_vector != axes.left_vector
            || attributes.right_vector != axes.right_vector
        {
            return Err(TensorError::new(
                ErrorKind::Shape,
                "matmul vector-axis attributes do not match input ranks",
            ));
        }

        let output_dtype = if attributes.accumulate_f32 {
            if !is_half(dtype.identity()) {
                return Err(TensorError::new(
                    ErrorKind::Dtype,
                    "F32 accumulation requires half inputs",
                ));
            }
            &F32_DTYPE
        } else {
            dtype
        };

        let layout = infer_matmul_layout(&axes, output_dtype.element_stride())?;
        Ok(InferredOutputs::one(TensorSpec::new(
            output_dtype.identity(),
            layout,
            left.device,
        )))
    }

    fn key(attributes: &Self::Attributes) -> Option<OperationKey> {
        if attributes.accumulate_f32 {
            return Some(OperationKey::new([
                u8::from(attributes.left_vector),
                u8::from(attributes.right_vector),
                u8::from(attributes.conjugate_left),
                u8::from(attributes.conjugate_right),
                1,
            ]));
        }

        Some(OperationKey::new([
            u8::from(attributes.left_vector),
            u8::from(attributes.right_vector),
            u8::from(attributes.conjugate_left),
            u8::from(attributes.conjugate_right),
        ]))
    }
}

// SAFETY: F32/half CPU only; supports admits signatures infer produces, including
// empty K, vector collapse, and batched ranks; dest is fully initialized;
// empty outputs write nothing; empty K writes zeros and does not read.
unsafe impl Kernel for MatmulCpuScalarKernel {
    type Attributes = Matmul;

    fn supports(&self, attributes: &Matmul, signature: KernelSignature<'_>) -> bool {
        supports_dtype(&F32_DTYPE, attributes, signature)
            || supports_dtype(&crate::dtype::F16_DTYPE, attributes, signature)
            || supports_dtype(&crate::dtype::BF16_DTYPE, attributes, signature)
    }

    fn configurations(
        &self,
        _attributes: &Matmul,
        query: ConfigurationQuery<'_>,
    ) -> ConfigurationSet {
        kernels::cpu::matmul_configs(query, IsaLane::Scalar)
    }

    fn run(
        &self,
        _attributes: &Matmul,
        mut call: KernelCall<'_>,
    ) -> Result<KernelOutcome, TensorError> {
        if crate::ops::shared::half_reduce::is_half(call.inputs()[0].spec().dtype) {
            kernels::half::run(None, &mut call)?;
        } else {
            kernels::cpu::matmul_cpu_configured::<f32>(&mut call)?;
        }

        Ok(KernelOutcome::Ready)
    }
}

/// Kernel eligibility for `dtype` inputs and a fresh packed output, including the internal
/// half-to-F32 product. Vector flags and the output shape must match the input ranks.
fn supports_dtype(dtype: &Dtype, attributes: &Matmul, signature: KernelSignature<'_>) -> bool {
    let KernelSignature {
        inputs, outputs, ..
    } = signature;

    let output_dtype = if attributes.accumulate_f32 {
        if !is_half(dtype.identity()) {
            return false;
        }
        &F32_DTYPE
    } else {
        dtype
    };

    inputs.len() == 2
        && outputs.len() == 1
        && inputs.iter().all(|spec| {
            spec.dtype == dtype.identity()
                && spec.device == CPU_DEVICE
                && spec.layout.element_stride() == dtype.element_stride()
        })
        && outputs[0].dtype == output_dtype.identity()
        && outputs[0].device == CPU_DEVICE
        && outputs[0].layout.is_contiguous()
        && outputs[0].layout.byte_offset() == 0
        && outputs[0].layout.element_stride() == output_dtype.element_stride()
        && attributes.left_vector == (inputs[0].rank() == 1)
        && attributes.right_vector == (inputs[1].rank() == 1)
        && matmul_output_equals(inputs[0].shape(), inputs[1].shape(), outputs[0].shape())
}

pub(crate) fn run_bmm_packed(
    isa: crate::ops::shared::simd::Isa,
    call: &mut crate::kernel::KernelCall<'_>,
) -> Result<(), TensorError> {
    let dtype = call.inputs()[0].spec().dtype;
    if is_half(dtype) {
        return kernels::half::run(Some(isa), call);
    }

    let inputs = call.bound_inputs();
    let mut gemm = kernels::gemm::setup::gemm_from(&inputs[0], &inputs[1], &call.outputs()[0]);
    if let Some(gemm) = &mut gemm {
        gemm.finish_nan = false;
    }

    if dtype == F64_DTYPE.identity() {
        kernels::gemm::launch::<f64>(isa, call, gemm.as_ref())
    } else {
        kernels::gemm::launch::<f32>(isa, call, gemm.as_ref())
    }
}

pub(crate) fn run_linear_packed(
    isa: crate::ops::shared::simd::Isa,
    call: &mut crate::kernel::KernelCall<'_>,
) -> Result<(), TensorError> {
    let dtype = call.inputs()[0].spec().dtype;
    if is_half(dtype) {
        kernels::half::run_linear(Some(isa), call)
    } else if dtype == F64_DTYPE.identity() {
        project::run_linear::<f64>(isa, call)
    } else {
        project::run_linear::<f32>(isa, call)
    }
}

/// Half VJP product in F32; narrowing follows the prefix sum.
pub(crate) fn half_product(left: &Tensor, right: &Tensor) -> Result<Tensor, TensorError> {
    let mut attributes = Matmul::new(left.rank() == 1, right.rank() == 1);
    attributes.accumulate_f32 = true;

    left.apply_inputs(attributes, &[right])
}

pub(crate) fn half_contraction_configs(
    query: ConfigurationQuery<'_>,
    isa: IsaLane,
    shape: (usize, usize, usize, usize),
) -> ConfigurationSet {
    kernels::half::configurations_for(query, isa, shape)
}

pub(crate) fn contraction_configs(query: ConfigurationQuery<'_>, isa: IsaLane) -> ConfigurationSet {
    kernels::cpu::matmul_configs(query, isa)
}

pub(crate) fn install_matmul(builder: &mut RuntimeBuilder) -> Result<(), TensorError> {
    builder.register_operation::<Matmul>(OperationSpec {
        identity: MATMUL,
        domain: OperationDomain {
            dtypes: DtypeDomain::OneOf(kernels::int::MATMUL_DTYPES),
            devices: DeviceDomain::Any,
            ranks: RankConstraint::AtLeast(1),
        },
        effects: EffectSet::PURE,
        failure: FailureBehavior::ContentTotal,
        input_arity: Arity::Exact(2),
        aliases: &[OutputAlias::Fresh],
    })?;

    builder.register_kernel(
        KernelSpec {
            operation: MATMUL,
            identity: KernelIdentity {
                name: "matmul_cpu_scalar",
                version: KERNEL_VERSION,
            },
            priority: DEFAULT_KERNEL_PRIORITY,
            provider: ProviderIdentity::of::<BuiltinCpuProvider>("1.0.0"),
        },
        MatmulCpuScalarKernel,
    )?;

    kernels::simd::install(builder)?;
    kernels::f64::install(builder)?;
    kernels::complex::install(builder)?;
    kernels::int::install(builder)?;

    builder.register_differentiation::<Matmul>()
}

impl Tensor {
    /// Matrix product with vector, matrix and batched operands (`torch.matmul`).
    ///
    /// Batch axes broadcast. A rank-1 left operand is a row vector and a rank-1 right
    /// operand a column vector; the added axis is dropped from the result. Not `mm`,
    /// `bmm`, `dot` or `linear`.
    ///
    /// # Errors
    ///
    /// [`ErrorKind::Shape`] for a rank-0 operand, mismatched contraction extents or batch axes
    /// that do not broadcast.
    /// [`ErrorKind::Dtype`] for a dtype the product does not support.
    /// [`ErrorKind::Device`] when the operands are on different devices.
    ///
    /// # Examples
    ///
    /// ```
    /// use train_station::Tensor;
    ///
    /// let matrix = Tensor::from_iter([1.0_f32, 2.0, 3.0, 4.0], &[2, 2])?;
    /// let vector = Tensor::from_slice(&[1.0_f32, 1.0])?;
    /// let product = matrix.matmul(&vector)?;
    /// assert_eq!(product.shape(), &[2]);
    /// assert_eq!(product.to_vec::<f32>()?, vec![3.0, 7.0]);
    /// # Ok::<(), train_station::TensorError>(())
    /// ```
    pub fn matmul(&self, other: &Tensor) -> Result<Self, TensorError> {
        self.apply_inputs(Matmul::new(self.rank() == 1, other.rank() == 1), &[other])
    }
}
