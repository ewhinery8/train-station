//! `pow` (tensor-tensor) and `pow_scalar` (exponent in attributes) on real floating, integer and
//! complex CPU tensors.
//!
//! Integers use the integer engine (wrapping exponentiation by squaring, see `int`); complex
//! operands use `exp(exponent * log(base))` with Annex G multiplication (see `complex`).
//! Bool tensor pairs are refused; Bool scalar exponents fill one or copy the base.
//! Mixed tensor pairs use the catalog's rank-aware result-type promotion.
//!
//! Half VJPs follow the configuration-independent ATen primitive boundaries: arithmetic
//! runs in F32, with half rounding after exponent subtraction, power/log and factor products.
//! This follows the native rounding boundaries; keeping those intermediates wide would change
//! results relative to native.
//! Primal operands retain their storage precision. A single requested slot skips the other
//! adjoint. F64 and half compute both requested slots in one pass; F32 both-slot stays the
//! dedicated tangent kernel.
use crate::dtype::{
    BF16_DTYPE, DtypeIdentity, F16_DTYPE, F32_DTYPE, F64_DTYPE, I8_DTYPE, I16_DTYPE, I32_DTYPE,
    I64_DTYPE, I128_DTYPE, U8_DTYPE, U16_DTYPE, U32_DTYPE, U64_DTYPE, U128_DTYPE,
};
use crate::error::{ErrorKind, TensorError};
use crate::gradtrack::{Differentiation, SaveRequirements, SaveSet, SavedValue};
use crate::layout::Layout;
use crate::operation::{
    Arity, DeviceDomain, DtypeDomain, EffectSet, FailureBehavior, InferredOutputs, Operation,
    OperationDomain, OperationIdentity, OperationKey, OperationSpec, OutputAlias, Promotion,
    RankConstraint, TensorSpec,
};
use crate::ops::shared::adjoint::pointwise::binary_vjp;
use crate::ops::shared::broadcast::infer_broadcast;
use crate::ops::shared::predicate::{CPU_DEVICES, unit_attrs};
use crate::runtime::{CPU_DEVICE, RuntimeBuilder};
use crate::tensor::scalar_rhs::{bind_scalar, static_dtype};
use crate::tensor::{ScalarRhs, Tensor};

mod body;
mod exponent_math;
mod fused;
mod mixed;
mod requested;

/// Out-of-place broadcast tensor-tensor power (`torch.pow`) on F32, F64, F16, BF16, integer
/// and complex tensors; not the scalar-base overload.
///
/// For real floats `0^0` is IEEE `1.0`, and a negative base with a non-integer exponent gives NaN
/// rather than an error; the special cases are those of LibTorch's `std::pow` on F32.
///
/// Mixed operands use pairwise result-type promotion before power and its VJP. A rank-zero
/// operand does not widen a dimensioned operand within the same numeric category. The cast
/// VJP returns each floating or complex operand's gradient in its original dtype.
///
/// Integer operands give their common dtype (two Bools refused): the result wraps
/// modulo 2^bits, `0^0` is 1, and a negative exponent on a signed type truncates (`1^-n` is 1,
/// `(-1)^-n` is `+-1`, every other base gives 0) rather than failing; integer results carry no
/// gradient. Complex operands give the complex dtype by `exp(exponent * log(base))` with
/// C99 Annex G products, so `0^0` is NaN as in LibTorch's `std::pow`.
#[derive(Clone, Copy, Debug, Default, Eq, Hash, PartialEq)]
pub struct Pow;

/// Out-of-place tensor-scalar power (`torch.pow`) on real floating, integer, Bool and
/// complex tensors.
///
/// The exponent's wrapped-number class controls promotion. Integer exponents on integer
/// tensors stay exact; floating exponents promote an integer base to F32.
#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
pub struct PowScalar {
    exponent: ScalarRhs,
}

pub use kernels::complex::{PowComplexCpuKernel, PowScalarComplexCpuKernel};
pub use kernels::cpu::{PowCpuAvx2Kernel, PowCpuAvx512Kernel, PowCpuScalarKernel, PowCpuSseKernel};
pub use kernels::f64::{
    PowF64CpuAvx2Kernel, PowF64CpuAvx512Kernel, PowF64CpuScalarKernel, PowF64CpuSseKernel,
};
pub use kernels::int::{PowIntCpuPortableKernel, PowScalarIntCpuPortableKernel};
pub use kernels::scalar_cpu::{
    PowScalarCpuAvx2Kernel, PowScalarCpuAvx512Kernel, PowScalarCpuScalarKernel,
    PowScalarCpuSseKernel,
};
pub use kernels::scalar_dtyped::{
    PowScalarFloatCpuAvx2Kernel, PowScalarFloatCpuAvx512Kernel, PowScalarFloatCpuScalarKernel,
    PowScalarFloatCpuSseKernel,
};

const POW: OperationIdentity = OperationIdentity {
    name: "pow",
    version: "1.0.0",
};
const POW_SCALAR: OperationIdentity = OperationIdentity {
    name: "pow_scalar",
    version: "1.0.0",
};

/// Every dtype of the registered operations: the floats first so a float call is a short scan.
const POW_DTYPES: &[DtypeIdentity] = &[
    F32_DTYPE.identity(),
    F64_DTYPE.identity(),
    F16_DTYPE.identity(),
    BF16_DTYPE.identity(),
    I64_DTYPE.identity(),
    I32_DTYPE.identity(),
    I16_DTYPE.identity(),
    I8_DTYPE.identity(),
    U8_DTYPE.identity(),
    U16_DTYPE.identity(),
    U32_DTYPE.identity(),
    U64_DTYPE.identity(),
    I128_DTYPE.identity(),
    U128_DTYPE.identity(),
    crate::dtype::C64_DTYPE.identity(),
    crate::dtype::C128_DTYPE.identity(),
    crate::dtype::BOOL_DTYPE.identity(),
];

#[inline]
fn is_complex(identity: DtypeIdentity) -> bool {
    kernels::complex::COMPLEX_DTYPES.contains(&identity)
}

impl PowScalar {
    #[inline]
    /// Power with an F32 exponent, held exactly as an F64.
    pub const fn new(exponent: f32) -> Self {
        Self {
            exponent: ScalarRhs::F64((exponent as f64).to_bits()),
        }
    }

    /// Power with an F64 exponent, which keeps its full precision for an F64 tensor.
    #[inline]
    pub const fn from_f64(exponent: f64) -> Self {
        Self {
            exponent: ScalarRhs::F64(exponent.to_bits()),
        }
    }

    #[inline]
    /// The exponent narrowed to F32.
    pub const fn exponent(self) -> f32 {
        self.exponent.real_f32()
    }

    #[inline]
    /// The exponent as an F64, without narrowing.
    pub const fn exponent_f64(self) -> f64 {
        self.exponent.real_f64()
    }
}

pub(super) fn scalar_key(exponent: ScalarRhs) -> OperationKey {
    let (real, imaginary) = match exponent {
        ScalarRhs::Int(value) => (value as u64, 0),
        ScalarRhs::Bool(value) => (u64::from(value), 0),
        ScalarRhs::F64(value) => (value, 0),
        ScalarRhs::C64(real, imaginary) => (u64::from(real), u64::from(imaginary)),
        ScalarRhs::C128(real, imaginary) => (real, imaginary),
    };

    let mut bytes = [0u8; 18];
    bytes[..8].copy_from_slice(&real.to_le_bytes());
    bytes[8..16].copy_from_slice(&imaginary.to_le_bytes());
    bytes[16] = exponent.class();
    bytes[17] = u8::from(matches!(exponent, ScalarRhs::C128(_, _)));

    OperationKey::new(bytes)
}

impl Operation for Pow {
    const PROMOTION: Promotion = Promotion::Pairwise;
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
        let [left, right] = inputs else {
            return Err(TensorError::new(
                ErrorKind::Shape,
                "pow requires two inputs",
            ));
        };
        let Some(dtype) = mixed::result_kind([left, right]) else {
            return Err(TensorError::new(
                ErrorKind::Dtype,
                "pow requires promotable real floating, integer or complex dtypes (not two Bools)",
            ));
        };
        if left.device != CPU_DEVICE || right.device != CPU_DEVICE {
            return Err(TensorError::new(ErrorKind::Device, "pow requires cpu"));
        }

        let dtype = dtype.dtype();
        let layout = infer_broadcast(left.shape(), right.shape(), dtype.element_stride())?;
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

impl Operation for PowScalar {
    const FAILURE: FailureBehavior = FailureBehavior::ContentTotal;
    type Attributes = ScalarRhs;
    type Output = Tensor;

    #[inline]
    fn attributes(&self) -> &Self::Attributes {
        &self.exponent
    }

    fn infer(
        attributes: &Self::Attributes,
        inputs: &[TensorSpec<&Layout>],
    ) -> Result<InferredOutputs, TensorError> {
        let [input] = inputs else {
            return Err(TensorError::new(
                ErrorKind::Shape,
                "pow_scalar requires one input",
            ));
        };

        if !POW_DTYPES.contains(&input.dtype) {
            return Err(TensorError::new(
                ErrorKind::Dtype,
                "pow_scalar requires a numeric dtype",
            ));
        }

        if input.device != CPU_DEVICE {
            return Err(TensorError::new(
                ErrorKind::Device,
                "pow_scalar requires cpu",
            ));
        }

        if crate::ops::shared::int::dispatch::IntLane::of(input.dtype).is_some() {
            kernels::int::check_exponent(input.dtype, *attributes)?;
        } else {
            kernels::scalar_dtyped::check_exponent(input.dtype, attributes.real_f64())?;
        }

        let layout = Layout::from_shape(input.shape(), input.layout.element_stride())?;
        Ok(InferredOutputs::one(TensorSpec::new(
            input.dtype,
            layout,
            CPU_DEVICE,
        )))
    }

    fn key(attributes: &Self::Attributes) -> Option<OperationKey> {
        // Keep the four-byte key for exponents representable in the existing f32 API.
        if !matches!(attributes, ScalarRhs::F64(_)) {
            return Some(scalar_key(*attributes));
        }

        let double = attributes.real_f64();
        let single = attributes.real_f32();
        if (single as f64).to_bits() == double.to_bits() {
            Some(OperationKey::new(single.to_bits().to_le_bytes()))
        } else {
            Some(OperationKey::new(double.to_bits().to_le_bytes()))
        }
    }
}

impl Differentiation for Pow {
    const SAVE: SaveRequirements = SaveRequirements::new(SaveSet::all(2), SaveSet::all(1));
    const EDGES: SaveSet = SaveSet::all(2);
    const REQUESTED: Option<crate::gradtrack::RequestedDifferentiation<()>> =
        Some(crate::gradtrack::RequestedDifferentiation {
            save: requested::save,
            vjp: requested::vjp,
        });

    fn vjp(
        _attributes: &Self::Attributes,
        saved: &[SavedValue],
        cotangents: &[Tensor],
    ) -> Result<Vec<Tensor>, TensorError> {
        let gy = cotangents
            .first()
            .ok_or_else(|| TensorError::new(ErrorKind::Gradient, "pow cotangent is missing"))?;
        let base = saved[0].tensor()?;
        let exponent = saved[1].tensor()?;

        if base.dtype() == exponent.dtype() {
            return mixed::tangents(gy, (&base, &exponent), saved);
        }

        let promoted_base = mixed::operand(&base, gy)?;
        let promoted_exponent = mixed::operand(&exponent, gy)?;
        let gradients = mixed::tangents(gy, (&promoted_base, &promoted_exponent), saved)?;
        gradients
            .into_iter()
            .zip([&base, &exponent])
            .map(|(gradient, operand)| mixed::operand(&gradient, operand))
            .collect()
    }
}

impl Differentiation for PowScalar {
    const SAVE: SaveRequirements = SaveRequirements::new(SaveSet::all(1), SaveSet::none(1));
    const EDGES: SaveSet = SaveSet::all(1);

    fn vjp(
        attributes: &Self::Attributes,
        saved: &[SavedValue],
        cotangents: &[Tensor],
    ) -> Result<Vec<Tensor>, TensorError> {
        let gy = cotangents.first().ok_or_else(|| {
            TensorError::new(ErrorKind::Gradient, "pow_scalar cotangent is missing")
        })?;
        let base = saved[0].tensor()?;

        if is_complex(gy.dtype().identity()) {
            return Ok(vec![backward::complex_adjoint::scalar_tangent(
                gy,
                &base,
                *attributes,
            )?]);
        }
        if gy.dtype().identity() != F32_DTYPE.identity() {
            return Ok(vec![kernels::dtyped::scalar_tangent(
                gy,
                &base,
                attributes.real_f64(),
            )?]);
        }

        if attributes.real_f64() == 0.0 {
            return Ok(vec![Tensor::zeros(gy.shape())?]);
        }

        Ok(vec![binary_vjp(
            backward::scalar_tangent::ScalarBaseTangentBody {
                exponent: attributes.real_f32(),
            },
            gy,
            &base,
        )?])
    }
}

pub(crate) fn install_pow(builder: &mut RuntimeBuilder) -> Result<(), TensorError> {
    builder.register_operation::<Pow>(OperationSpec {
        identity: POW,
        domain: OperationDomain {
            dtypes: DtypeDomain::OneOf(crate::dtype::NUMERIC_DTYPES),
            devices: DeviceDomain::OneOf(CPU_DEVICES),
            ranks: RankConstraint::Any,
        },
        effects: EffectSet::PURE,
        failure: FailureBehavior::ContentTotal,
        input_arity: Arity::Exact(2),
        aliases: &[OutputAlias::Fresh],
    })?;

    kernels::cpu::install_kernels(builder)?;
    kernels::f64::install_kernels(builder)?;
    kernels::int::install_int_kernels(builder)?;
    mixed::install(builder)?;

    builder.register_operation::<PowScalar>(OperationSpec {
        identity: POW_SCALAR,
        domain: OperationDomain {
            dtypes: DtypeDomain::OneOf(POW_DTYPES),
            devices: DeviceDomain::OneOf(CPU_DEVICES),
            ranks: RankConstraint::Any,
        },
        effects: EffectSet::PURE,
        failure: FailureBehavior::ContentTotal,
        input_arity: Arity::Exact(1),
        aliases: &[OutputAlias::Fresh],
    })?;

    kernels::scalar_cpu::install_pow_scalar(builder)?;
    kernels::scalar_dtyped::install(builder)?;
    kernels::int::install_scalar_kernel(builder)?;
    kernels::complex::install(builder)?;
    backward::tangent::install(builder)?;

    builder.register_differentiation::<Pow>()?;
    builder.register_differentiation::<PowScalar>()
}

impl Tensor {
    /// Out-of-place broadcast power (`torch.pow`, tensor exponent).
    ///
    /// `0^0` is `1.0`. A negative base with a non-integer exponent gives NaN.
    ///
    /// # Errors
    ///
    /// [`ErrorKind::Shape`] if the operands do not broadcast; [`ErrorKind::Dtype`] if the dtype
    /// pair is not supported or cannot be promoted; [`ErrorKind::Device`] if the operands are on
    /// different devices or on a device the operation does not support.
    pub fn pow(&self, exponent: &Tensor) -> Result<Self, TensorError> {
        self.apply_inputs(Pow, &[exponent])
    }

    /// Out-of-place tensor-scalar power (`torch.pow`, scalar exponent).
    ///
    /// The exponent's wrapped-number class (integer, Bool, floating or complex) controls
    /// promotion, as in PyTorch: integer exponents keep an integer base exact, and a
    /// floating exponent promotes an integer base to F32.
    ///
    /// # Errors
    ///
    /// [`ErrorKind::Dtype`] for a dtype or exponent class the power does not support.
    /// [`ErrorKind::Device`] and [`ErrorKind::Shape`] as for [`Tensor::pow`].
    pub fn pow_scalar(&self, exponent: impl Into<ScalarRhs>) -> Result<Self, TensorError> {
        scalar_pow_out(self, exponent.into())
    }

    /// In-place [`Tensor::pow`]: writes the result into `self`.
    ///
    /// The promoted result is cast back within `self`'s numeric category: a float result cannot be
    /// written to an integer `self`, nor a complex result to a real `self`.
    ///
    /// # Errors
    ///
    /// As [`Tensor::pow`], plus [`ErrorKind::Shape`] if the result would expand `self`,
    /// [`ErrorKind::Dtype`] if the result cannot be cast to `self`'s dtype, and
    /// [`ErrorKind::Gradient`] if `self` is a requires-grad leaf while gradient recording is on. A
    /// failed call leaves `self` unchanged.
    pub fn pow_(&mut self, exponent: &Tensor) -> Result<(), TensorError> {
        self.check_inplace_cast_dtype("pow_", exponent)?;
        crate::gradtrack::pilot(self)?;

        let result = self.pow(exponent)?;
        let result = self.cast_inplace_result(result)?;
        self.commit_snapshot("pow_", result)
    }

    /// In-place [`Tensor::pow_scalar`]: writes the result into `self`.
    ///
    /// An integer or Bool exponent keeps an integer `self`'s dtype; a floating exponent would
    /// promote it to F32, so it is refused.
    ///
    /// # Errors
    ///
    /// As [`Tensor::pow_scalar`], plus [`ErrorKind::Dtype`] if the result does not have `self`'s
    /// dtype and [`ErrorKind::Gradient`] if `self` is a requires-grad leaf while gradient recording
    /// is on. A failed call leaves `self` unchanged.
    pub fn pow_scalar_(&mut self, exponent: impl Into<ScalarRhs>) -> Result<(), TensorError> {
        scalar_pow_inplace(self, exponent.into())
    }

    /// Same as [`Tensor::pow_scalar`].
    ///
    /// # Errors
    ///
    /// As [`Tensor::pow_scalar`].
    pub fn pow_scalar_class(&self, exponent: impl Into<ScalarRhs>) -> Result<Self, TensorError> {
        scalar_pow_out(self, exponent.into())
    }
}

fn scalar_pow_out(tensor: &Tensor, exponent: ScalarRhs) -> Result<Tensor, TensorError> {
    let bound = bind_scalar(tensor.dtype(), exponent)?;

    if bound.dtype == tensor.dtype().identity() {
        return tensor.apply(PowScalar { exponent });
    }

    tensor
        .cast(static_dtype(bound.dtype)?)?
        .apply(PowScalar { exponent })
}

fn scalar_pow_inplace(tensor: &mut Tensor, exponent: ScalarRhs) -> Result<(), TensorError> {
    let bound = bind_scalar(tensor.dtype(), exponent)?;

    if bound.dtype != tensor.dtype().identity() {
        return Err(TensorError::new(
            ErrorKind::Dtype,
            format!(
                "pow_scalar_(): target shape {:?}, dtype {}; exponent {exponent:?}; computed dtype {}; in-place update cannot change dtype",
                tensor.shape(),
                tensor.dtype().name(),
                bound.dtype.name
            ),
        ));
    }

    crate::gradtrack::pilot(tensor)?;
    let result = tensor.pow_scalar(exponent)?;
    tensor.commit_snapshot("pow_scalar_", result)
}

mod backward;
mod kernels;
#[cfg(test)]
mod tests;
