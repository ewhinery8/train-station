//! Out-of-place broadcast true-div. Matches `torch.div` / `div.Tensor` (no rounding).

use crate::error::TensorError;
use crate::layout::Layout;
use crate::operation::{
    Arity, DeviceDomain, DtypeDomain, EffectSet, FailureBehavior, InferredOutputs, Operation,
    OperationDomain, OperationIdentity, OperationKey, OperationSpec, OutputAlias, Promotion,
    RankConstraint, TensorSpec,
};
use crate::ops::shared::broadcast::infer_true_divide;
use crate::ops::shared::operators::binary_operators;
use crate::ops::shared::original_scalar;
use crate::ops::shared::predicate::{CPU_DEVICES, NUMERIC_DTYPES, unit_attrs};
use crate::runtime::RuntimeBuilder;
use crate::tensor::Tensor;

mod backward;
pub(crate) use kernels::cpu::DivBody;

mod kernels;
#[cfg(test)]
mod tests;

/// Out-of-place broadcast true division. Matches `torch.div` / `div.Tensor`
/// with `rounding_mode=None` on F32 CPU.
///
/// Integer and Bool operands convert to `f32` (round to nearest, ties to even) and the
/// result is `f32`; mixed integer dtypes promote first, an integer with a float promotes to
/// the float. `div_trunc` is the integer quotient.
///
/// A half divided by a single-element second operand of another real dtype (an integer, Bool,
/// `F32`, `F64` or the other half) divides by the F32 value of that operand's original, never by
/// its rounding to the half, and rounds the quotient once, as ATen's half kernel does.
///
/// In-place [`Tensor::div_`] is snapshot rebind, not storage mutation. Not
/// `div.Scalar` or floor mode.
///
/// A zero divisor (including `-0`) of a real dtype is no error: the quotient is the IEEE one,
/// `x / 0` is `+-inf` (the sign of `x` times the sign of the zero) and `0 / 0` is NaN, for the
/// float, half and integer dtypes alike, as `torch.div` gives. Complex zero divisors
/// produce component IEEE results `(re / +0, im / +0)`, ignoring both denominator zero signs.
/// Division is content-total on every declared
/// CPU dtype; shape, dtype, allocation and backend errors still propagate.
#[derive(Clone, Copy, Debug, Default, Eq, Hash, PartialEq)]
pub struct Div;

pub use kernels::cpu::{DivCpuAvx2Kernel, DivCpuAvx512Kernel, DivCpuScalarKernel, DivCpuSseKernel};
pub use kernels::f64::{
    DivF64CpuAvx2Kernel, DivF64CpuAvx512Kernel, DivF64CpuScalarKernel, DivF64CpuSseKernel,
};
pub(crate) use kernels::int::install_int_kernels as install_div_int;
pub use kernels::int::{DivIntCpuAvx2Kernel, DivIntCpuPortableKernel};

pub(super) const DIV: OperationIdentity = OperationIdentity {
    name: "div",
    version: "1.0.0",
};

impl Operation for Div {
    const PROMOTION: Promotion = Promotion::PairwiseQuotient;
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
        infer_true_divide("div", inputs)
    }

    fn key(_attributes: &Self::Attributes) -> Option<OperationKey> {
        Some(OperationKey::new([]))
    }
}

pub(crate) fn install_div(builder: &mut RuntimeBuilder) -> Result<(), TensorError> {
    builder.register_operation::<Div>(OperationSpec {
        identity: DIV,
        domain: OperationDomain {
            dtypes: DtypeDomain::OneOf(NUMERIC_DTYPES),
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
    crate::ops::shared::complex::install::<3>(builder, DIV, "div_complex_cpu")?;
    crate::ops::add::scalar_rhs::install::<3>(builder)?;
    builder.register_differentiation::<Div>()
}

impl Tensor {
    /// Out-of-place broadcast true-div (`torch.div` / `div.Tensor`, no rounding).
    ///
    /// Real zero divisors give the IEEE quotient. Complex zero divisors give
    /// `(re / +0, im / +0)`, ignoring both denominator zero signs.
    ///
    /// # Errors
    ///
    /// [`crate::ErrorKind::Dtype`], [`crate::ErrorKind::Device`], [`crate::ErrorKind::Shape`], or a backend error.
    pub fn div(&self, other: &Tensor) -> Result<Self, TensorError> {
        if original_scalar::applies(self, other)
            && let Some(quotient) = original_scalar::evaluate::<Div>(self, other, Tensor::div)?
        {
            return Ok(quotient);
        }
        self.apply_inputs(Div, &[other])
    }

    /// Snapshot in-place div. `other` may broadcast; this handle never expands.
    ///
    /// A failed update leaves the previous handle unchanged. Zero divisors commit the
    /// component IEEE results while existing aliases retain their previous snapshot.
    ///
    /// A real float target follows ATen's `canCast`: the quotient is computed in the promoted
    /// dtype and rounds once into the target, so a wider real float (`f32.div_(f64)`) is
    /// accepted and a complex source is refused. An integer or Bool target is refused for every
    /// source before anything is evaluated, because the quotient is a float (`canCast` refuses
    /// it); a source that does not broadcast to the target's shape reports the shape first, as
    /// ATen does. A complex target requires the computed dtype to match its own dtype.
    ///
    /// # Errors
    ///
    /// [`crate::ErrorKind::Dtype`], [`crate::ErrorKind::Device`], [`crate::ErrorKind::Shape`], or a backend error.
    pub fn div_(&mut self, other: &Tensor) -> Result<(), TensorError> {
        let caps = self.dtype().caps();
        if caps.integer || caps.boolean {
            return self.refuse_inplace_float_quotient("div_", other);
        }
        let is_real_float_target = caps.real_float;
        if is_real_float_target {
            self.check_inplace_cast_dtype("div_", other)?;
        } else {
            self.check_inplace_dtype("div_", other)?;
        }
        crate::gradtrack::pilot(self)?;
        let result = self.div(other)?;
        // Only a real float target rounds the quotient into itself.
        let result = if is_real_float_target {
            self.cast_inplace_result(result)?
        } else {
            result
        };
        self.commit_snapshot("div_", result)
    }
}

binary_operators!(Div::div, DivAssign::div_assign, div, div_);

crate::ops::add::scalar_rhs::scalar_methods!(
    3,
    div_scalar,
    div_scalar_,
    div_scalar_complex,
    div_scalar_complex_,
    div_scalar_complex128,
    div_scalar_complex128_,
    "div"
);
