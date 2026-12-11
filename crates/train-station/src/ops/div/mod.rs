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

/// Out-of-place broadcast true division (`torch.div` with `rounding_mode=None`).
///
/// Integer and Bool operands convert to F32 (round to nearest, ties to even) and the result is F32;
/// mixed integer dtypes promote first, and an integer with a float promotes to the float. Use
/// [`Tensor::div_trunc`] or [`Tensor::div_floor`] for an integer quotient. A half divided by a
/// single-element operand of another real dtype divides by that operand's value converted to F32,
/// never by its rounding to the half, and rounds the quotient once, as ATen does.
///
/// A zero divisor of a real dtype is not an error: the quotient is the IEEE one (`x / 0` is `+-inf`
/// with the sign of `x` times the sign of the zero, and `0 / 0` is NaN), for float, half and
/// integer dtypes alike. A complex zero divisor gives the component results `(re / +0, im / +0)`,
/// ignoring the signs of both denominator zeros.
///
/// Applied through [`Tensor::div`] and [`Tensor::div_`].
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
    /// Out-of-place broadcast true division (`torch.div`, no rounding mode).
    ///
    /// Integer and Bool operands give a floating result. Real zero divisors give the IEEE quotient;
    /// see [`Div`](crate::Div).
    ///
    /// # Errors
    ///
    /// [`ErrorKind::Shape`](crate::ErrorKind::Shape) if the operands do not broadcast;
    /// [`ErrorKind::Dtype`](crate::ErrorKind::Dtype) if the dtype pair is not supported or cannot
    /// be promoted; [`ErrorKind::Device`](crate::ErrorKind::Device) if the operands are on
    /// different devices or on a device the operation does not support.
    pub fn div(&self, other: &Tensor) -> Result<Self, TensorError> {
        if original_scalar::applies(self, other)
            && let Some(quotient) = original_scalar::evaluate::<Div>(self, other, Tensor::div)?
        {
            return Ok(quotient);
        }
        self.apply_inputs(Div, &[other])
    }

    /// In-place [`Tensor::div`]: writes the result into `self`.
    ///
    /// The quotient is computed in the promoted dtype and rounds once into a real float `self`, so
    /// a wider real float operand is accepted and a complex one is refused. An integer or Bool
    /// `self` is refused for every operand because the quotient is a float. A complex `self`
    /// requires the computed dtype to be its own.
    ///
    /// # Errors
    ///
    /// As [`Tensor::div`], plus [`ErrorKind::Shape`](crate::ErrorKind::Shape) if the result would
    /// expand `self`, [`ErrorKind::Dtype`](crate::ErrorKind::Dtype) if the result cannot be stored
    /// in `self`'s dtype, and [`ErrorKind::Gradient`](crate::ErrorKind::Gradient) if `self` is a
    /// requires-grad leaf while gradient recording is on. Shape errors are reported before dtype
    /// errors. A failed call leaves `self` unchanged.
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
    "div",
    "True division always gives a floating or complex dtype.",
    ""
);
