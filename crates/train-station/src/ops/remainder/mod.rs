//! Floor `remainder`. Sign of the divisor; a float `/0` is NaN, an integer `/0` is rejected.
//! `F16`, `Bf16`, `F32`, `F64` and the ten integers (not Bool).

use crate::dtype::{BF16_DTYPE, F16_DTYPE, F64_DTYPE, HALF_FLOAT_INTEGER_DTYPES};
use crate::error::{ErrorKind, TensorError};
use crate::gradtrack::{Differentiation, SaveRequirements, SaveSet, SavedValue, sum_to};
use crate::layout::Layout;
use crate::operation::{
    Arity, DeviceDomain, DtypeDomain, EffectSet, FailureBehavior, InferredOutputs, Operation,
    OperationDomain, OperationIdentity, OperationKey, OperationSpec, OutputAlias, Promotion,
    RankConstraint, TensorSpec,
};
use crate::ops::shared::operators::binary_operators;
use crate::ops::shared::predicate::{CPU_DEVICES, unit_attrs};
use crate::runtime::RuntimeBuilder;
use crate::tensor::Tensor;

mod infer;
mod kernels;
mod original_divisor;
#[cfg(test)]
mod tests;

use infer::infer_pair;

pub use kernels::int::RemainderIntCpuPortableKernel;
pub(crate) use kernels::int::install_int_kernels as install_remainder_int;
pub use kernels::{
    RemainderCpuAvx2Kernel, RemainderCpuAvx512Kernel, RemainderCpuScalarKernel,
    RemainderCpuSseKernel, RemainderF64CpuAvx2Kernel, RemainderF64CpuAvx512Kernel,
    RemainderF64CpuScalarKernel, RemainderF64CpuSseKernel,
};

/// Broadcast floor `remainder` (`torch.remainder`): `a - b * floor(a / b)` with the sign of the
/// divisor, which is [`Fmod`](crate::Fmod) plus the divisor when the modulus is nonzero and its
/// sign differs from the divisor's.
///
/// Runs on `F16`, `Bf16`, `F32`, `F64` and the ten integer dtypes. A mixed pair promotes to the
/// dtype of PyTorch's `result_type` first (a rank-zero `F64` beside an `F32` tensor is rounded to
/// `F32`; mixed integer dtypes through the catalog table; an integer beside a float in the float
/// dtype).
///
/// Two `F16` or two `Bf16` operands give that half: each element widens exactly, takes the `F32`
/// floor remainder and narrows once (the only rounding), with no single-element-divisor class.
/// Every F32-family ISA entry runs this one serial body. A half composes its divisor gradient in
/// the half: the half `div_floor` quotient of the saved operands, the product with the incoming
/// gradient rounded once, the exact negation, summed over broadcast axes in the half.
///
/// Integer operands give the exact floor remainder: the truncating remainder plus the divisor
/// when it is nonzero and its sign differs from the divisor's (`-7 % 3 == 2`, `7 % -3 == -2`),
/// the truncating answer for an unsigned pair, and 0 for a signed `MIN % -1` (never a trap). A
/// zero integer divisor rejects the pair with [`ErrorKind::Execution`] at the lowest index,
/// publishes no output and leaves an in-place target unchanged. Integers carry no gradient.
///
/// A zero divisor (including `-0`) and an infinite dividend give NaN; a finite dividend over an
/// infinite divisor of the other sign gives that infinity; an exact multiple keeps the dividend's
/// zero sign. A tiny negative modulus rounds onto the divisor (`-1e-30 % 1 == 1`). No float
/// kernel checks a divisor, but the integer kernel rejects a zero one, so the operation is
/// [`FailureBehavior::ContentFallible`].
///
/// The vector lane of ATen answers NaN where the finite quotient overflows; this operation does
/// not copy that lane, and every finite pair has the scalar answer, as for
/// `fmod`.
///
/// Piecewise differentiable: `∂r/∂a = 1`, `∂r/∂b = -div_floor(a, b)`, where the quotient is the c10
/// `div_floor_floating` sequence ATen's `-grad * self.div(other, "floor")` uses, not `floor(a / b)`
/// or `(a - r) / b`. A zero divisor gives the IEEE quotient `a / 0`, so the divisor gradient is
/// infinite or NaN.
#[derive(Clone, Copy, Debug, Default, Eq, Hash, PartialEq)]
pub struct Remainder;

const REMAINDER: OperationIdentity = OperationIdentity {
    name: "remainder",
    version: "1.0.0",
};

impl Operation for Remainder {
    const PROMOTION: Promotion = Promotion::Pairwise;
    const FAILURE: FailureBehavior = FailureBehavior::ContentFallible;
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
        infer_pair("remainder", inputs)
    }

    fn key(_attributes: &Self::Attributes) -> Option<OperationKey> {
        Some(OperationKey::new([]))
    }
}

impl Differentiation for Remainder {
    const SAVE: SaveRequirements = SaveRequirements::new(SaveSet::all(2), SaveSet::none(1));
    const EDGES: SaveSet = SaveSet::all(2);

    fn vjp(
        _attributes: &Self::Attributes,
        saved: &[SavedValue],
        cotangents: &[Tensor],
    ) -> Result<Vec<Tensor>, TensorError> {
        let seed = cotangents.first().ok_or_else(|| {
            TensorError::new(ErrorKind::Gradient, "remainder cotangent is missing")
        })?;
        let left = saved[0].tensor()?;
        let right = saved[1].tensor()?;

        // `-seed * div_floor(left, right)`, composed as ATen does: the seed times the
        // quotient, then the exact negation, which equals `(-seed) * quotient` bit for bit,
        // signed zeros included.
        let half = left.dtype().identity() == F16_DTYPE.identity()
            || left.dtype().identity() == BF16_DTYPE.identity();
        let divisor_gradient = if half {
            // The quotient comes from the saved operands, not their expansions: the half
            // `div_floor` picks its rounding class from the divisor's own layout, as ATen's
            // `self.div(other, "floor")` does. The `-1` has the seed's half dtype, so a
            // rank-zero seed is not promoted to F32.
            let quotient = left.div_floor(&right)?;
            let minus_one = Tensor::scalar(-1.0f32)?.cast(seed.dtype())?;
            seed.mul(&quotient)?.mul(&minus_one)?
        } else {
            let quotient = left
                .expand(seed.shape())?
                .div_floor(&right.expand(seed.shape())?)?;
            let minus_one = if seed.dtype().identity() == F64_DTYPE.identity() {
                Tensor::scalar(-1.0f64)?
            } else {
                Tensor::scalar(-1.0f32)?
            };
            seed.mul(&quotient)?.mul(&minus_one)?
        };

        let divisor_gradient = sum_to(&divisor_gradient, right.shape())?;
        Ok(vec![
            sum_to(seed, left.shape())?,
            // A half call recorded over its original divisor returns that divisor's dtype.
            if divisor_gradient.dtype().identity() == right.dtype().identity() {
                divisor_gradient
            } else {
                divisor_gradient.cast(right.dtype())?
            },
        ])
    }
}

pub(crate) fn install_remainder(builder: &mut RuntimeBuilder) -> Result<(), TensorError> {
    builder.register_operation::<Remainder>(OperationSpec {
        identity: REMAINDER,
        domain: OperationDomain {
            dtypes: DtypeDomain::OneOf(HALF_FLOAT_INTEGER_DTYPES),
            devices: DeviceDomain::OneOf(CPU_DEVICES),
            ranks: RankConstraint::Any,
        },
        effects: EffectSet::PURE,
        failure: FailureBehavior::ContentFallible,
        input_arity: Arity::Exact(2),
        aliases: &[OutputAlias::Fresh],
    })?;
    kernels::install(builder)?;
    crate::ops::add::scalar_rhs::install::<4>(builder)?;
    builder.register_differentiation::<Remainder>()
}

impl Tensor {
    /// Out-of-place broadcast floor remainder with the sign of the divisor (`torch.remainder`).
    ///
    /// A float zero divisor gives NaN; an integer one is an error. Bool and complex operands are
    /// refused.
    ///
    /// # Errors
    ///
    /// [`ErrorKind::Shape`] if the operands do not broadcast; [`ErrorKind::Dtype`] if the dtype
    /// pair is not supported or cannot be promoted; [`ErrorKind::Device`] if the operands are on
    /// different devices or on a device the operation does not support. An integer zero divisor is
    /// an [`ErrorKind::Execution`] error at evaluation.
    pub fn remainder(&self, other: &Tensor) -> Result<Self, TensorError> {
        if original_divisor::applies(self, other) {
            return original_divisor::remainder(self, other);
        }

        self.apply_inputs(Remainder, &[other])
            .map_err(|error| self.shape_before_dtype("remainder", (other, error)))
    }

    /// In-place [`Tensor::remainder`]: writes the result into `self`.
    ///
    /// The remainder is computed in the promoted dtype, then rounds into a float `self` or wraps
    /// into an integer `self`. An integer `self` accepts a wider integer or Bool operand but
    /// refuses a float or complex one; a Bool `self` refuses every operand.
    ///
    /// # Errors
    ///
    /// As [`Tensor::remainder`], plus [`ErrorKind::Shape`] if the result would expand `self`,
    /// [`ErrorKind::Dtype`] if the result cannot be cast to `self`'s dtype, and
    /// [`ErrorKind::Gradient`] if `self` is a requires-grad leaf while gradient recording is on.
    /// Shape errors are reported before dtype errors and an integer zero divisor. A failed call
    /// leaves `self` unchanged.
    pub fn remainder_(&mut self, other: &Tensor) -> Result<(), TensorError> {
        let caps = self.dtype().caps();
        if caps.boolean {
            return self.refuse_inplace_float_quotient("remainder_", other);
        }

        let casts_result = caps.real_float || caps.integer;
        if casts_result {
            self.check_inplace_cast_dtype("remainder_", other)?;
        } else {
            self.check_inplace_dtype("remainder_", other)?;
        }
        if caps.integer {
            self.check_inplace_extent("remainder_", other)?;
        }

        crate::gradtrack::pilot(self)?;
        let result = self.remainder(other)?;
        let result = if casts_result {
            self.cast_inplace_result(result)?
        } else {
            result
        };

        self.commit_snapshot("remainder_", result)
    }
}

binary_operators!(Rem::rem, RemAssign::rem_assign, remainder, remainder_);

crate::ops::add::scalar_rhs::scalar_methods!(
    4,
    remainder_scalar,
    remainder_scalar_,
    remainder_scalar_complex,
    remainder_scalar_complex_,
    remainder_scalar_complex128,
    remainder_scalar_complex128_,
    "remainder",
    "",
    " An integer zero divisor is an [`ErrorKind::Execution`](crate::ErrorKind::Execution) error at evaluation."
);
