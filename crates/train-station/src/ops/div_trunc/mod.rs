//! Out-of-place broadcast division rounded toward zero (`torch.div(rounding_mode="trunc")`).

use crate::dtype::HALF_FLOAT_INTEGER_DTYPES;
use crate::error::TensorError;
use crate::gradtrack::{
    Differentiation, RequestedDifferentiation, SaveRequirements, SaveSet, SavedValue,
};
use crate::layout::Layout;
use crate::operation::{
    Arity, DeviceDomain, DtypeDomain, EffectSet, FailureBehavior, InferredOutputs, Operation,
    OperationDomain, OperationIdentity, OperationKey, OperationSpec, OutputAlias, Promotion,
    RankConstraint, TensorSpec,
};
use crate::ops::{
    shared::int::engine::OutputKind,
    shared::int::infer::{Operands, infer_half_float_or_integer_pair},
    shared::original_scalar,
    shared::predicate::{CPU_DEVICES, unit_attrs},
    shared::zero_adjoint,
};
use crate::runtime::RuntimeBuilder;
use crate::tensor::Tensor;

mod kernels;

/// Out-of-place broadcast division rounded toward zero (`torch.div` with `rounding_mode="trunc"`)
/// on the ten integer dtypes, F32, F64, F16 and BF16.
///
/// A mixed pair promotes to the dtype of PyTorch's `result_type`: mixed integer dtypes through
/// [`Catalog::promoted_dtype`](crate::runtime::Catalog::promoted_dtype), and an integer with a
/// float or F32 with F64 in the float dtype (the integer rounded to it first). Two halves of one
/// format, or a half with an integer, Bool or rank-zero operand, give that half; a single-element
/// divisor is converted to F32 from its original value, never from its rounding to the half. Bool
/// is not a division operand. A float result is `trunc(left / right)` in that dtype with IEEE
/// infinities and NaN, so a float zero divisor gives `+-inf` (`0 / 0` is NaN) as in PyTorch.
///
/// An integer zero divisor, and a signed minimum divided by -1, are
/// [`ErrorKind::Execution`](crate::ErrorKind::Execution) at the lowest logical position, which is
/// why the operation is [`FailureBehavior::ContentFallible`]. A failed evaluation publishes
/// nothing.
///
/// The gradient with respect to each floating input is zero, and higher-order differentiation is
/// unsupported; integers have no gradients. Applied through [`Tensor::div_trunc`] and
/// [`Tensor::div_trunc_`].
#[derive(Clone, Copy, Debug, Default, Eq, Hash, PartialEq)]
pub struct DivTrunc;

pub use kernels::cpu::{
    DivTruncCpuAvx2Kernel, DivTruncCpuAvx512Kernel, DivTruncCpuScalarKernel, DivTruncCpuSseKernel,
};
pub use kernels::f64::{
    DivTruncF64CpuAvx2Kernel, DivTruncF64CpuAvx512Kernel, DivTruncF64CpuScalarKernel,
    DivTruncF64CpuSseKernel,
};
pub use kernels::int::DivTruncIntCpuPortableKernel;

pub(super) const DIV_TRUNC: OperationIdentity = OperationIdentity {
    name: "div_trunc",
    version: "1.0.0",
};

impl Operation for DivTrunc {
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
        infer_half_float_or_integer_pair("div_trunc", inputs, (Operands::Pair, OutputKind::Input))
    }

    fn key(_attributes: &Self::Attributes) -> Option<OperationKey> {
        Some(OperationKey::new([]))
    }
}

impl Differentiation for DivTrunc {
    const SAVE: SaveRequirements = SaveRequirements::new(SaveSet::none(2), SaveSet::none(1));
    const EDGES: SaveSet = SaveSet::all(2);
    const REQUESTED: Option<RequestedDifferentiation<()>> = Some(RequestedDifferentiation {
        save: zero_adjoint::save_layout,
        vjp: zero_adjoint::requested_zero,
    });

    fn vjp(
        _attributes: &Self::Attributes,
        saved: &[SavedValue],
        _cotangents: &[Tensor],
    ) -> Result<Vec<Tensor>, TensorError> {
        zero_adjoint::binary_zero(saved)
    }
}

pub(crate) fn install_div_trunc(builder: &mut RuntimeBuilder) -> Result<(), TensorError> {
    builder.register_operation::<DivTrunc>(OperationSpec {
        identity: DIV_TRUNC,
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
    kernels::cpu::install_kernels(builder)?;
    kernels::f64::install_kernels(builder)?;
    kernels::int::install_int_kernels(builder)?;
    builder.register_differentiation::<DivTrunc>()
}

impl Tensor {
    /// Out-of-place broadcast division rounded toward zero (`torch.div` with
    /// `rounding_mode="trunc"`).
    ///
    /// See [`DivTrunc`](crate::ops::DivTrunc) for dtype promotion and zero-divisor behavior.
    ///
    /// # Errors
    ///
    /// [`ErrorKind::Shape`](crate::ErrorKind::Shape) if the operands do not broadcast, even when
    /// their dtype has no quotient (two Bools), as in ATen.
    /// [`ErrorKind::Dtype`](crate::ErrorKind::Dtype) for an unsupported pair.
    /// [`ErrorKind::Device`](crate::ErrorKind::Device) for a device mismatch or a non-CPU
    /// operand.
    /// [`ErrorKind::Execution`](crate::ErrorKind::Execution), at evaluation, for an integer zero
    /// divisor or a signed minimum divided by -1.
    pub fn div_trunc(&self, other: &Tensor) -> Result<Self, TensorError> {
        if original_scalar::applies(self, other)
            && let Some(quotient) =
                original_scalar::evaluate::<DivTrunc>(self, other, Tensor::div_trunc)?
        {
            return Ok(quotient);
        }
        self.apply_inputs(DivTrunc, &[other])
            .map_err(|error| self.shape_before_dtype("div_trunc", (other, error)))
    }

    /// In-place [`Tensor::div_trunc`]: writes the result into `self`.
    ///
    /// The quotient is computed and truncated in the promoted dtype, then rounds into a real float
    /// `self` or wraps into an integer `self` (a wider integer or Bool operand included). A complex
    /// operand into a real float `self`, a float or complex operand into an integer `self`, and a
    /// Bool `self` are refused.
    ///
    /// # Errors
    ///
    /// As [`Tensor::div_trunc`], plus [`ErrorKind::Shape`](crate::ErrorKind::Shape) if the result
    /// would expand `self`, [`ErrorKind::Dtype`](crate::ErrorKind::Dtype) if the result cannot be
    /// stored in `self`'s dtype, and [`ErrorKind::Gradient`](crate::ErrorKind::Gradient) if `self`
    /// is a requires-grad leaf while gradient recording is on. Shape errors are reported before
    /// dtype errors. A failed call leaves `self` unchanged.
    pub fn div_trunc_(&mut self, other: &Tensor) -> Result<(), TensorError> {
        let caps = self.dtype().caps();
        if caps.boolean {
            return self.refuse_inplace_float_quotient("div_trunc_", other);
        }
        let casts_result = caps.real_float || caps.integer;
        if casts_result {
            self.check_inplace_cast_dtype("div_trunc_", other)?;
        } else {
            self.check_inplace_dtype("div_trunc_", other)?;
        }

        if caps.integer {
            // An integer quotient can fail at a zero divisor, and ATen reports an expanding
            // source before it evaluates anything.
            self.check_inplace_extent("div_trunc_", other)?;
        }

        crate::gradtrack::pilot(self)?;
        let result = self.div_trunc(other)?;
        // A real float target rounds the truncated quotient into itself and an integer target
        // wraps it; a complex target never reaches `div_trunc`.
        let result = if casts_result {
            self.cast_inplace_result(result)?
        } else {
            result
        };

        self.commit_snapshot("div_trunc_", result)
    }
}

/// Whether `dividend` is a half and `divisor` a single-element operand of another real dtype that
/// leaves the half result, the call whose native single-element path reads the divisor's
/// original value.
pub(super) fn has_original_scalar_divisor(dividend: &Tensor, divisor: &Tensor) -> bool {
    original_scalar::applies(dividend, divisor)
        && original_scalar::result_in_first_dtype(dividend, divisor, Promotion::Pairwise)
}
