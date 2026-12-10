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
use crate::ops::shared::int::engine::OutputKind;
use crate::ops::shared::int::infer::{Operands, infer_half_float_or_integer_pair};
use crate::ops::shared::original_scalar;
use crate::ops::shared::predicate::{CPU_DEVICES, unit_attrs};
use crate::ops::shared::zero_adjoint;
use crate::runtime::RuntimeBuilder;
use crate::tensor::Tensor;

mod kernels;

/// Out-of-place broadcast division rounded toward zero (`torch.div(a, b, rounding_mode="trunc")`)
/// on the ten integer dtypes, `F32`, `F64`, `F16` and `Bf16`.
///
/// Two `F16` or two `Bf16` operands, a half with an integer or Bool, or a half with a rank-zero
/// operand of any real dtype (which the catalog's rank rule leaves a half result) give that
/// half, truncated as PyTorch does: a
/// divisor that is a single element (one element, or every extent above one at stride zero)
/// computes `narrow(trunc(f32 a / f32 b))`, any other divisor `trunc(narrow(f32 a / f32 b))`,
/// which rounds the quotient to the half before truncating. A single-element divisor of another
/// dtype than the dividend (an integer, Bool, `F32`, `F64` or the other half) divides by the F32
/// value of its original, never by its rounding to the half. A half with `F32`/`F64` of the same
/// rank promotes to the wider float, and the `F16` with the `Bf16` to `F32`.
///
/// A mixed pair promotes to the dtype of PyTorch's `result_type` before the operation: mixed
/// integer dtypes through the catalog table, an integer with a float or `F32` with `F64` in the
/// float dtype (the integer rounded to it first). Bool is not a division operand. A float result
/// is `trunc(left / right)` in that dtype with IEEE infinities and NaN, so a float zero divisor
/// gives `+-inf` (`0 / 0` is NaN) as in PyTorch. An
/// integer zero divisor and a signed minimum divided by -1 (whose quotient does not fit) are
/// [`crate::ErrorKind::Execution`] at the lowest logical position (PyTorch raises
/// `ZeroDivisionError` for the integers), which is why the operation stays
/// [`FailureBehavior::ContentFallible`]; no float kernel checks a divisor. Failed evaluation
/// publishes nothing. A floating requested input gradient is a present positive zero at that
/// input's own shape and dtype, including for nonfinite seeds; only shape/dtype metadata is saved
/// and an original-scalar divisor's gradient keeps the divisor's dtype. Integers have no
/// gradients and higher-order differentiation is unsupported.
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
    /// Out-of-place broadcast `div_trunc`.
    ///
    /// # Errors
    ///
    /// [`crate::ErrorKind::Dtype`], [`crate::ErrorKind::Device`] or [`crate::ErrorKind::Shape`], or [`crate::ErrorKind::Execution`] at evaluation for the rejected integer pair at the lowest logical position. Two operands that do not broadcast report the shape even when their dtype has no quotient (two Bools), as ATen does.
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

    /// Snapshot in-place `div_trunc`. `other` may broadcast; this handle never expands.
    ///
    /// A failed call leaves the previous handle unchanged. A real float or integer target
    /// follows ATen's `canCast`: the quotient is computed and truncated in the promoted dtype and
    /// converts once into the target, so a wider real float (`f32.div_trunc_(f64)`) rounds into
    /// it and a wider integer (`i32.div_trunc_(i64)`, a Bool source) wraps into it, while a
    /// complex source into a real float target and a float or complex source into an integer
    /// target are refused. A Bool target is refused for every source (ATen has no Bool
    /// truncating quotient). A refused or invalid call reports the shape (an invalid broadcast
    /// or a source that would expand this handle) before the dtype. An integer zero divisor or
    /// `MIN / -1` fails at evaluation and leaves the target as it was.
    ///
    /// # Errors
    ///
    /// As [`Tensor::div_trunc`], and [`crate::ErrorKind::Dtype`] if the result would not have this
    /// tensor's dtype.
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
