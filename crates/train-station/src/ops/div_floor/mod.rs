//! Broadcast floor division of F32/F64, same-half and integer operands.

use crate::dtype::HALF_FLOAT_INTEGER_DTYPES;
use crate::error::TensorError;
use crate::layout::Layout;
use crate::operation::{
    Arity, DeviceDomain, DtypeDomain, EffectSet, FailureBehavior, InferredOutputs, Operation,
    OperationDomain, OperationIdentity, OperationKey, OperationSpec, OutputAlias, Promotion,
    RankConstraint, TensorSpec,
};
use crate::ops::shared::original_scalar;
use crate::runtime::RuntimeBuilder;
use crate::tensor::Tensor;

mod derivative;
pub(super) mod element;
pub(super) mod forward;
pub(super) mod kernels;
#[cfg(test)]
mod tests;

pub use kernels::int::DivFloorIntCpuPortableKernel;
pub(crate) use kernels::int::install_int_kernels as install_div_floor_int;

pub use kernels::{
    DivFloorCpuAvx2Kernel, DivFloorCpuAvx512Kernel, DivFloorCpuScalarKernel, DivFloorCpuSseKernel,
    DivFloorF64CpuAvx2Kernel, DivFloorF64CpuAvx512Kernel, DivFloorF64CpuScalarKernel,
    DivFloorF64CpuSseKernel,
};

/// Floor division (`torch.div(a, b, rounding_mode="floor")`) on F32/F64, F16/Bf16 and ten integer
/// dtypes.
///
/// For floats the quotient is rebuilt from the rounded remainder, as `c10::div_floor_floating` does;
/// it is not the one-rounding `floor(a / b)` (`6 / 0.3f32` gives 19, not 20). A floating zero divisor
/// gives the IEEE quotient; a zero quotient has the sign of `a / b`. Infinite dividends and
/// NaN operands give NaN. Every float ISA uses the same scalar element rule.
///
/// Two `F16` or two `Bf16` operands give that half, in ATen's two classes selected by the divisor's
/// layout: a single-element divisor (one element, or every extent above one at stride zero) runs the
/// F32 rule once and narrows once; any other divisor rounds every step of the rule to the half. A
/// half call runs serially with the same body on every ISA entry.
///
/// A mixed pair promotes to the dtype of PyTorch's `result_type` before the operation (the
/// catalog's rank-zero rule): two different integers, an integer or Bool with a float, and `F32`
/// with `F64` give the wider kind; two different halves give `F32` and a half with a dimensioned
/// `F32`/`F64` that float. A half with an integer or Bool, and a dimensioned half with a
/// rank-zero float of another dtype, stay that half. A half dividend over a single-element
/// divisor of another real dtype whose result stays that half divides by the F32 value of the
/// divisor's original, never by its rounding to the half (ATen's `original_scalar_value`); every
/// other converted operand is rounded to the result dtype first. Pure Bool and complex operands
/// are refused. Integers never pass through floats for an integer result. Signed MIN/-1 returns
/// MIN without trapping; a zero integer divisor fails with [`crate::ErrorKind::Execution`] at the
/// lowest logical index, publishing no output.
///
/// Floating requested input gradients are present positive zeros at each input's own shape and
/// dtype (an original-scalar divisor keeps its dtype), including for nonfinite seeds; only
/// shape/dtype metadata is saved. Higher-order differentiation is unsupported; integers have no
/// gradients. In-place [`Tensor::div_floor_`] rebinds a snapshot.
#[derive(Clone, Copy, Debug, Default, Eq, Hash, PartialEq)]
pub struct DivFloor;

const DIV_FLOOR: OperationIdentity = OperationIdentity {
    name: "div_floor",
    version: "1.0.0",
};

impl Operation for DivFloor {
    const PROMOTION: Promotion = Promotion::Pairwise;
    const FAILURE: FailureBehavior = FailureBehavior::ContentFallible;
    type Attributes = ();
    type Output = Tensor;

    #[inline]
    fn attributes(&self) -> &Self::Attributes {
        crate::ops::shared::predicate::unit_attrs()
    }

    fn infer(
        _attributes: &Self::Attributes,
        inputs: &[TensorSpec<&Layout>],
    ) -> Result<InferredOutputs, TensorError> {
        crate::ops::shared::int::infer::infer_half_float_or_integer_pair(
            "div_floor",
            inputs,
            (
                crate::ops::shared::int::infer::Operands::Pair,
                crate::ops::shared::int::engine::OutputKind::Input,
            ),
        )
    }

    fn key(_attributes: &Self::Attributes) -> Option<OperationKey> {
        Some(OperationKey::new([]))
    }
}

pub(crate) fn install_div_floor(builder: &mut RuntimeBuilder) -> Result<(), TensorError> {
    builder.register_operation::<DivFloor>(OperationSpec {
        identity: DIV_FLOOR,
        domain: OperationDomain {
            dtypes: DtypeDomain::OneOf(HALF_FLOAT_INTEGER_DTYPES),
            devices: DeviceDomain::OneOf(crate::ops::shared::predicate::CPU_DEVICES),
            ranks: RankConstraint::Any,
        },
        effects: EffectSet::PURE,
        failure: FailureBehavior::ContentFallible,
        input_arity: Arity::Exact(2),
        aliases: &[OutputAlias::Fresh],
    })?;

    kernels::install(builder)?;
    builder.register_differentiation::<DivFloor>()
}

impl Tensor {
    /// Broadcast floor division on F32/F64, halves and integers with rank-sensitive mixed
    /// promotion.
    ///
    /// # Errors
    ///
    /// [`crate::ErrorKind::Dtype`] for unsupported pairs, [`crate::ErrorKind::Device`], [`crate::ErrorKind::Shape`],
    /// or [`crate::ErrorKind::Execution`] for different runtimes or a zero integer divisor. Two operands that do not broadcast report the shape even when their dtype has no floor quotient (two Bools), as ATen does.
    pub fn div_floor(&self, other: &Tensor) -> Result<Self, TensorError> {
        if original_scalar::applies(self, other)
            && let Some(quotient) =
                original_scalar::evaluate::<DivFloor>(self, other, Tensor::div_floor)?
        {
            return Ok(quotient);
        }
        self.apply_inputs(DivFloor, &[other])
            .map_err(|error| self.shape_before_dtype("div_floor", (other, error)))
    }

    /// Snapshot in-place floor division. `other` may broadcast; this handle never expands.
    ///
    /// A failed call leaves the old handle, aliases and gradient state unchanged. A real float or
    /// integer target follows ATen's `canCast`: the quotient is computed and floored in the
    /// promoted dtype and converts once into the target, so a wider real float
    /// (`f32.div_floor_(f64)`) rounds into it and a wider integer (`i32.div_floor_(i64)`, a Bool
    /// source) wraps into it, while a complex source into a real float target and a float or
    /// complex source into an integer target are refused. Bool and complex targets have no
    /// floor quotient and are refused for every source. A refused or invalid call reports the
    /// shape (an invalid broadcast or a source that would expand this handle) before the dtype.
    /// An integer zero divisor or `MIN / -1` fails at evaluation and leaves the target as it was.
    ///
    /// # Errors
    ///
    /// As [`Tensor::div_floor`], plus [`crate::ErrorKind::Dtype`] for a result-dtype change and
    /// [`crate::ErrorKind::Gradient`] when the leaf mutation policy forbids the update.
    pub fn div_floor_(&mut self, other: &Tensor) -> Result<(), TensorError> {
        let caps = self.dtype().caps();
        if caps.boolean {
            return self.refuse_inplace_float_quotient("div_floor_", other);
        }
        if caps.complex {
            // The leaf-mutation check precedes ATen's operation-domain error.
            crate::gradtrack::pilot(self)?;
            return self.refuse_inplace_float_quotient("div_floor_", other);
        }
        let casts_result = caps.real_float || caps.integer;
        if casts_result {
            self.check_inplace_cast_dtype("div_floor_", other)?;
        } else {
            self.check_inplace_dtype("div_floor_", other)?;
        }
        if caps.integer {
            // An integer quotient can fail at a zero divisor, and ATen reports an expanding
            // source before it evaluates anything.
            self.check_inplace_extent("div_floor_", other)?;
        }

        crate::gradtrack::pilot(self)?;
        let result = self.div_floor(other)?;
        // A real float target rounds the floored quotient into itself and an integer target
        // wraps it.
        let result = if casts_result {
            self.cast_inplace_result(result)?
        } else {
            result
        };

        self.commit_snapshot("div_floor_", result)
    }
}
