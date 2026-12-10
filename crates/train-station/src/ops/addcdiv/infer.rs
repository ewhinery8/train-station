//! Ranked dtype of `self + (value * t1) / t2`, then the broadcast layout.
//!
//! Tensor operands follow `Catalog::result_dtype`: a rank-zero operand does not outrank a
//! dimensioned one inside a category, and a rank-zero `C128` beside a real float below `F64`
//! yields that float's complex width. The scalar is applied after that fold. A float scalar
//! promotes Bool and integers to F32 when one factor is already floating. An integer scalar
//! keeps the tensor dtype. Both `t1` and `t2` integral, including Bool, is refused: LibTorch
//! rejects integer division before promotion, including when `value` is a float.

use crate::dtype::{NumericKind, promote};
use crate::error::{ErrorKind, TensorError};
use crate::layout::Layout;
use crate::operation::TensorSpec;
use crate::ops::shared::broadcast::infer_broadcast3;
use crate::runtime::CPU_DEVICE;

use super::scalar::AddcdivScalar;

/// Output kind of three tensor operands and `value`.
pub(super) fn from_specs(
    inputs: &[TensorSpec<&Layout>],
    value: AddcdivScalar,
) -> Result<NumericKind, TensorError> {
    let [first, second, third] = inputs else {
        return Err(error(ErrorKind::Shape, "addcdiv requires three inputs"));
    };

    let operands = [operand(first)?, operand(second)?, operand(third)?];
    result_kind(operands, value)
}

/// Output kind from each operand's kind and whether that operand is rank zero.
pub(super) fn result_kind(
    operands: [(NumericKind, bool); 3],
    value: AddcdivScalar,
) -> Result<NumericKind, TensorError> {
    if is_integral(operands[1].0) && is_integral(operands[2].0) {
        return Err(error(ErrorKind::Dtype, "addcdiv does not divide integers"));
    }

    let folded = fold(fold(operands[0], operands[1])?, operands[2])?;
    apply_scalar(folded.0, value)
}

/// Contiguous output layout. The element stride is the result dtype's width.
pub(super) fn output_layout(
    shapes: (&[usize], &[usize], &[usize]),
    kind: NumericKind,
) -> Result<Layout, TensorError> {
    infer_broadcast3(shapes, kind.dtype().element_stride())
}

fn operand(spec: &TensorSpec<&Layout>) -> Result<(NumericKind, bool), TensorError> {
    if spec.device != CPU_DEVICE {
        return Err(error(ErrorKind::Device, "addcdiv requires cpu"));
    }

    let kind = NumericKind::from_identity(spec.dtype)
        .ok_or_else(|| error(ErrorKind::Dtype, "addcdiv requires a numeric dtype"))?;

    Ok((kind, spec.rank() == 0))
}

/// Kind, and whether the fold is still rank zero (both operands were).
fn fold(
    left: (NumericKind, bool),
    right: (NumericKind, bool),
) -> Result<(NumericKind, bool), TensorError> {
    Ok((ranked(left, right)?, left.1 && right.1))
}

fn ranked(
    left: (NumericKind, bool),
    right: (NumericKind, bool),
) -> Result<NumericKind, TensorError> {
    let (left_kind, left_zero) = left;
    let (right_kind, right_zero) = right;

    if left_kind == right_kind {
        return Ok(left_kind);
    }
    if left_zero != right_zero {
        let (dimensioned, scalar) = if left_zero {
            (right_kind, left_kind)
        } else {
            (left_kind, right_kind)
        };

        if category(scalar) <= category(dimensioned) {
            return Ok(dimensioned);
        }
        if scalar == NumericKind::C128 && is_real_float(dimensioned) {
            return promote(dimensioned, NumericKind::C64)
                .ok_or_else(|| error(ErrorKind::Dtype, "addcdiv operands have no common dtype"));
        }
    }

    promote(left_kind, right_kind)
        .ok_or_else(|| error(ErrorKind::Dtype, "addcdiv operands have no common dtype"))
}

fn apply_scalar(kind: NumericKind, value: AddcdivScalar) -> Result<NumericKind, TensorError> {
    match value {
        AddcdivScalar::Int(_) => {
            if kind == NumericKind::Bool {
                Err(error(ErrorKind::Dtype, "addcdiv does not accept bool"))
            } else {
                Ok(kind)
            }
        }
        AddcdivScalar::Float(_) => Ok(match kind {
            NumericKind::Bool
            | NumericKind::I8
            | NumericKind::U8
            | NumericKind::I16
            | NumericKind::U16
            | NumericKind::I32
            | NumericKind::U32
            | NumericKind::I64
            | NumericKind::U64
            | NumericKind::I128
            | NumericKind::U128 => NumericKind::F32,
            other => other,
        }),
        AddcdivScalar::Complex(_, _) => match kind {
            NumericKind::F64 => Ok(NumericKind::C128),
            NumericKind::F32 | NumericKind::F16 | NumericKind::Bf16 => Ok(NumericKind::C64),
            NumericKind::C64 | NumericKind::C128 => Ok(kind),
            _ => Err(error(
                ErrorKind::Dtype,
                "addcdiv complex value requires a floating tensor",
            )),
        },
    }
}

/// Bool 0, integer 1, real float 2, complex 3.
const fn category(kind: NumericKind) -> u8 {
    match kind {
        NumericKind::Bool => 0,
        NumericKind::I8
        | NumericKind::U8
        | NumericKind::I16
        | NumericKind::U16
        | NumericKind::I32
        | NumericKind::U32
        | NumericKind::I64
        | NumericKind::U64
        | NumericKind::I128
        | NumericKind::U128 => 1,
        NumericKind::F32 | NumericKind::F64 | NumericKind::F16 | NumericKind::Bf16 => 2,
        NumericKind::C64 | NumericKind::C128 => 3,
    }
}

const fn is_integral(kind: NumericKind) -> bool {
    !is_real_float(kind) && !matches!(kind, NumericKind::C64 | NumericKind::C128)
}

const fn is_real_float(kind: NumericKind) -> bool {
    matches!(
        kind,
        NumericKind::F32 | NumericKind::F64 | NumericKind::F16 | NumericKind::Bf16
    )
}

fn error(kind: ErrorKind, message: &'static str) -> TensorError {
    TensorError::new(kind, message)
}
