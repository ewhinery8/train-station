//! Value-branch result types and conversion; the Bool condition never participates.

use crate::dtype::{Dtype, DtypeIdentity, F32_DTYPE, NumericKind, promote};
use crate::error::{ErrorKind, TensorError};
use crate::layout::Layout;
use crate::operation::TensorSpec;

pub(super) type Conversion = unsafe fn(*const u8, *mut u8, usize) -> bool;

pub(super) fn result_dtype(
    taken: &TensorSpec<&Layout>,
    other: &TensorSpec<&Layout>,
) -> Result<&'static Dtype, TensorError> {
    if taken.dtype == F32_DTYPE.identity() && other.dtype == F32_DTYPE.identity() {
        return Ok(&F32_DTYPE);
    }

    let kind = |identity| {
        NumericKind::from_identity(identity).ok_or_else(|| {
            TensorError::new(
                ErrorKind::Dtype,
                "where_cond requires built-in value dtypes",
            )
        })
    };
    let (left, right) = (kind(taken.dtype)?, kind(other.dtype)?);

    if left == right {
        return Ok(left.dtype());
    }

    if taken.shape().is_empty() != other.shape().is_empty() {
        let (dimensioned, scalar) = if taken.shape().is_empty() {
            (right, left)
        } else {
            (left, right)
        };
        let higher = dimensioned.dtype().caps();
        let lower = scalar.dtype().caps();

        // ATen result_type combines tensor rank classes before promoting within a class.
        if higher.complex
            || (higher.real_float && !lower.complex)
            || (higher.integer && (lower.integer || lower.boolean))
        {
            return Ok(dimensioned.dtype());
        }

        if higher.real_float && lower.complex {
            return Ok(if dimensioned == NumericKind::F64 {
                NumericKind::C128
            } else {
                NumericKind::C64
            }
            .dtype());
        }

        if lower.complex {
            return Ok(scalar.dtype());
        }
    }

    let wide_unsigned =
        |kind| matches!(kind, NumericKind::U16 | NumericKind::U32 | NumericKind::U64);

    // ATen permits same-dtype wide unsigned selection and float promotion, but has no
    // promoteTypes entry for a different non-float partner in the same rank class.
    if (wide_unsigned(left) || wide_unsigned(right))
        && !(left.dtype().caps().real_float || right.dtype().caps().real_float)
    {
        return Err(TensorError::new(
            ErrorKind::Dtype,
            "where_cond values have no common dtype",
        ));
    }

    // Bool is the lowest category for selection, as for joins, rather than arithmetic U8.
    let result = if left == NumericKind::Bool {
        Some(right)
    } else if right == NumericKind::Bool {
        Some(left)
    } else {
        promote(left, right)
    };

    result
        .map(NumericKind::dtype)
        .ok_or_else(|| TensorError::new(ErrorKind::Dtype, "where_cond values have no common dtype"))
}

pub(super) fn conversion(source: DtypeIdentity, target: DtypeIdentity) -> Option<Conversion> {
    if source == target {
        return None;
    }

    Some(crate::ops::cast::promotion_block(
        NumericKind::from_identity(source).expect("inference checked the source dtype"),
        NumericKind::from_identity(target).expect("inference selected the output dtype"),
    ))
}
