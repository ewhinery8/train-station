//! Dtype promotion for the integer oracle (Astra section 5), derived from ranges, and the
//! rank-zero rule of ATen's `result_type`.

use crate::correctness::oracle::int_cast::{Class, NUMERICS, Numeric, numeric};
use crate::correctness::oracle::int_exact::Wide;

/// The dtype two operands promote to under the workspace rule (Astra section 5), or `None`
/// when an explicit cast is needed. Bool takes part as U8.
///
/// Derived from ranges rather than from the library's formula: floats win by width; integers of
/// one signedness take the wider; a signed and an unsigned integer take the narrowest signed
/// dtype whose range holds both.
pub(crate) fn promotion(first: &Numeric, second: &Numeric) -> Option<&'static Numeric> {
    let as_unsigned = |entry: &Numeric| {
        if entry.class == Class::Bool {
            numeric("u8")
        } else {
            numeric(entry.name)
        }
    };
    let (first, second) = (as_unsigned(first), as_unsigned(second));
    let precision = |entry: &Numeric| match entry.class {
        Class::Float(format) => Some(format.precision),
        _ => None,
    };

    match (precision(first), precision(second)) {
        (Some(left), Some(right)) => return Some(if left >= right { first } else { second }),
        (Some(_), None) => return Some(numeric(first.name)),
        (None, Some(_)) => return Some(numeric(second.name)),
        (None, None) => {}
    }

    let (left, right) = (first.int_spec()?, second.int_spec()?);

    if left.signed == right.signed {
        return Some(if left.bits >= right.bits {
            first
        } else {
            second
        });
    }

    let lowest = Wide::min_of(left).min(Wide::min_of(right));
    let highest = Wide::max_of(left).max(Wide::max_of(right));

    NUMERICS
        .iter()
        .filter(|entry| matches!(entry.class, Class::Int(spec) if spec.signed))
        .find(|entry| {
            entry
                .int_spec()
                .is_some_and(|spec| Wide::min_of(spec) <= lowest && Wide::max_of(spec) >= highest)
        })
}

/// The category of ATen's `result_type`: Bool below the integers below the floats.
fn category(entry: &Numeric) -> u8 {
    match entry.class {
        Class::Bool => 0,
        Class::Int(_) => 1,
        Class::Float(_) => 2,
        Class::Complex(_) => 3,
    }
}

/// The dtype the operands of a pairwise operation are converted to, given which of them are
/// rank zero (ATen's `result_type`, `aten/src/ATen/native/TypeProperties.cpp`): a rank-zero
/// operand does not outrank a dimensioned one inside its category or a lower one, so the
/// dimensioned dtype wins; a rank-zero operand of a higher category, and two operands of the
/// same rank class, promote by [`promotion`].
pub(crate) fn result_type(
    first: &Numeric,
    second: &Numeric,
    zero: (bool, bool),
) -> Option<&'static Numeric> {
    if zero.0 != zero.1 {
        let (dimensioned, scalar) = if zero.0 {
            (second, first)
        } else {
            (first, second)
        };
        if category(scalar) <= category(dimensioned) {
            return Some(numeric(dimensioned.name));
        }
    }

    promotion(first, second)
}

#[cfg(test)]
mod tests;
