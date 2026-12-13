//! Independent expectations of the integer operations that divide, mask and shift: truncating
//! quotient and fmod by long division, bitwise operations on the bytes of the two's
//! complement bits, and shifts as exact multiplication and floor division by a power of two.
//! The candidate's `/`, `%`, `<<`, `>>` and `!` never take part.

use crate::correctness::oracle::int_exact::{IntSpec, Wide};

/// The truncating quotient of two values of `spec`, or `None` for a zero divisor and for the
/// signed minimum divided by -1 (whose quotient does not fit).
pub(crate) fn quotient(spec: IntSpec, left: Wide, right: Wide) -> Option<Wide> {
    let overflow = spec.signed && left == Wide::min_of(spec) && right == Wide::from_i128(-1);
    (!right.is_zero() && !overflow).then(|| left.divmod(right).0)
}

/// Exact mathematical floor quotient, before narrowing to an integer dtype. A zero divisor
/// has no quotient; a signed minimum over -1 remains representable in `Wide`.
pub(crate) fn floor_quotient(left: Wide, right: Wide) -> Option<Wide> {
    if right.is_zero() {
        return None;
    }

    let (quotient, remainder) = left.divmod(right);

    Some(
        if !remainder.is_zero() && remainder.is_negative() != right.is_negative() {
            quotient.sub(Wide::from_u128(1))
        } else {
            quotient
        },
    )
}

/// The truncating fmod (sign of the dividend), or `None` for a zero divisor. The minimum
/// divided by -1 has fmod 0.
pub(crate) fn fmod(left: Wide, right: Wide) -> Option<Wide> {
    (!right.is_zero()).then(|| left.divmod(right).1)
}

/// The floor remainder (sign of the divisor, the Python modulo), or `None` for a zero divisor:
/// the dividend minus the divisor times the floored quotient, with the floor taken from the
/// exact long division. The minimum divided by -1 has remainder 0.
pub(crate) fn floor_remainder(left: Wide, right: Wide) -> Option<Wide> {
    if right.is_zero() {
        return None;
    }

    let (quotient, remainder) = left.divmod(right);
    // The long division truncates; a nonzero remainder on the other side of zero from the
    // divisor means the exact quotient was negative, so the floor is one lower.
    let floored = if !remainder.is_zero() && remainder.is_negative() != right.is_negative() {
        quotient.sub(Wide::from_u128(1))
    } else {
        quotient
    };

    Some(left.sub(right.mul(floored)))
}

/// `op` applied to the bytes of the two values' `spec` bit patterns.
pub(crate) fn bitwise(spec: IntSpec, values: (Wide, Wide), op: fn(u8, u8) -> u8) -> Wide {
    let (left, right) = (values.0.to_bytes(spec), values.1.to_bytes(spec));
    let bytes: Vec<u8> = left
        .iter()
        .zip(&right)
        .map(|(left_byte, right_byte)| op(*left_byte, *right_byte))
        .collect();

    Wide::from_bytes(&bytes, spec.signed)
}

/// Every bit of the value of `spec` flipped (a Bool flips its one bit).
pub(crate) fn not(spec: IntSpec, bool_input: bool, value: Wide) -> Wide {
    if bool_input {
        return Wide::from_u128(u128::from(value.is_zero()));
    }

    // -x - 1 for a signed value, MAX - x for an unsigned one: the complement of the bits.
    if spec.signed {
        value.negated().sub(Wide::from_u128(1))
    } else {
        Wide::max_of(spec).sub(value)
    }
}

/// The shift amount of `count` for a value of `spec` when `0 <= count < bits`; any other count
/// (a negative one included) is `None`, and the caller applies ATen's defined result: a left
/// shift gives 0 and a right shift the sign (`shift_right` by `bits`).
pub(crate) fn shift_amount(spec: IntSpec, count: Wide) -> Option<u32> {
    (count >= Wide::ZERO && count < Wide::from_u128(u128::from(spec.bits)))
        .then(|| shift_value(count))
}

/// The value of a count below 128 (seven magnitude bits).
fn shift_value(count: Wide) -> u32 {
    (0..7).fold(0, |sum, bit| {
        sum + (u32::from(count.magnitude_bit(bit)) << bit)
    })
}

/// `value * 2^amount` reduced into the dtype.
pub(crate) fn shift_left(spec: IntSpec, value: Wide, amount: u32) -> Wide {
    value.shifted_left(amount).wrapped(spec)
}

/// `floor(value / 2^amount)` for a signed value, `value >> amount` of the magnitude for an
/// unsigned one.
pub(crate) fn shift_right(value: Wide, amount: u32) -> Wide {
    if !value.is_negative() {
        return value.shifted_right(amount);
    }

    // floor of a negative quotient is minus the ceiling of the magnitude's quotient.
    let magnitude = value.magnitude();
    let rounding = Wide::power_of_two(amount).sub(Wide::from_u128(1));

    magnitude.add(rounding).shifted_right(amount).negated()
}

#[cfg(test)]
mod tests;
