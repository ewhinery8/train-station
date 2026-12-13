//! IEEE binary formats written from the definition: decoding of the half-width sources and one
//! round-to-nearest-even rounding of an exact `mantissa * 2^exponent`, so no value under test
//! passes through the library's own conversions.
use crate::contract::RangeKind;

/// Exponent and fraction widths of a binary interchange or bfloat format.
#[derive(Clone, Copy)]
pub(in crate::correctness) struct Format {
    exponent_bits: u32,
    fraction_bits: u32,
}

impl Format {
    pub(in crate::correctness) const fn of(kind: RangeKind) -> Option<Self> {
        match kind {
            RangeKind::F16 => Some(Self::new(5, 10)),
            RangeKind::Bf16 => Some(Self::new(8, 7)),
            RangeKind::F32 => Some(Self::new(8, 23)),
            RangeKind::F64 => Some(Self::new(11, 52)),
            _ => None,
        }
    }

    const fn new(exponent_bits: u32, fraction_bits: u32) -> Self {
        Self {
            exponent_bits,
            fraction_bits,
        }
    }

    const fn bias(self) -> i32 {
        (1 << (self.exponent_bits - 1)) - 1
    }

    /// Exact value of a stored pattern as `(negative, mantissa, exponent)`, the value being
    /// `mantissa * 2^exponent`; `None` for infinity and NaN.
    pub(in crate::correctness) fn decode(self, bits: u64) -> Option<(bool, u128, i32)> {
        let negative = bits >> (self.exponent_bits + self.fraction_bits) & 1 == 1;
        let stored = (bits >> self.fraction_bits) & ((1 << self.exponent_bits) - 1);
        let fraction = bits & ((1 << self.fraction_bits) - 1);

        if stored == (1 << self.exponent_bits) - 1 {
            return None;
        }
        if stored == 0 {
            return Some((
                negative,
                u128::from(fraction),
                1 - self.bias() - self.fraction_bits as i32,
            ));
        }

        let mantissa = u128::from(fraction | (1 << self.fraction_bits));
        let exponent = stored as i32 - self.bias() - self.fraction_bits as i32;

        Some((negative, mantissa, exponent))
    }

    /// The pattern nearest `(-1)^negative * mantissa * 2^exponent` (ties to even), infinity past
    /// the largest finite value, and a zero of the given sign when the mantissa is zero.
    pub(in crate::correctness) fn round(
        self,
        (negative, mantissa, exponent): (bool, u128, i32),
    ) -> u64 {
        let sign = u64::from(negative) << (self.exponent_bits + self.fraction_bits);
        if mantissa == 0 {
            return sign;
        }

        let precision = self.fraction_bits + 1;
        let minimum_exponent = 1 - self.bias();
        let leading = (127 - mantissa.leading_zeros()) as i32 + exponent;
        // Spacing of the representable values around the magnitude, subnormal below the minimum.
        let spacing = leading.max(minimum_exponent) - self.fraction_bits as i32;
        let units = if exponent >= spacing {
            mantissa << (exponent - spacing)
        } else {
            shift_right_to_even(mantissa, (spacing - exponent) as u32)
        };
        if units == 0 {
            return sign;
        }

        let units_bits = 128 - units.leading_zeros();
        let top = units_bits as i32 - 1 + spacing;
        if top > self.bias() {
            return sign | (((1 << self.exponent_bits) - 1) << self.fraction_bits);
        }
        if units_bits < precision {
            // Subnormal: the stored fraction is the unit count itself.
            return sign | units as u64;
        }

        let significand = (units >> (units_bits - precision)) as u64;
        let stored = (top + self.bias()) as u64;

        sign | (stored << self.fraction_bits) | (significand & ((1 << self.fraction_bits) - 1))
    }
}

/// `value / 2^shift` rounded to nearest, ties to even.
fn shift_right_to_even(value: u128, shift: u32) -> u128 {
    if shift > 128 {
        return 0;
    }

    let (quotient, remainder, half) = if shift == 128 {
        (0, value, 1u128 << 127)
    } else {
        (
            value >> shift,
            value & ((1u128 << shift) - 1),
            1u128 << (shift - 1),
        )
    };

    quotient + u128::from(remainder > half || (remainder == half && quotient & 1 == 1))
}
