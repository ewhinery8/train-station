//! The half source class of the cast oracle.
//!
//! `NUMERICS` lists the dtypes whose every ordered pair, promotion and boundary vector is
//! shipped; a binary16 entry there would add every integer-to-F16 conversion and thirteen
//! promotion rows to rows that are already recorded. The half class is therefore a separate
//! value with the same decoder as F32 and F64 (`Class::Float` with precision 11 and five
//! exponent bits), so `verdict` and `convert_all` take it as a source unchanged.

use super::int_cast_bf16::BF16;
use super::int_cast_c64::C64;
use super::int_cast_c128::C128;
use crate::correctness::oracle::int_cast::{Class, FloatFormat, NUMERICS, Numeric};

/// IEEE binary16 as the oracle's source class (two bytes per element by `Numeric::width`).
pub(crate) static HALF: Numeric = Numeric {
    name: "f16",
    class: Class::Float(FloatFormat {
        precision: 11,
        exponent_bits: 5,
    }),
};

/// The oracle's dtype named `name`: a `NUMERICS` entry, or a 16-bit float class (binary16 here,
/// bfloat16 in `int_cast_bf16`) or a complex class (C64 in `int_cast_c64`, C128 in
/// `int_cast_c128`).
pub(crate) fn numeric_or_half(name: &str) -> &'static Numeric {
    if name == HALF.name {
        return &HALF;
    }
    if name == BF16.name {
        return &BF16;
    }
    if name == C64.name {
        return &C64;
    }
    if name == C128.name {
        return &C128;
    }

    NUMERICS
        .iter()
        .find(|entry| entry.name == name)
        .unwrap_or_else(|| panic!("unknown dtype {name}"))
}

/// The float and complex targets of a half source (the five targets the integer table of
/// `half_source` does not cover). A half converts to each exactly or by one rounding, in every
/// cast mode: only the integer and Bool targets can reject a value.
#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
pub(crate) enum HalfTarget {
    F32,
    F64,
    Bf16,
    C64,
    C128,
}

impl HalfTarget {
    pub(crate) const ALL: [Self; 5] = [Self::F32, Self::F64, Self::Bf16, Self::C64, Self::C128];

    /// The manifest dtype name.
    #[inline]
    pub(crate) const fn name(self) -> &'static str {
        match self {
            Self::F32 => "f32",
            Self::F64 => "f64",
            Self::Bf16 => "bf16",
            Self::C64 => "c64",
            Self::C128 => "c128",
        }
    }

    /// The format of one float (a complex element holds two).
    #[inline]
    pub(crate) const fn format(self) -> FloatFormat {
        match self {
            Self::F32 | Self::C64 => FloatFormat {
                precision: 24,
                exponent_bits: 8,
            },
            Self::F64 | Self::C128 => FloatFormat {
                precision: 53,
                exponent_bits: 11,
            },
            Self::Bf16 => FloatFormat {
                precision: 8,
                exponent_bits: 8,
            },
        }
    }

    #[inline]
    pub(crate) const fn is_complex(self) -> bool {
        matches!(self, Self::C64 | Self::C128)
    }

    /// Bytes of one float.
    #[inline]
    pub(crate) const fn component_width(self) -> usize {
        let format = self.format();
        ((format.precision + format.exponent_bits) as usize).div_ceil(8)
    }

    /// Bytes of one element.
    #[cfg(test)]
    #[inline]
    pub(crate) const fn width(self) -> usize {
        self.component_width() * if self.is_complex() { 2 } else { 1 }
    }

    /// The element a half converts to, written from the binary16 field layout (1 sign, 5
    /// exponent, 10 fraction bits, bias 15) and the target's format: an exact value is placed
    /// by its fields, a bfloat16 takes one round-to-nearest-even cut from the exact value, a
    /// complex element is that real part and a positive zero imaginary part.
    pub(crate) fn convert(self, element: &[u8]) -> Vec<u8> {
        let bits = u32::from(u16::from_le_bytes([element[0], element[1]]));
        let (negative, field, fraction) = (bits >> 15 == 1, (bits >> 10) & 0x1F, bits & 0x3FF);
        let format = self.format();
        let fraction_bits = format.precision - 1;
        let sign = u64::from(negative) << (fraction_bits + format.exponent_bits);
        let exponent_ones = ((1u64 << format.exponent_bits) - 1) << fraction_bits;
        let target_bias = (1i64 << (format.exponent_bits - 1)) - 1;

        let pattern = if field == 31 && fraction != 0 {
            // A NaN keeps its sign and the top of its payload, quiet.
            let payload = if fraction_bits >= 10 {
                u64::from(fraction) << (fraction_bits - 10)
            } else {
                u64::from(fraction) >> (10 - fraction_bits)
            };
            sign | exponent_ones | payload | (1 << (fraction_bits - 1))
        } else if field == 31 {
            sign | exponent_ones
        } else if field == 0 && fraction == 0 {
            sign
        } else {
            // value = significand * 2^exponent, a subnormal having no hidden bit.
            let (significand, exponent) = if field == 0 {
                (u64::from(fraction), -24i64)
            } else {
                (u64::from(fraction | 0x400), i64::from(field) - 25)
            };
            let length = u64::from(64 - significand.leading_zeros());
            let mut unbiased = exponent + length as i64 - 1;
            let precision = u64::from(format.precision);

            let mut kept = if length <= precision {
                significand << (precision - length)
            } else {
                let drop = length - precision;
                let mut kept = significand >> drop;
                let half = (significand >> (drop - 1)) & 1 == 1;
                let sticky = drop >= 2 && significand & ((1 << (drop - 1)) - 1) != 0;
                if half && (sticky || kept & 1 == 1) {
                    kept += 1;
                }
                kept
            };

            if kept == 1 << precision {
                kept >>= 1;
                unbiased += 1;
            }

            let field = (target_bias + unbiased) as u64;
            sign | (field << fraction_bits) | (kept & ((1 << fraction_bits) - 1))
        };

        let width = self.component_width();
        let mut out = pattern.to_le_bytes()[..width].to_vec();
        if self.is_complex() {
            out.resize(2 * width, 0);
        }

        out
    }
}

#[cfg(test)]
mod tests;
