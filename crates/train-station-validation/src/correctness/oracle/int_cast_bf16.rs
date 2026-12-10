//! The bfloat16 source class of the cast oracle.
//!
//! Like the binary16 class in `int_cast_f16`, bfloat16 is a separate value beside `NUMERICS`: a
//! bfloat16 entry there would add every integer-to-BF16 conversion and thirteen promotion rows
//! to rows that are already recorded. It decodes with the same code as F32 and F64
//! (`Class::Float` with precision 8 and eight exponent bits: 1 sign, 8 exponent, 7 fraction
//! bits, bias 127), so `verdict` and `convert_all` take it as a source unchanged.

use crate::correctness::oracle::int_cast::{Class, FloatFormat, Numeric};

/// The format of bfloat16 (two bytes per element by `Numeric::width`).
pub(crate) const BFLOAT16: FloatFormat = FloatFormat {
    precision: 8,
    exponent_bits: 8,
};

/// bfloat16 as the oracle's source class.
pub(crate) static BF16: Numeric = Numeric {
    name: "bf16",
    class: Class::Float(BFLOAT16),
};

/// The float and complex targets of a bfloat16 source (the five targets the integer table of
/// `bf16_source` does not cover). F32 and F64 hold every bfloat16 exactly, F16 takes one
/// rounding (a bfloat16 reaches far above its greatest finite value and far below its
/// subnormals), and a complex target holds the real value with a positive zero imaginary part.
/// No mode changes a result: only the integer and Bool targets can reject a value.
#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
pub(crate) enum Bf16Target {
    F32,
    F64,
    F16,
    C64,
    C128,
}

impl Bf16Target {
    pub(crate) const ALL: [Self; 5] = [Self::F32, Self::F64, Self::F16, Self::C64, Self::C128];

    /// The manifest dtype name.
    #[inline]
    pub(crate) const fn name(self) -> &'static str {
        match self {
            Self::F32 => "f32",
            Self::F64 => "f64",
            Self::F16 => "f16",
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
            Self::F16 => FloatFormat {
                precision: 11,
                exponent_bits: 5,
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

    /// The element a bfloat16 converts to, written from its field layout (1 sign, 8 exponent,
    /// 7 fraction bits, bias 127): the value is a significand and a power of two, placed in the
    /// target format with one round-to-nearest-even cut at the target's quantum (the subnormal
    /// quantum below its smallest normal) and infinity from the first value past the greatest
    /// finite one. A complex element is that real part and a positive zero imaginary part.
    pub(crate) fn convert(self, element: &[u8]) -> Vec<u8> {
        let bits = u32::from(u16::from_le_bytes([element[0], element[1]]));
        let (negative, field, fraction) = (bits >> 15 == 1, (bits >> 7) & 0xFF, bits & 0x7F);
        let format = self.format();
        let fraction_bits = u64::from(format.precision) - 1;
        let sign = u64::from(negative) << (fraction_bits + u64::from(format.exponent_bits));
        let infinity = ((1u64 << format.exponent_bits) - 1) << fraction_bits;

        let pattern = if field == 255 && fraction != 0 {
            // A NaN keeps its sign and the top of its payload, quiet (seven bits widen to at
            // least the seven of this source in every target).
            sign | infinity
                | (u64::from(fraction) << (fraction_bits - 7))
                | (1 << (fraction_bits - 1))
        } else if field == 255 {
            sign | infinity
        } else if field == 0 && fraction == 0 {
            sign
        } else if field == 0 {
            sign | place(format, u64::from(fraction), -133)
        } else {
            sign | place(format, u64::from(fraction | 0x80), i64::from(field) - 134)
        };

        let width = self.component_width();
        let mut out = pattern.to_le_bytes()[..width].to_vec();
        if self.is_complex() {
            out.resize(2 * width, 0);
        }

        out
    }
}

/// The magnitude pattern of `significand * 2^exponent` (significand nonzero, below 2^8) in
/// `format`: the leading bit decides the normal exponent, a value below the smallest normal
/// keeps the subnormal quantum, the cut rounds to nearest even, and a carry past the greatest
/// finite value is infinity (the pattern past the exponent field is clamped to it).
pub(super) fn place(format: FloatFormat, significand: u64, exponent: i64) -> u64 {
    let fraction_bits = i64::from(format.precision) - 1;
    let bias = (1i64 << (format.exponent_bits - 1)) - 1;
    let length = i64::from(64 - significand.leading_zeros());
    let leading = exponent + length - 1;
    let normal = leading >= 1 - bias;

    // The exponent of the last kept bit.
    let quantum = if normal {
        leading - fraction_bits
    } else {
        1 - bias - fraction_bits
    };

    let kept = if exponent >= quantum {
        significand << (exponent - quantum)
    } else {
        round_shift(significand, (quantum - exponent) as u32)
    };

    // A normal value is the biased exponent below its own times the fraction span plus the
    // kept bits (the hidden bit included, so a carry rolls into the next exponent); a
    // subnormal's kept bits are the pattern, and 2^(precision - 1) of them is the smallest
    // normal.
    let pattern = if normal {
        (((leading + bias - 1) as u64) << fraction_bits) + kept
    } else {
        kept
    };

    pattern.min(((1u64 << format.exponent_bits) - 1) << fraction_bits)
}

/// `significand >> drop` rounded to nearest, ties to even (`drop` at least 1).
fn round_shift(significand: u64, drop: u32) -> u64 {
    if drop > 63 {
        return 0;
    }

    let kept = significand >> drop;
    let half = (significand >> (drop - 1)) & 1 == 1;
    let sticky = drop >= 2 && significand & ((1 << (drop - 1)) - 1) != 0;

    if half && (sticky || kept & 1 == 1) {
        kept + 1
    } else {
        kept
    }
}

#[cfg(test)]
mod tests;
