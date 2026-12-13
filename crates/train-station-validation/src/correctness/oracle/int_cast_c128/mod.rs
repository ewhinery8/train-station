//! The complex double-precision source class of the cast oracle.
//!
//! Like the binary16, bfloat16 and C64 classes, C128 is a separate value beside `NUMERICS`: an
//! entry there would add every integer-to-C128 conversion and thirteen promotion rows to rows
//! that are already recorded, and `Class::Complex` with the F32 component format stays C64's.
//! An element is two F64 components, the real part first (sixteen bytes), so `verdict` takes the
//! integer and Bool targets from it and `C128Target` the float and complex targets.

use super::int_cast_bf16::place;
use crate::correctness::oracle::int_cast::{Class, FloatFormat, Numeric};

/// The format of each component of a C128: F64.
pub(crate) const COMPLEX128_PART: FloatFormat = FloatFormat {
    precision: 53,
    exponent_bits: 11,
};

/// C128 as the oracle's source class (sixteen bytes per element by `Numeric::width`).
pub(crate) static C128: Numeric = Numeric {
    name: "c128",
    class: Class::Complex(COMPLEX128_PART),
};

/// The float and complex targets of a C128 source (shipped with `c128_float`; the
/// five targets the integer table of `c128_source` does not cover). F64 takes the real component
/// exactly, F32, F16 and BF16 take one rounding of that F64 value (never a rounding through F32),
/// and C64 narrows each component on its own. No mode changes a result: only the integer and
/// Bool targets can reject a value. The imaginary part is dropped by every real target.
#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
pub(crate) enum C128Target {
    F32,
    F64,
    F16,
    Bf16,
    C64,
}

impl C128Target {
    pub(crate) const ALL: [Self; 5] = [Self::F32, Self::F64, Self::F16, Self::Bf16, Self::C64];

    /// The manifest dtype name.
    #[inline]
    pub(crate) const fn name(self) -> &'static str {
        match self {
            Self::F32 => "f32",
            Self::F64 => "f64",
            Self::F16 => "f16",
            Self::Bf16 => "bf16",
            Self::C64 => "c64",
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
            Self::F64 => COMPLEX128_PART,
            Self::F16 => FloatFormat {
                precision: 11,
                exponent_bits: 5,
            },
            Self::Bf16 => FloatFormat {
                precision: 8,
                exponent_bits: 8,
            },
        }
    }

    #[inline]
    pub(crate) const fn is_complex(self) -> bool {
        matches!(self, Self::C64)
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

    /// The element a C128 converts to, written from the F64 field layout (1 sign, 11 exponent, 52
    /// fraction bits, bias 1023) and the target's format: the real component is placed in the
    /// target by its fields with one round-to-nearest-even cut, and a C64 holds the imaginary
    /// component beside it, placed the same way.
    pub(crate) fn convert(self, element: &[u8]) -> Vec<u8> {
        let component = |part: usize| -> u64 {
            u64::from_le_bytes(element[part * 8..part * 8 + 8].try_into().expect("a C128"))
        };
        let width = self.component_width();
        let mut out = self.narrow(component(0))[..width].to_vec();

        if self.is_complex() {
            out.extend_from_slice(&self.narrow(component(1))[..width]);
        }

        out
    }

    /// The pattern of the F64 `bits` in this target's float format (one component).
    fn narrow(self, bits: u64) -> [u8; 8] {
        let fraction = bits & ((1 << 52) - 1);
        let (negative, field) = (bits >> 63 == 1, (bits >> 52) & 0x7FF);
        let format = self.format();
        let fraction_bits = u64::from(format.precision) - 1;
        let sign = u64::from(negative) << (fraction_bits + u64::from(format.exponent_bits));
        let infinity = ((1u64 << format.exponent_bits) - 1) << fraction_bits;

        let pattern = if self == Self::F64 {
            // The real component exactly: every pattern, a signalling NaN included.
            return bits.to_le_bytes();
        } else if field == 0x7FF && fraction != 0 {
            // A narrower NaN keeps its sign and the top of its payload, quiet.
            sign | infinity | (fraction >> (52 - fraction_bits)) | (1 << (fraction_bits - 1))
        } else if field == 0x7FF {
            sign | infinity
        } else if field == 0 && fraction == 0 {
            sign
        } else if field == 0 {
            sign | place(format, fraction, -1074)
        } else {
            sign | place(format, fraction | (1 << 52), field as i64 - 1075)
        };

        pattern.to_le_bytes()
    }
}

#[cfg(test)]
mod tests;
