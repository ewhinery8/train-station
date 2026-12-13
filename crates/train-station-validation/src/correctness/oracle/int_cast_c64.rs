//! The complex single-precision source class of the cast oracle.
//!
//! Like the binary16 and bfloat16 classes, C64 is a separate value beside `NUMERICS`: an entry
//! there would add every integer-to-C64 conversion and thirteen promotion rows to rows that are
//! already recorded. An element is two F32 components, the real part first (eight bytes), so
//! `verdict` takes the integer and Bool targets from it and `C64Target` the float
//! and complex targets.

use super::int_cast_bf16::place;
use crate::correctness::oracle::int_cast::{Class, FloatFormat, Numeric};

/// The format of each component of a C64: F32.
pub(crate) const COMPLEX64_PART: FloatFormat = FloatFormat {
    precision: 24,
    exponent_bits: 8,
};

/// C64 as the oracle's source class (eight bytes per element by `Numeric::width`).
pub(crate) static C64: Numeric = Numeric {
    name: "c64",
    class: Class::Complex(COMPLEX64_PART),
};

/// The float and complex targets of a C64 source, shipped with `c64_float`: the five targets the
/// integer table of
/// `c64_source` does not cover. F32 and F64 take the real component (F64 exactly, F32 as it is),
/// F16 and BF16 take one rounding of it and C128 widens each component exactly. No mode changes
/// a result: only the integer and Bool targets can reject a value. The imaginary part is dropped
/// by every real target.
#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
pub(crate) enum C64Target {
    F32,
    F64,
    F16,
    Bf16,
    C128,
}

impl C64Target {
    pub(crate) const ALL: [Self; 5] = [Self::F32, Self::F64, Self::F16, Self::Bf16, Self::C128];

    /// The manifest dtype name.
    #[inline]
    pub(crate) const fn name(self) -> &'static str {
        match self {
            Self::F32 => "f32",
            Self::F64 => "f64",
            Self::F16 => "f16",
            Self::Bf16 => "bf16",
            Self::C128 => "c128",
        }
    }

    /// The format of one float (a complex element holds two).
    #[inline]
    pub(crate) const fn format(self) -> FloatFormat {
        match self {
            Self::F32 => COMPLEX64_PART,
            Self::F64 | Self::C128 => FloatFormat {
                precision: 53,
                exponent_bits: 11,
            },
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
        matches!(self, Self::C128)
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

    /// The element a C64 converts to, written from the F32 field layout (1 sign, 8 exponent, 23
    /// fraction bits, bias 127) and the target's format: the real component is placed in the
    /// target by its fields with one round-to-nearest-even cut, and a C128 holds the imaginary
    /// component beside it, placed the same way.
    pub(crate) fn convert(self, element: &[u8]) -> Vec<u8> {
        let component = |part: usize| -> u32 {
            u32::from_le_bytes(element[part * 4..part * 4 + 4].try_into().expect("a C64"))
        };
        let width = self.component_width();
        let mut out = self.widen(component(0))[..width].to_vec();

        if self.is_complex() {
            out.extend_from_slice(&self.widen(component(1))[..width]);
        }

        out
    }

    /// The pattern of the F32 `bits` in this target's float format (one component).
    fn widen(self, bits: u32) -> [u8; 8] {
        let (negative, field, fraction) = (bits >> 31 == 1, (bits >> 23) & 0xFF, bits & 0x7F_FFFF);
        let format = self.format();
        let fraction_bits = u64::from(format.precision) - 1;
        let sign = u64::from(negative) << (fraction_bits + u64::from(format.exponent_bits));
        let infinity = ((1u64 << format.exponent_bits) - 1) << fraction_bits;

        let pattern = if field == 255 && fraction != 0 {
            // A NaN keeps its sign and the top of its payload, quiet.
            let payload = if fraction_bits >= 23 {
                u64::from(fraction) << (fraction_bits - 23)
            } else {
                u64::from(fraction) >> (23 - fraction_bits)
            };
            sign | infinity | payload | (1 << (fraction_bits - 1))
        } else if field == 255 {
            sign | infinity
        } else if field == 0 && fraction == 0 {
            sign
        } else if field == 0 {
            sign | place(format, u64::from(fraction), -149)
        } else {
            sign | place(
                format,
                u64::from(fraction | 0x80_0000),
                i64::from(field) - 150,
            )
        };

        pattern.to_le_bytes()
    }
}

#[cfg(test)]
mod tests;
