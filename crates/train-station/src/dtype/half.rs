//! Software IEEE binary16 and bfloat16 storage; arithmetic uses widened F32 values.

use crate::dtype::{Dtype, DtypeCaps, Element, builtin_dtype};

/// Round an unsigned significand to nearest even after removing `shift` bits.
#[inline(always)]
fn rounded(value: u64, shift: u32) -> u64 {
    if shift > 64 {
        return 0;
    }
    if shift == 64 {
        return u64::from(value > (1u64 << 63));
    }
    if shift == 0 {
        return value;
    }

    let head = value >> shift;
    let tail = value & ((1u64 << shift) - 1);
    let midpoint = 1u64 << (shift - 1);
    head + u64::from(tail > midpoint || (tail == midpoint && head & 1 != 0))
}

/// Encode directly from binary64, avoiding double rounding through binary32.
#[inline(always)]
fn encode(value: f64, fraction: u32, bias: i32) -> u16 {
    let bits = value.to_bits();
    let sign = ((bits >> 48) as u16) & 0x8000;
    let exponent = ((bits >> 52) & 0x7ff) as i32;
    let mantissa = bits & 0x000f_ffff_ffff_ffff;
    let maximum = if fraction == 10 { 31 } else { 255 };

    if exponent == 0x7ff {
        return sign
            | ((maximum as u16) << fraction)
            | if mantissa == 0 {
                0
            } else {
                (1 << (fraction - 1)) | (mantissa >> (52 - fraction)) as u16
            };
    }

    if exponent == 0 {
        // Binary64 subnormals lie far below the smallest half subnormal, so they round to signed
        // zero.
        return sign;
    }

    let target = exponent - 1023 + bias;
    let significand = mantissa | (1u64 << 52);

    if target <= 0 {
        return sign | rounded(significand, (53 - fraction as i32 - target) as u32) as u16;
    }

    if target >= maximum {
        return sign | ((maximum as u16) << fraction);
    }

    let significand = rounded(significand, 52 - fraction);
    sign | (((target - 1) as u16) << fraction).wrapping_add(significand as u16)
}

#[inline(always)]
fn decode(bits: u16, fraction: u32, bias: i32) -> f32 {
    let sign = u32::from(bits & 0x8000) << 16;
    let mask = (1u16 << fraction) - 1;
    let mantissa = bits & mask;
    let exponent = (bits & 0x7fff) >> fraction;
    let maximum = if fraction == 10 { 31 } else { 255 };

    if exponent == maximum {
        return f32::from_bits(sign | 0x7f80_0000 | (u32::from(mantissa) << (23 - fraction)));
    }

    if exponent == 0 {
        let magnitude = f32::from(mantissa)
            * if fraction == 10 {
                f32::from_bits(103 << 23)
            } else {
                f32::from_bits(1 << 16)
            };
        return f32::from_bits(magnitude.to_bits() | sign);
    }

    f32::from_bits(
        sign | (((i32::from(exponent) - bias + 127) as u32) << 23)
            | (u32::from(mantissa) << (23 - fraction)),
    )
}

macro_rules! dtype_half {
    ($type:ident, $descriptor:ident, $name:literal, $fraction:literal, $bias:literal, $doc:literal) => {
        #[doc = $doc]
        ///
        /// Equality and hashing compare storage bits, so `NaN == NaN` when the bits match and
        /// `+0 != -0`. Arithmetic widens to F32.
        #[repr(transparent)]
        #[derive(Clone, Copy, Debug, Default, Eq, Hash, PartialEq)]
        pub struct $type(pub u16);
        impl $type {
            /// Converts from binary32, rounding to nearest even.
            ///
            /// Signed zero is preserved and overflow becomes infinity.
            #[inline]
            pub fn from_f32(value: f32) -> Self {
                Self::from_f64(f64::from(value))
            }

            /// Converts from binary64 with a single rounding to this format.
            #[inline]
            pub fn from_f64(value: f64) -> Self {
                Self(encode(value, $fraction, $bias))
            }

            /// Converts exactly to binary32, retaining NaN sign and payload bits.
            #[inline]
            pub fn to_f32(self) -> f32 {
                decode(self.0, $fraction, $bias)
            }

            #[inline]
            /// Returns the raw 16-bit storage encoding, without conversion.
            pub const fn to_bits(self) -> u16 {
                self.0
            }

            #[inline]
            /// Wraps a raw 16-bit encoding, preserving every bit including NaN payloads.
            pub const fn from_bits(bits: u16) -> Self {
                Self(bits)
            }
        }

        impl From<f32> for $type {
            #[inline]
            fn from(value: f32) -> Self {
                Self::from_f32(value)
            }
        }

        impl From<f64> for $type {
            #[inline]
            fn from(value: f64) -> Self {
                Self::from_f64(value)
            }
        }

        impl From<$type> for f64 {
            #[inline]
            fn from(value: $type) -> Self {
                f64::from(value.to_f32())
            }
        }

        impl From<$type> for f32 {
            #[inline]
            fn from(value: $type) -> Self {
                value.to_f32()
            }
        }

        #[doc = concat!("Built-in two-byte floating dtype. Native host element is [`", stringify!($type), "`].")]
        pub static $descriptor: Dtype = {
            // SAFETY: the name literal is nonempty and the zero encoding is the two bytes of the
            // transparent u16 wrapper, every bit pattern of which is valid.
            unsafe { builtin_dtype::<$type>($name, DtypeCaps::REAL_FLOAT, &[0, 0]) }
        };
        // SAFETY: transparent native u16 with all bit patterns valid, matching descriptor.
        unsafe impl Element for $type {
            #[inline]
            fn descriptor() -> &'static Dtype {
                &$descriptor
            }
        }
    };
}
dtype_half!(
    F16,
    F16_DTYPE,
    "f16",
    10,
    15,
    "IEEE 754 binary16 storage (1 sign, 5 exponent and 10 fraction bits)."
);
dtype_half!(
    Bf16,
    BF16_DTYPE,
    "bf16",
    7,
    127,
    "bfloat16 storage (1 sign, 8 exponent and 7 fraction bits)."
);

/// Internal storage conversion shared by lane loads, casts, and contractions.
pub(crate) trait Half: Element {
    /// Whether ATen's `pow(x, 3)` forms the cube in F32 and rounds once (F16), or rounds the square
    /// and then the cube (BF16): the form of the `rsqrt` gradient.
    const SINGLE_ROUNDED_CUBE: bool;
    /// Whether ATen writes a binary kernel of this format in the half type itself, so every
    /// operation rounds (F16: the `sigmoid_backward` product), or in float with one rounding on
    /// store (BF16).
    const ROUNDS_EACH_OPERATION: bool;

    fn widen(self) -> f32;
    fn narrow(value: f32) -> Self;
    fn narrow_f64(value: f64) -> Self;
    fn unsigned(value: u128) -> Self;
    fn signed(value: i128) -> Self;
}

#[inline(always)]
fn encode_integer(value: u128, fraction: u32, bias: u32) -> u16 {
    if value == 0 {
        return 0;
    }

    let exponent = 127 - value.leading_zeros();
    let maximum = if fraction == 10 { 31 } else { 255 };

    if exponent + bias >= maximum {
        return (maximum << fraction) as u16;
    }

    let significant = if exponent > fraction {
        let shift = exponent - fraction;
        let head = value >> shift;
        let tail = value & ((1u128 << shift) - 1);
        let midpoint = 1u128 << (shift - 1);
        head + u128::from(tail > midpoint || (tail == midpoint && head & 1 != 0))
    } else {
        value << (fraction - exponent)
    };

    (((exponent + bias - 1) << fraction) as u16).wrapping_add(significant as u16)
}

macro_rules! half_storage {
    ($type:ident, $fraction:literal, $bias:literal) => {
        impl Half for $type {
            const SINGLE_ROUNDED_CUBE: bool = $fraction == 10;
            const ROUNDS_EACH_OPERATION: bool = $fraction == 10;

            #[inline(always)]
            fn widen(self) -> f32 {
                self.to_f32()
            }

            #[inline(always)]
            fn narrow(value: f32) -> Self {
                Self::from_f32(value)
            }

            #[inline(always)]
            fn narrow_f64(value: f64) -> Self {
                Self::from_f64(value)
            }

            #[inline(always)]
            fn unsigned(value: u128) -> Self {
                Self(encode_integer(value, $fraction, $bias))
            }

            #[inline(always)]
            fn signed(value: i128) -> Self {
                let sign = if value < 0 { 0x8000 } else { 0 };
                Self(encode_integer(value.unsigned_abs(), $fraction, $bias) | sign)
            }
        }
    };
}
half_storage!(F16, 10, 15);
half_storage!(Bf16, 7, 127);

/// Storage whose reductions compute in F32, including software half formats.
pub(crate) trait F32Storage: Element {
    fn expand(self) -> f32;
    fn compress(value: f32) -> Self;
}

impl F32Storage for f32 {
    #[inline(always)]
    fn expand(self) -> f32 {
        self
    }

    #[inline(always)]
    fn compress(value: f32) -> Self {
        value
    }
}

macro_rules! reduced_storage {
    ($storage:ty) => {
        impl F32Storage for $storage {
            #[inline(always)]
            fn expand(self) -> f32 {
                self.to_f32()
            }

            #[inline(always)]
            fn compress(value: f32) -> Self {
                Self::from_f32(value)
            }
        }
    };
}
reduced_storage!(F16);
reduced_storage!(Bf16);
