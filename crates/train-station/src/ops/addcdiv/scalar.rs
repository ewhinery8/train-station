//! The `value` of `addcdiv`: an integer, a double, or a complex pair.
//!
//! An integer keeps a floating tensor's dtype. A float promotes an integer or Bool tensor to
//! F32 when the other factor is already floating. A complex value promotes a real float to the
//! matching complex width and is distinct from a float whose imaginary part is zero. Both
//! factors integral is refused before this scalar is applied.

use crate::dtype::{C64, C128};

/// Scalar coefficient of `addcdiv`.
///
/// Build one from an integer up to 64 bits (signed, or unsigned up to `u32`), from `f32` or
/// `f64`, or from [`C64`] / [`C128`]. The methods accept those types directly.
#[derive(Clone, Copy, Debug)]
pub enum AddcdivScalar {
    /// Exact integer. The default `1` is this variant, so a floating tensor keeps its dtype.
    Int(i64),
    /// Binary64 value. A `f32` widens with one exact conversion.
    Float(f64),
    /// Real and imaginary binary64 components.
    Complex(f64, f64),
}

impl AddcdivScalar {
    /// Coefficient in f32. An integer converts directly, not through f64.
    #[inline]
    pub const fn coeff_f32(self) -> f32 {
        match self {
            Self::Int(value) => value as f32,
            Self::Float(value) => value as f32,
            Self::Complex(real, _) => real as f32,
        }
    }

    /// Coefficient in f64. An integer converts directly.
    #[inline]
    pub const fn coeff_f64(self) -> f64 {
        match self {
            Self::Int(value) => value as f64,
            Self::Float(value) | Self::Complex(value, _) => value,
        }
    }

    /// Complex64 coefficient. Each component rounds once from its own kind.
    #[inline]
    pub const fn coeff_c64(self) -> C64 {
        match self {
            Self::Int(value) => C64::new(value as f32, 0.0),
            Self::Float(value) => C64::new(value as f32, 0.0),
            Self::Complex(real, imag) => C64::new(real as f32, imag as f32),
        }
    }

    /// Complex128 coefficient.
    #[inline]
    pub const fn coeff_c128(self) -> C128 {
        match self {
            Self::Int(value) => C128::new(value as f64, 0.0),
            Self::Float(value) => C128::new(value, 0.0),
            Self::Complex(real, imag) => C128::new(real, imag),
        }
    }

    /// Tag and payload bits. `-0.0` and `+0.0` stay distinct.
    #[inline]
    const fn identity(self) -> (u8, u64, u64) {
        match self {
            Self::Int(value) => (0, value as u64, 0),
            Self::Float(value) => (1, value.to_bits(), 0),
            Self::Complex(real, imag) => (2, real.to_bits(), imag.to_bits()),
        }
    }

    /// Cache-key bytes: tag, then little-endian payload.
    pub(super) fn write_key(self, bytes: &mut [u8; 17]) -> usize {
        let (tag, first, second) = self.identity();
        bytes[0] = tag;
        bytes[1..9].copy_from_slice(&first.to_le_bytes());

        if tag == 2 {
            bytes[9..17].copy_from_slice(&second.to_le_bytes());
            17
        } else {
            9
        }
    }
}

impl PartialEq for AddcdivScalar {
    #[inline]
    fn eq(&self, other: &Self) -> bool {
        self.identity() == other.identity()
    }
}

impl Eq for AddcdivScalar {}

impl std::hash::Hash for AddcdivScalar {
    fn hash<H: std::hash::Hasher>(&self, state: &mut H) {
        self.identity().hash(state);
    }
}

macro_rules! integer_scalar {
    ($($integer:ty),*) => {$(
        impl From<$integer> for AddcdivScalar {
            #[inline]
            fn from(value: $integer) -> Self {
                Self::Int(i64::from(value))
            }
        }
    )*};
}

integer_scalar!(i8, i16, i32, i64, u8, u16, u32);

impl From<f32> for AddcdivScalar {
    #[inline]
    fn from(value: f32) -> Self {
        Self::Float(f64::from(value))
    }
}

impl From<f64> for AddcdivScalar {
    #[inline]
    fn from(value: f64) -> Self {
        Self::Float(value)
    }
}

impl From<C64> for AddcdivScalar {
    #[inline]
    fn from(value: C64) -> Self {
        Self::Complex(f64::from(value.re), f64::from(value.im))
    }
}

impl From<C128> for AddcdivScalar {
    #[inline]
    fn from(value: C128) -> Self {
        Self::Complex(value.re, value.im)
    }
}
