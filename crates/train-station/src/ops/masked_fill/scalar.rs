//! Allocation-free scalar conversion for masked assignment.

use crate::dtype::{Bf16, Bool, C64, C128, F16, NumericKind};
use crate::error::{ErrorKind, TensorError};

/// A typed scalar for masked assignment. Floating and complex values retain their bits.
#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
pub enum MaskedFillValue {
    /// Exact signed integer scalar.
    Signed(i128),
    /// Exact unsigned integer scalar.
    Unsigned(u128),
    /// Raw IEEE binary32 bits.
    Float32(u32),
    /// Raw IEEE binary64 bits.
    Float64(u64),
    /// Raw binary64 bits for the real and imaginary components, in that order.
    Complex([u64; 2]),
}

impl MaskedFillValue {
    #[allow(clippy::useless_conversion, clippy::unnecessary_cast)] // integer cells include identity conversions
    pub(super) fn encode(self, target: NumericKind) -> Result<[u8; 16], TensorError> {
        let mut bytes = [0u8; 16];
        let (real, imaginary) = self.parts();

        if !matches!(
            target,
            NumericKind::Bool | NumericKind::C64 | NumericKind::C128
        ) && imaginary != 0.0
        {
            return Err(conversion_error());
        }

        macro_rules! store {
            ($value:expr) => {{
                let encoded = $value.to_ne_bytes();
                bytes[..encoded.len()].copy_from_slice(&encoded);
            }};
        }
        macro_rules! integer {
            ($type:ty) => {{
                let value = match self {
                    Self::Signed(value) => {
                        <$type>::try_from(value).map_err(|_| conversion_error())?
                    }
                    Self::Unsigned(value) => {
                        <$type>::try_from(value).map_err(|_| conversion_error())?
                    }
                    _ => {
                        // Exclusive bound: 2^(BITS - 1) for signed types, 2^BITS for unsigned ones.
                        let upper =
                            2.0f64.powi(<$type>::BITS as i32 - i32::from(<$type>::MIN != 0));
                        if !real.is_finite() || real < <$type>::MIN as f64 || real >= upper {
                            return Err(conversion_error());
                        }
                        real as $type
                    }
                };
                store!(value);
            }};
        }
        macro_rules! unsigned {
            ($type:ty) => {{
                // ATen permits negative integer Scalars to wrap within the unsigned range.
                if let Self::Signed(value) = self {
                    if value.unsigned_abs() > <$type>::MAX as u128 {
                        return Err(conversion_error());
                    }
                    store!(value as $type);
                } else {
                    integer!($type);
                }
            }};
        }

        match target {
            NumericKind::Bool => bytes[0] = u8::from(real != 0.0 || imaginary != 0.0),
            NumericKind::I8 => integer!(i8),
            NumericKind::I16 => integer!(i16),
            NumericKind::I32 => integer!(i32),
            NumericKind::I64 => integer!(i64),
            NumericKind::I128 => integer!(i128),
            NumericKind::U8 => unsigned!(u8),
            NumericKind::U16 => unsigned!(u16),
            NumericKind::U32 => unsigned!(u32),
            NumericKind::U64 => unsigned!(u64),
            NumericKind::U128 => unsigned!(u128),
            NumericKind::F64 => store!(real),
            NumericKind::F32 | NumericKind::F16 | NumericKind::Bf16 | NumericKind::C64 => {
                let limit = match target {
                    NumericKind::F16 => 65504.0,
                    NumericKind::Bf16 => f64::from(f32::from_bits(0x7f7f_0000)),
                    _ => f64::from(f32::MAX),
                };

                if [real, imaginary]
                    .iter()
                    .any(|value| value.is_finite() && value.abs() > limit)
                {
                    return Err(conversion_error());
                }

                let narrow = self.as_f32();
                match target {
                    NumericKind::F16 => store!(F16::from_f32(narrow).to_bits()),
                    NumericKind::Bf16 => store!(Bf16::from_f32(narrow).to_bits()),
                    _ => {
                        store!(narrow);
                        bytes[4..8].copy_from_slice(&(imaginary as f32).to_ne_bytes());
                    }
                }
            }
            NumericKind::C128 => {
                bytes[..8].copy_from_slice(&real.to_ne_bytes());
                bytes[8..].copy_from_slice(&imaginary.to_ne_bytes());
            }
        }

        Ok(bytes)
    }

    fn parts(self) -> (f64, f64) {
        let real = match self {
            Self::Signed(value) => value as f64,
            Self::Unsigned(value) => value as f64,
            Self::Float32(bits) => f64::from(f32::from_bits(bits)),
            Self::Float64(bits) => f64::from_bits(bits),
            Self::Complex([real, imaginary]) => {
                return (f64::from_bits(real), f64::from_bits(imaginary));
            }
        };
        (real, 0.0)
    }

    fn as_f32(self) -> f32 {
        match self {
            Self::Signed(value) => value as f32,
            Self::Unsigned(value) => value as f32,
            Self::Float32(bits) => f32::from_bits(bits),
            _ => self.parts().0 as f32,
        }
    }
}

fn conversion_error() -> TensorError {
    TensorError::new(
        ErrorKind::Dtype,
        "masked_fill value cannot be converted to the target dtype",
    )
}

macro_rules! from_integer {
    ($variant:ident, $wide:ty; $($type:ty),+) => {$(
        impl From<$type> for MaskedFillValue {
            #[inline]
            #[allow(clippy::unnecessary_cast)] // the widest source is already the storage type
            fn from(value: $type) -> Self { Self::$variant(value as $wide) }
        }
    )+};
}
from_integer!(Signed, i128; i8, i16, i32, i64, i128);
from_integer!(Unsigned, u128; u8, u16, u32, u64, u128);

impl From<f32> for MaskedFillValue {
    #[inline]
    fn from(value: f32) -> Self {
        Self::Float32(value.to_bits())
    }
}
impl From<f64> for MaskedFillValue {
    #[inline]
    fn from(value: f64) -> Self {
        Self::Float64(value.to_bits())
    }
}
impl From<bool> for MaskedFillValue {
    #[inline]
    fn from(value: bool) -> Self {
        Self::Signed(i128::from(value))
    }
}
impl From<Bool> for MaskedFillValue {
    #[inline]
    fn from(value: Bool) -> Self {
        value.to_bool().into()
    }
}
impl From<F16> for MaskedFillValue {
    #[inline]
    fn from(value: F16) -> Self {
        value.to_f32().into()
    }
}
impl From<Bf16> for MaskedFillValue {
    #[inline]
    fn from(value: Bf16) -> Self {
        value.to_f32().into()
    }
}
impl From<C64> for MaskedFillValue {
    #[inline]
    fn from(value: C64) -> Self {
        C128::new(f64::from(value.re), f64::from(value.im)).into()
    }
}
impl From<C128> for MaskedFillValue {
    #[inline]
    fn from(value: C128) -> Self {
        Self::Complex([value.re.to_bits(), value.im.to_bits()])
    }
}
