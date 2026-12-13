//! Scalar kinds and checked destination conversion, without allocating a tensor.

use crate::dtype::{Bf16, Bool, C64, C128, Dtype, F16, NumericKind};
use crate::error::{ErrorKind, TensorError};

/// A fill scalar with its original kind and precision. Primitive numbers, Boolean and
/// complex elements convert through `From`. Equality and hashing preserve floating bits.
#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
pub struct FillScalar(Scalar);

#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
enum Scalar {
    Signed(i128),
    Unsigned(u128),
    F32(u32),
    F64(u64),
    Complex([u64; 2]),
    Boolean(u8),
}

impl FillScalar {
    #[inline]
    pub(super) const fn from_f32(value: f32) -> Self {
        Self(Scalar::F32(value.to_bits()))
    }

    #[inline]
    pub(super) const fn as_f32(self) -> f32 {
        match self.0 {
            Scalar::Signed(value) => value as f32,
            Scalar::Unsigned(value) => value as f32,
            Scalar::F32(bits) => f32::from_bits(bits),
            Scalar::F64(bits) => f64::from_bits(bits) as f32,
            Scalar::Complex([real, _]) => f64::from_bits(real) as f32,
            Scalar::Boolean(value) => value as f32,
        }
    }

    #[inline]
    fn as_f64(self) -> f64 {
        match self.0 {
            Scalar::Signed(value) => value as f64,
            Scalar::Unsigned(value) => value as f64,
            Scalar::F32(bits) => f64::from(f32::from_bits(bits)),
            Scalar::F64(bits) => f64::from_bits(bits),
            Scalar::Complex([real, _]) => f64::from_bits(real),
            Scalar::Boolean(value) => f64::from(value),
        }
    }

    pub(super) fn key(self) -> crate::operation::OperationKey {
        if let Scalar::F32(bits) = self.0 {
            return crate::operation::OperationKey::new(bits.to_le_bytes());
        }

        let mut bytes = [0; 33];
        let (tag, real, imaginary) = match self.0 {
            Scalar::Signed(value) => (0, value as u128, 0),
            Scalar::Unsigned(value) => (1, value, 0),
            Scalar::F32(bits) => (2, u128::from(bits), 0),
            Scalar::F64(bits) => (3, u128::from(bits), 0),
            Scalar::Complex([real, imaginary]) => (4, u128::from(real), u128::from(imaginary)),
            Scalar::Boolean(value) => (5, u128::from(value), 0),
        };

        bytes[0] = tag;
        bytes[1..17].copy_from_slice(&real.to_le_bytes());
        bytes[17..].copy_from_slice(&imaginary.to_le_bytes());

        crate::operation::OperationKey::new(bytes)
    }

    pub(crate) fn encode(self, dtype: &Dtype) -> Result<[u8; 16], TensorError> {
        let kind = NumericKind::from_identity(dtype.identity()).ok_or_else(overflow)?;

        if dtype != kind.dtype() || matches!(self.0, Scalar::Boolean(2..)) {
            return Err(overflow());
        }

        let imaginary = match self.0 {
            Scalar::Complex([_, imaginary]) => f64::from_bits(imaginary),
            _ => 0.0,
        };

        if !matches!(
            kind,
            NumericKind::Bool | NumericKind::C64 | NumericKind::C128
        ) && imaginary != 0.0
        {
            return Err(overflow());
        }

        let mut bytes = [0; 16];
        macro_rules! store {
            ($value:expr) => {{
                let encoded = $value.to_ne_bytes();
                bytes[..encoded.len()].copy_from_slice(&encoded);
            }};
        }

        match kind {
            NumericKind::Bool => {
                bytes[0] = u8::from(self.as_f64() != 0.0 || imaginary != 0.0);
            }
            NumericKind::I8 => store!(self.signed(8)? as i8),
            NumericKind::I16 => store!(self.signed(16)? as i16),
            NumericKind::I32 => store!(self.signed(32)? as i32),
            NumericKind::I64 => store!(self.signed(64)? as i64),
            NumericKind::I128 => store!(self.signed(128)?),
            NumericKind::U8 => store!(self.unsigned(8)? as u8),
            NumericKind::U16 => store!(self.unsigned(16)? as u16),
            NumericKind::U32 => store!(self.unsigned(32)? as u32),
            NumericKind::U64 => store!(self.unsigned(64)? as u64),
            NumericKind::U128 => store!(self.unsigned(128)?),
            NumericKind::F32 => {
                self.check_float(f64::from(f32::MAX), 0.0)?;
                store!(self.as_f32());
            }
            NumericKind::F64 => store!(self.as_f64()),
            NumericKind::F16 => {
                self.check_float(65504.0, 0.0)?;
                store!(F16::from_f32(self.as_f32()).to_bits());
            }
            NumericKind::Bf16 => {
                self.check_float(f64::from(Bf16(0x7f7f).to_f32()), 0.0)?;
                store!(Bf16::from_f32(self.as_f32()).to_bits());
            }
            NumericKind::C64 => {
                self.check_float(f64::from(f32::MAX), imaginary)?;
                bytes[..4].copy_from_slice(&self.as_f32().to_ne_bytes());
                bytes[4..8].copy_from_slice(&(imaginary as f32).to_ne_bytes());
            }
            NumericKind::C128 => {
                bytes[..8].copy_from_slice(&self.as_f64().to_ne_bytes());
                bytes[8..].copy_from_slice(&imaginary.to_ne_bytes());
            }
        }

        Ok(bytes)
    }

    fn check_float(self, maximum: f64, imaginary: f64) -> Result<(), TensorError> {
        let real = self.as_f64();

        if (real.is_finite() && real.abs() > maximum)
            || (imaginary.is_finite() && imaginary.abs() > maximum)
        {
            return Err(overflow());
        }

        Ok(())
    }

    fn signed(self, bits: u32) -> Result<i128, TensorError> {
        let minimum = if bits == 128 {
            i128::MIN
        } else {
            -(1i128 << (bits - 1))
        };
        let maximum = if bits == 128 {
            i128::MAX
        } else {
            (1i128 << (bits - 1)) - 1
        };

        match self.0 {
            Scalar::Signed(value) if value >= minimum && value <= maximum => Ok(value),
            Scalar::Unsigned(value) if value <= maximum as u128 => Ok(value as i128),
            Scalar::Boolean(value) => Ok(i128::from(value)),
            Scalar::Signed(_) | Scalar::Unsigned(_) => Err(overflow()),
            _ => {
                let value = self.as_f64();
                let upper = 2.0f64.powi(bits as i32 - 1);
                if !value.is_finite() || value < -upper || value >= upper {
                    return Err(overflow());
                }
                Ok(value as i128)
            }
        }
    }

    fn unsigned(self, bits: u32) -> Result<u128, TensorError> {
        let maximum = if bits == 128 {
            u128::MAX
        } else {
            (1u128 << bits) - 1
        };

        match self.0 {
            Scalar::Signed(value) if value.unsigned_abs() <= maximum => {
                // ATen's checked signed Scalar conversion allows negative unsigned wrapping.
                Ok((value as u128) & maximum)
            }
            Scalar::Unsigned(value) if value <= maximum => Ok(value),
            Scalar::Boolean(value) => Ok(u128::from(value)),
            Scalar::Signed(_) | Scalar::Unsigned(_) => Err(overflow()),
            _ => {
                let value = self.as_f64();
                if !value.is_finite() || value < 0.0 || value >= 2.0f64.powi(bits as i32) {
                    return Err(overflow());
                }
                Ok(value as u128)
            }
        }
    }
}

fn overflow() -> TensorError {
    TensorError::new(
        ErrorKind::Dtype,
        "fill scalar is not representable in the destination dtype",
    )
}

macro_rules! integer_scalars {
    ($variant:ident: $($integer:ty),*) => {$(
        impl From<$integer> for FillScalar {
            #[inline]
            fn from(value: $integer) -> Self { Self(Scalar::$variant(value.into())) }
        }
    )*};
}
integer_scalars!(Signed: i8, i16, i32, i64, i128);
integer_scalars!(Unsigned: u8, u16, u32, u64, u128);

impl From<f32> for FillScalar {
    #[inline]
    fn from(value: f32) -> Self {
        Self::from_f32(value)
    }
}
impl From<f64> for FillScalar {
    #[inline]
    fn from(value: f64) -> Self {
        Self(Scalar::F64(value.to_bits()))
    }
}
impl From<bool> for FillScalar {
    #[inline]
    fn from(value: bool) -> Self {
        Self(Scalar::Boolean(u8::from(value)))
    }
}
impl From<Bool> for FillScalar {
    #[inline]
    fn from(value: Bool) -> Self {
        Self(Scalar::Boolean(value.0))
    }
}
impl From<F16> for FillScalar {
    #[inline]
    fn from(value: F16) -> Self {
        Self::from_f32(value.to_f32())
    }
}
impl From<Bf16> for FillScalar {
    #[inline]
    fn from(value: Bf16) -> Self {
        Self::from_f32(value.to_f32())
    }
}
impl From<C64> for FillScalar {
    #[inline]
    fn from(value: C64) -> Self {
        Self::from(C128::new(f64::from(value.re), f64::from(value.im)))
    }
}
impl From<C128> for FillScalar {
    #[inline]
    fn from(value: C128) -> Self {
        Self(Scalar::Complex([value.re.to_bits(), value.im.to_bits()]))
    }
}
