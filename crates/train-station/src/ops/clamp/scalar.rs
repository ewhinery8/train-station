//! The Scalar a clamp bound is: an exact integer or a double, as ATen's `Scalar` kinds. The kind
//! decides the result dtype for an integer tensor (an integer Scalar keeps it, a floating Scalar
//! promotes to F32, even when whole-valued) and keeps a 64-bit integer bound exact beyond 2^53.

/// One clamp bound: [`ClampScalar::Int`] for an integer Scalar, [`ClampScalar::Float`] for a
/// double. Build one from any integer type up to 64 bits (signed, or unsigned up to `u32`) or
/// from `f32` and `f64`; the clamp methods accept those directly.
#[derive(Clone, Copy, Debug)]
pub enum ClampScalar {
    /// Exact signed integer bound.
    Int(i64),
    /// Binary64 floating bound.
    Float(f64),
}

impl ClampScalar {
    /// Whether this is an integer Scalar.
    #[inline]
    pub const fn is_integer(self) -> bool {
        matches!(self, Self::Int(_))
    }

    /// The value as a double (an integer rounds to nearest even beyond 2^53), the form an F64
    /// tensor compares against.
    #[inline]
    pub const fn as_f64(self) -> f64 {
        match self {
            Self::Int(value) => value as f64,
            Self::Float(value) => value,
        }
    }

    /// The value in f32, rounded once from its own kind: an integer converts directly, as
    /// ATen's `static_cast<float>(int64_t)`, not through a double.
    #[inline]
    pub const fn as_f32(self) -> f32 {
        match self {
            Self::Int(value) => value as f32,
            Self::Float(value) => value as f32,
        }
    }

    /// The kind and the exact bits, the identity equality and hashing use.
    #[inline]
    const fn identity(self) -> (bool, u64) {
        match self {
            Self::Int(value) => (true, value as u64),
            Self::Float(value) => (false, value.to_bits()),
        }
    }
}

impl PartialEq for ClampScalar {
    #[inline]
    fn eq(&self, other: &Self) -> bool {
        self.identity() == other.identity()
    }
}

impl Eq for ClampScalar {}

impl std::hash::Hash for ClampScalar {
    fn hash<H: std::hash::Hasher>(&self, state: &mut H) {
        self.identity().hash(state);
    }
}

macro_rules! integer_scalar {
    ($($integer:ty),*) => {
        $(
            impl From<$integer> for ClampScalar {
                #[inline]
                fn from(value: $integer) -> Self {
                    Self::Int(i64::from(value))
                }
            }
        )*
    };
}

integer_scalar!(i8, i16, i32, i64, u8, u16, u32);

impl From<f32> for ClampScalar {
    #[inline]
    fn from(value: f32) -> Self {
        Self::Float(f64::from(value))
    }
}

impl From<f64> for ClampScalar {
    #[inline]
    fn from(value: f64) -> Self {
        Self::Float(value)
    }
}
