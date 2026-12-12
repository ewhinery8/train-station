//! Wrapped-number scalar operand and its `std::ops` forms.
//!
//! - `tensor ⊕ scalar` for `+`, `-`, `*`, `/` and `%`, and `scalar + tensor` and
//!   `scalar * tensor`, take an `f64`, `i64` or `bool` scalar. One impl per literal kind lets an
//!   unsuffixed literal infer before the result is used (`(&x * 0.5).sum()`); convert an `f32` or
//!   `i32` value with `f64::from(v)` or `i64::from(v)`. The scalar is weak, so the tensor's dtype
//!   is kept.
//! - `tensor ⊕= scalar` takes `f32`, `f64`, `i32`, `i64` or `bool`.

use crate::dtype::{
    BF16_DTYPE, BOOL_DTYPE, Bf16, C64_DTYPE, C128_DTYPE, Dtype, DtypeIdentity, F16, F16_DTYPE,
    F32_DTYPE, F64_DTYPE, I64_DTYPE,
};
use crate::error::{ErrorKind, TensorError};

use super::Tensor;

/// Wrapped-number scalar operand of the `*_scalar` tensor methods.
///
/// Holds the source value; it is converted to the result dtype when the operation runs.
/// Built with [`From`] from `f32`, `f64`, `i32`, `i64`, `bool`, [`Bool`](crate::Bool),
/// [`C64`](crate::C64) and [`C128`](crate::C128). An `f32` widens exactly to `f64` and narrows
/// back when the computation dtype is F32 or C64.
///
/// The scalar does not allocate a rank-0 tensor. Result dtypes follow the wrapped-number rules:
///
/// - An integer or Bool scalar keeps an integer tensor's dtype. An integer scalar on a Bool
///   tensor yields I64; a Bool scalar keeps Bool.
/// - A float scalar on an integer or Bool tensor yields F32.
/// - A complex scalar on a real float tensor yields the matching complex width: F64 gives
///   C128, every other real float gives C64 (F16 and BF16 have no 16-bit complex storage).
/// - A complex tensor keeps its dtype, and a real scalar is imaginary zero.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
pub enum ScalarRhs {
    /// Signed integer source value.
    Int(i64),
    /// Boolean source value.
    Bool(bool),
    /// Raw binary64 bits of a real scalar.
    F64(u64),
    /// Raw binary32 bits of the real and imaginary components.
    C64(u32, u32),
    /// Raw binary64 bits of the real and imaginary components.
    C128(u64, u64),
}

impl ScalarRhs {
    #[inline]
    pub(crate) const fn real_f32(self) -> f32 {
        match self {
            Self::Int(value) => value as f32,
            Self::Bool(value) => value as u8 as f32,
            Self::F64(bits) | Self::C128(bits, _) => f64::from_bits(bits) as f32,
            Self::C64(bits, _) => f32::from_bits(bits),
        }
    }

    #[inline]
    pub(crate) const fn real_f64(self) -> f64 {
        match self {
            Self::Int(value) => value as f64,
            Self::Bool(value) => value as u8 as f64,
            Self::F64(bits) | Self::C128(bits, _) => f64::from_bits(bits),
            Self::C64(bits, _) => f32::from_bits(bits) as f64,
        }
    }

    #[inline]
    pub(crate) const fn class(self) -> u8 {
        match self {
            Self::F64(_) => 0,
            Self::C64(_, _) | Self::C128(_, _) => 1,
            Self::Int(_) => 2,
            Self::Bool(_) => 3,
        }
    }
}

impl From<f64> for ScalarRhs {
    #[inline]
    fn from(value: f64) -> Self {
        Self::F64(value.to_bits())
    }
}

impl From<f32> for ScalarRhs {
    #[inline]
    fn from(value: f32) -> Self {
        Self::from(f64::from(value))
    }
}

impl From<i64> for ScalarRhs {
    #[inline]
    fn from(value: i64) -> Self {
        Self::Int(value)
    }
}

impl From<i32> for ScalarRhs {
    #[inline]
    fn from(value: i32) -> Self {
        Self::Int(i64::from(value))
    }
}

impl From<bool> for ScalarRhs {
    #[inline]
    fn from(value: bool) -> Self {
        Self::Bool(value)
    }
}

impl From<crate::dtype::Bool> for ScalarRhs {
    #[inline]
    fn from(value: crate::dtype::Bool) -> Self {
        Self::Bool(value.to_bool())
    }
}

impl From<crate::dtype::C64> for ScalarRhs {
    #[inline]
    fn from(value: crate::dtype::C64) -> Self {
        Self::C64(value.re.to_bits(), value.im.to_bits())
    }
}

impl From<crate::dtype::C128> for ScalarRhs {
    #[inline]
    fn from(value: crate::dtype::C128) -> Self {
        Self::C128(value.re.to_bits(), value.im.to_bits())
    }
}

/// Scalar stored in the result dtype. `imag` holds the high word of a 128-bit integer.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
pub(crate) struct BoundScalar {
    pub dtype: DtypeIdentity,
    pub real: u64,
    pub imag: u64,
    pub complex_scalar: bool,
    pub scalar_class: u8,
}

/// Result dtype and the scalar's bits in that dtype.
///
/// # Errors
///
/// [`ErrorKind::Dtype`] when `dtype` is not numeric.
#[inline]
pub(crate) fn bind_scalar(dtype: &Dtype, rhs: ScalarRhs) -> Result<BoundScalar, TensorError> {
    let result = result_identity(dtype, rhs)?;
    let (real, imag) = encode(result, rhs);

    Ok(BoundScalar {
        dtype: result,
        real,
        imag,
        complex_scalar: matches!(rhs, ScalarRhs::C64(_, _) | ScalarRhs::C128(_, _)),
        scalar_class: rhs.class(),
    })
}

/// Built-in numeric descriptor for a [`bind_scalar`] result.
///
/// # Errors
///
/// [`ErrorKind::Dtype`] when `identity` is not a built-in numeric dtype.
pub(crate) fn static_dtype(identity: DtypeIdentity) -> Result<&'static Dtype, TensorError> {
    let dtype = if identity == BOOL_DTYPE.identity() {
        &BOOL_DTYPE
    } else if let Some(lane) = crate::ops::shared::int::dispatch::IntLane::of(identity) {
        lane.dtype()
    } else if identity == F32_DTYPE.identity() {
        &F32_DTYPE
    } else if identity == F64_DTYPE.identity() {
        &F64_DTYPE
    } else if identity == F16_DTYPE.identity() {
        &F16_DTYPE
    } else if identity == BF16_DTYPE.identity() {
        &BF16_DTYPE
    } else if identity == C64_DTYPE.identity() {
        &C64_DTYPE
    } else if identity == C128_DTYPE.identity() {
        &C128_DTYPE
    } else {
        return Err(TensorError::new(
            ErrorKind::Dtype,
            "scalar result dtype is not a built-in numeric dtype",
        ));
    };

    Ok(dtype)
}

fn result_identity(dtype: &Dtype, rhs: ScalarRhs) -> Result<DtypeIdentity, TensorError> {
    let caps = dtype.caps();
    let complex_scalar = matches!(rhs, ScalarRhs::C64(_, _) | ScalarRhs::C128(_, _));

    if caps.real_float {
        if complex_scalar && dtype.identity() == F64_DTYPE.identity() {
            return Ok(C128_DTYPE.identity());
        }
        if complex_scalar {
            return Ok(C64_DTYPE.identity());
        }
        return Ok(dtype.identity());
    }
    if caps.complex {
        return Ok(dtype.identity());
    }
    if caps.integer || caps.boolean {
        if matches!(rhs, ScalarRhs::Bool(_)) || (caps.integer && matches!(rhs, ScalarRhs::Int(_))) {
            return Ok(dtype.identity());
        }
        if matches!(rhs, ScalarRhs::Int(_)) {
            return Ok(I64_DTYPE.identity());
        }
        if complex_scalar {
            return Ok(C64_DTYPE.identity());
        }
        return Ok(F32_DTYPE.identity());
    }
    Err(TensorError::new(
        ErrorKind::Dtype,
        "scalar operand requires a numeric dtype",
    ))
}

fn encode(result: DtypeIdentity, rhs: ScalarRhs) -> (u64, u64) {
    if result == BOOL_DTYPE.identity() {
        let ScalarRhs::Bool(value) = rhs else {
            unreachable!("only a Bool scalar produces Bool")
        };
        return (u64::from(value), 0);
    }
    if let Some(lane) = crate::ops::shared::int::dispatch::IntLane::of(result) {
        let value = match rhs {
            ScalarRhs::Int(value) => i128::from(value) as u128,
            ScalarRhs::Bool(value) => u128::from(value),
            _ => unreachable!("only integral scalars produce integers"),
        };
        return match lane.bytes() {
            16 => (value as u64, (value >> 64) as u64),
            8 => (value as u64, 0),
            width => (value as u64 & ((1u64 << (width * 8)) - 1), 0),
        };
    }
    if result == F32_DTYPE.identity() {
        return (u64::from(encode_f32(rhs)), 0);
    }
    if result == F64_DTYPE.identity() {
        return (encode_f64(rhs), 0);
    }
    if result == F16_DTYPE.identity() {
        return (u64::from(F16::from_f64(real_f64(rhs)).to_bits()), 0);
    }
    if result == BF16_DTYPE.identity() {
        return (u64::from(Bf16::from_f64(real_f64(rhs)).to_bits()), 0);
    }
    if result == C64_DTYPE.identity() {
        let (real, imag) = encode_c64(rhs);
        return (u64::from(real), u64::from(imag));
    }
    encode_c128(rhs)
}

fn encode_f32(rhs: ScalarRhs) -> u32 {
    rhs.real_f32().to_bits()
}

fn encode_f64(rhs: ScalarRhs) -> u64 {
    rhs.real_f64().to_bits()
}

fn real_f64(rhs: ScalarRhs) -> f64 {
    f64::from_bits(encode_f64(rhs))
}

fn encode_c64(rhs: ScalarRhs) -> (u32, u32) {
    match rhs {
        ScalarRhs::Int(_) | ScalarRhs::Bool(_) => (encode_f32(rhs), 0),
        ScalarRhs::F64(bits) => ((f64::from_bits(bits) as f32).to_bits(), 0),
        ScalarRhs::C64(real, imag) => (real, imag),
        ScalarRhs::C128(real, imag) => (
            (f64::from_bits(real) as f32).to_bits(),
            (f64::from_bits(imag) as f32).to_bits(),
        ),
    }
}

fn encode_c128(rhs: ScalarRhs) -> (u64, u64) {
    match rhs {
        ScalarRhs::Int(_) | ScalarRhs::Bool(_) => (encode_f64(rhs), 0),
        ScalarRhs::F64(bits) => (bits, 0),
        ScalarRhs::C64(real, imag) => (
            f64::from(f32::from_bits(real)).to_bits(),
            f64::from(f32::from_bits(imag)).to_bits(),
        ),
        ScalarRhs::C128(real, imag) => (real, imag),
    }
}

macro_rules! scalar_assign {
    ($trait:ident, $method:ident, $inplace:ident, $($scalar:ty),+) => {$(
        impl std::ops::$trait<$scalar> for Tensor {
            #[doc = concat!(
                "Calls [`Tensor::", stringify!($inplace), "`](crate::Tensor::",
                stringify!($inplace), ")."
            )]
            ///
            /// # Panics
            ///
            /// Panics at the caller with the error's [`ErrorKind`](crate::ErrorKind) and message if
            /// the call fails.
            #[inline]
            #[track_caller]
            fn $method(&mut self, rhs: $scalar) {
                match Tensor::$inplace(self, rhs) {
                    Ok(()) => (),
                    Err(error) => panic!("{:?}: {}", error.kind(), error.message()),
                }
            }
        }
    )+
    };
}

scalar_assign!(AddAssign, add_assign, add_scalar_, f32, f64, i32, i64, bool);
scalar_assign!(SubAssign, sub_assign, sub_scalar_, f32, f64, i32, i64, bool);
scalar_assign!(MulAssign, mul_assign, mul_scalar_, f32, f64, i32, i64, bool);
scalar_assign!(DivAssign, div_assign, div_scalar_, f32, f64, i32, i64, bool);
scalar_assign!(
    RemAssign,
    rem_assign,
    remainder_scalar_,
    f32,
    f64,
    i32,
    i64,
    bool
);

/// `Trait<$scalar> for &Tensor|Tensor` delegating to the out-of-place `$call`. `$example` doc
/// attributes go on the by-reference method only.
///
/// The calls are written `Tensor::$call(..)` so a by-value receiver cannot resolve to the
/// operator trait method of the same name.
macro_rules! scalar_binary {
    ($trait:ident::$method:ident, $call:ident, $($scalar:ty),+) => {$(
        scalar_binary!(@pair $trait::$method, $call, $scalar);
    )+};
    (@pair $(#[$example:meta])* $trait:ident::$method:ident, $call:ident, $scalar:ty) => {
        impl std::ops::$trait<$scalar> for &Tensor {
            type Output = Tensor;
            #[doc = concat!(
                "Calls [`Tensor::", stringify!($call), "`](crate::Tensor::", stringify!($call), ")."
            )]
            ///
            /// The scalar is `f64`, `i64` or `bool`; convert an `f32` or `i32` value with
            /// `f64::from(v)` or `i64::from(v)`.
            ///
            /// # Panics
            ///
            /// Panics at the caller with the error's [`ErrorKind`](crate::ErrorKind) and message if
            /// the call fails.
            $(#[$example])*
            #[inline]
            #[track_caller]
            fn $method(self, rhs: $scalar) -> Tensor {
                match Tensor::$call(self, rhs) {
                    Ok(result) => result,
                    Err(error) => panic!("{:?}: {}", error.kind(), error.message()),
                }
            }
        }

        impl std::ops::$trait<$scalar> for Tensor {
            type Output = Tensor;
            #[doc = concat!(
                "Calls [`Tensor::", stringify!($call), "`](crate::Tensor::", stringify!($call), ")."
            )]
            ///
            /// The scalar is `f64`, `i64` or `bool`; convert an `f32` or `i32` value with
            /// `f64::from(v)` or `i64::from(v)`.
            ///
            /// # Panics
            ///
            /// Panics at the caller with the error's [`ErrorKind`](crate::ErrorKind) and message if
            /// the call fails.
            #[inline]
            #[track_caller]
            fn $method(self, rhs: $scalar) -> Tensor {
                match Tensor::$call(&self, rhs) {
                    Ok(result) => result,
                    Err(error) => panic!("{:?}: {}", error.kind(), error.message()),
                }
            }
        }
    };
}

/// `Trait<&Tensor|Tensor> for $scalar` delegating to `$call` with the tensor as receiver. Only
/// for commutative operators: `scalar ⊕ tensor` is `tensor ⊕ scalar`, as in PyTorch's `__radd__`
/// and `__rmul__`.
macro_rules! scalar_commuted {
    ($trait:ident::$method:ident, $call:ident, $($scalar:ty),+) => {$(
        impl std::ops::$trait<&Tensor> for $scalar {
            type Output = Tensor;
            #[doc = concat!(
                "Calls [`Tensor::", stringify!($call), "`](crate::Tensor::", stringify!($call),
                ") on the tensor with `self` as the scalar."
            )]
            ///
            /// The scalar is `f64`, `i64` or `bool`; convert an `f32` or `i32` value with
            /// `f64::from(v)` or `i64::from(v)`.
            ///
            /// # Panics
            ///
            /// Panics at the caller with the error's [`ErrorKind`](crate::ErrorKind) and message if
            /// the call fails.
            #[inline]
            #[track_caller]
            fn $method(self, tensor: &Tensor) -> Tensor {
                match Tensor::$call(tensor, self) {
                    Ok(result) => result,
                    Err(error) => panic!("{:?}: {}", error.kind(), error.message()),
                }
            }
        }

        impl std::ops::$trait<Tensor> for $scalar {
            type Output = Tensor;
            #[doc = concat!(
                "Calls [`Tensor::", stringify!($call), "`](crate::Tensor::", stringify!($call),
                ") on the tensor with `self` as the scalar."
            )]
            ///
            /// The scalar is `f64`, `i64` or `bool`; convert an `f32` or `i32` value with
            /// `f64::from(v)` or `i64::from(v)`.
            ///
            /// # Panics
            ///
            /// Panics at the caller with the error's [`ErrorKind`](crate::ErrorKind) and message if
            /// the call fails.
            #[inline]
            #[track_caller]
            fn $method(self, tensor: Tensor) -> Tensor {
                match Tensor::$call(&tensor, self) {
                    Ok(result) => result,
                    Err(error) => panic!("{:?}: {}", error.kind(), error.message()),
                }
            }
        }
    )+};
}

scalar_binary!(Add::add, add_scalar, f64, i64, bool);
scalar_binary!(Sub::sub, sub_scalar, f64, i64, bool);
scalar_binary!(Mul::mul, mul_scalar, i64, bool);
scalar_binary!(
    @pair
    ///
    /// # Examples
    ///
    /// An unsuffixed float literal is an `f64` scalar and keeps the tensor's dtype; `0.5 * &x` is
    /// the same call.
    ///
    /// ```
    /// use train_station::Tensor;
    ///
    /// let x = Tensor::from_slice(&[1.0f32, -4.0, 3.0]).unwrap();
    ///
    /// assert_eq!((&x * 0.5).to_vec::<f32>().unwrap(), [0.5, -2.0, 1.5]);
    /// assert_eq!((0.5 * &x).to_vec::<f32>().unwrap(), [0.5, -2.0, 1.5]);
    /// assert_eq!((&x * 0.5).dtype().identity(), x.dtype().identity());
    /// ```
    Mul::mul,
    mul_scalar,
    f64
);
scalar_binary!(Div::div, div_scalar, f64, i64, bool);
scalar_binary!(Rem::rem, remainder_scalar, f64, i64, bool);

scalar_commuted!(Add::add, add_scalar, f64, i64, bool);
scalar_commuted!(Mul::mul, mul_scalar, f64, i64, bool);
