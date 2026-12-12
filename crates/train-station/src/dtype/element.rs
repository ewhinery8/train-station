//! Built-in dtype descriptors and their native [`Element`] types.

use std::mem::size_of;

use crate::dtype::{Dtype, DtypeCaps, builtin_dtype};

/// Native host type of a fixed-width encoded numeric dtype.
///
/// Implemented for the built-in dtypes' native types: `f32`, `f64`, the integer primitives,
/// [`Bool`], [`F16`](crate::F16), [`Bf16`](crate::Bf16), [`C64`](crate::C64) and
/// [`C128`](crate::C128). It selects the dtype for typed constructors and observation, such as
/// [`Tensor::from_slice`](crate::Tensor::from_slice) and [`Tensor::to_vec`](crate::Tensor::to_vec).
///
/// # Safety
///
/// An implementation must guarantee that:
///
/// - `Self` is fixed-width, byte-addressable, `Copy` and has no destructor.
/// - [`descriptor`](Element::descriptor) is stable and its width, alignment and element
///   stride match `Self`. Equal identities designate the same encoding and the same valid
///   value representations across implementations.
/// - Typed zero construction through the descriptor produces a valid initialized encoding of
///   `Self`.
/// - A binding with [`BOOL_DTYPE`]'s identity admits the initialized one-byte encodings `0`
///   and `1`, with the same truth values. It may represent other bytes as Rust values (as
///   [`Bool`] does), but those bytes are not valid stored Boolean elements: constructors
///   reject them, and mutable host access normalizes nonzero bytes to `1` on return and
///   unwind, including through alternate bindings with that identity.
///
/// Callers never form `&[Self]` over uninitialized output memory; a host slice of `Self` is
/// valid only where the preconditions of [`HostRead`](crate::HostRead) hold.
pub unsafe trait Element: Copy + Send + Sync + 'static {
    /// Stable descriptor matching this type's native representation.
    fn descriptor() -> &'static Dtype;
}

/// One-byte Boolean tensor element: byte `0` is false and `1` is true.
///
/// This is a real one-byte encoding, distinct from Rust [`bool`]. Observe a Boolean tensor with
/// `T = Bool` ([`Tensor::to_vec`](crate::Tensor::to_vec),
/// [`Tensor::host_read`](crate::Tensor::host_read)); any other element type is a dtype
/// mismatch. Constructors and imports accept only `0` and `1`. Mutable host callbacks
/// ([`Tensor::host_write`](crate::Tensor::host_write),
/// [`Tensor::try_write`](crate::Tensor::try_write)) may write other bytes temporarily, and every
/// nonzero byte is normalized to `1` before they return or unwind.
///
/// `Bool` converts to and from [`bool`] with [`From`] and compares with a `bool` directly:
///
/// ```
/// use train_station::{Bool, Tensor};
///
/// let mask = Tensor::from_slice(&[Bool::from(true), false.into()])?;
/// let values = mask.to_vec::<Bool>()?;
///
/// assert_eq!(values, [true, false]);
/// assert!(bool::from(values[0]));
/// # Ok::<(), train_station::TensorError>(())
/// ```
#[repr(transparent)]
#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
pub struct Bool(pub u8);

impl Bool {
    /// Encodes a Rust `bool` as byte `0` or `1`.
    #[inline]
    pub const fn from_bool(value: bool) -> Self {
        Self(value as u8)
    }

    /// Decodes to a Rust `bool`: byte `0` is false and any other byte is true.
    #[inline]
    pub const fn to_bool(self) -> bool {
        self.0 != 0
    }

    /// Whether the byte is a valid Boolean encoding (`0` or `1`).
    #[inline]
    pub const fn is_canonical(self) -> bool {
        self.0 <= 1
    }
}

impl From<bool> for Bool {
    #[inline]
    fn from(value: bool) -> Self {
        Self::from_bool(value)
    }
}

impl From<Bool> for bool {
    #[inline]
    fn from(value: Bool) -> Self {
        value.to_bool()
    }
}

/// Compares truth values: any nonzero byte equals `true`.
impl PartialEq<bool> for Bool {
    #[inline]
    fn eq(&self, other: &bool) -> bool {
        self.to_bool() == *other
    }
}

/// Compares truth values: `true` equals any nonzero byte.
impl PartialEq<Bool> for bool {
    #[inline]
    fn eq(&self, other: &Bool) -> bool {
        *self == other.to_bool()
    }
}

/// Built-in IEEE 754 binary32 dtype. Native host element is [`f32`].
pub static F32_DTYPE: Dtype = {
    const ZERO: [u8; size_of::<f32>()] = 0.0f32.to_bits().to_ne_bytes();
    // SAFETY: the name is nonempty and the zero encoding is `size_of::<f32>()` bytes.
    unsafe { builtin_dtype::<f32>("f32", DtypeCaps::REAL_FLOAT, &ZERO) }
};

// SAFETY: `f32` matches [`F32_DTYPE`] width, alignment, packed stride, and typed zero.
unsafe impl Element for f32 {
    #[inline]
    fn descriptor() -> &'static Dtype {
        &F32_DTYPE
    }
}

/// Built-in one-byte Boolean dtype. Native host element is [`Bool`] (`0` / `1`).
pub static BOOL_DTYPE: Dtype = {
    // SAFETY: the name is nonempty and the zero encoding is the one byte of `Bool`.
    unsafe { builtin_dtype::<Bool>("bool", DtypeCaps::BOOLEAN, &[0]) }
};

// SAFETY: `Bool` matches [`BOOL_DTYPE`] width, alignment, packed stride, and typed zero.
unsafe impl Element for Bool {
    #[inline]
    fn descriptor() -> &'static Dtype {
        &BOOL_DTYPE
    }
}

/// Built-in IEEE 754 binary64 dtype. Native host element is [`f64`].
pub static F64_DTYPE: Dtype = {
    const ZERO: [u8; size_of::<f64>()] = 0.0f64.to_bits().to_ne_bytes();
    // SAFETY: the name is nonempty and the zero encoding is `size_of::<f64>()` bytes.
    unsafe { builtin_dtype::<f64>("f64", DtypeCaps::REAL_FLOAT, &ZERO) }
};

// SAFETY: `f64` matches [`F64_DTYPE`] width, alignment, packed stride, and typed zero.
unsafe impl Element for f64 {
    #[inline]
    fn descriptor() -> &'static Dtype {
        &F64_DTYPE
    }
}
