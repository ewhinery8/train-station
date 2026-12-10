//! Built-in dtype descriptors and their native [`Element`] types.

use std::mem::size_of;

use crate::dtype::{Dtype, DtypeCaps, builtin_dtype};

/// Fixed-width encoded numeric element.
///
/// # Safety
///
/// `Self` is fixed-width, byte-addressable, `Copy`, and has no destructor.
/// [`descriptor`](Element::descriptor) width, alignment, and element stride
/// match `Self`. The descriptor is stable; equal identities designate the same
/// encoding and valid stored value representations across implementations.
/// In particular, a binding with [`BOOL_DTYPE`]'s identity must admit the
/// initialized one-byte encodings `0` and `1`, with the same truth values.
/// A binding may represent other bytes as Rust values (as [`Bool`] does), but
/// those bytes are not valid stored Boolean elements. Constructors reject them;
/// mutable host access normalizes nonzero bytes to `1` on return and unwind,
/// including through alternate bindings with that identity.
///
/// Typed zero construction through that descriptor produces a valid initialized encoding of
/// `Self`. A host slice of `Self` is valid iff
/// HostRead preconditions hold; never form `&[Self]` from uninitialized output
/// memory.
pub unsafe trait Element: Copy + Send + Sync + 'static {
    /// Stable descriptor matching this type's native representation.
    fn descriptor() -> &'static Dtype;
}

/// One-byte Boolean tensor element. Storage is byte `0` (false) or `1` (true).
///
/// This is a real width-1 encoding, not a zero-sized marker and not Rust
/// [`bool`]. [`crate::Tensor::to_vec`]`<`[`Bool`]`>` and
/// [`crate::Tensor::host_read`]`<`[`Bool`]`>` return these bytes. Bindings for
/// other dtypes, including `f32`, are a dtype mismatch. Constructors and imports accept only
/// `0` and `1`; byte `2` is not a Boolean element.
/// Mutable host callbacks may temporarily write other bytes; both
/// [`crate::Tensor::host_write`] and [`crate::Tensor::try_write`] normalize every
/// nonzero byte to `1` before returning or unwinding.
#[repr(transparent)]
#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
pub struct Bool(pub u8);

impl Bool {
    /// Encodes a Rust `bool` as byte `0` or `1`.
    #[inline]
    pub const fn from_bool(value: bool) -> Self {
        Self(value as u8)
    }

    /// Byte `0` is false; any other stored byte is treated as true.
    #[inline]
    pub const fn to_bool(self) -> bool {
        self.0 != 0
    }

    /// Whether this wrapper holds the canonical Boolean encoding (`0` or `1`).
    #[inline]
    pub const fn is_canonical(self) -> bool {
        self.0 <= 1
    }
}

/// Built-in 32-bit IEEE 754 binary32 dtype. Native host element is [`f32`].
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

/// Built-in 64-bit IEEE 754 binary64 dtype. Native host element is [`f64`].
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
