//! Element types and dtype descriptors.
//!
//! The built-in element types ([`F16`], [`Bf16`], [`C64`], ...), their dtype handles
//! ([`F32_DTYPE`], [`I64_DTYPE`], ...), [`TensorOptions`], and [`DtypeSpec`] for describing a
//! custom fixed-width dtype.

mod complex;
mod complex_functions;
mod element;
mod half;
mod integer;
mod kind;
mod options;

pub use complex::{C64, C64_DTYPE, C128, C128_DTYPE};
pub use element::{BOOL_DTYPE, Bool, Element, F32_DTYPE, F64_DTYPE};
pub use half::{BF16_DTYPE, Bf16, F16, F16_DTYPE};
pub use integer::{
    I8_DTYPE, I16_DTYPE, I32_DTYPE, I64_DTYPE, I128_DTYPE, U8_DTYPE, U16_DTYPE, U32_DTYPE,
    U64_DTYPE, U128_DTYPE,
};
pub use options::TensorOptions;

pub(crate) use complex::Complex;
pub(crate) use half::{F32Storage, Half};
pub(crate) use kind::{
    BOOL_INTEGER_DTYPES, HALF_FLOAT_INTEGER_DTYPES, INTEGER_DTYPES, NUMERIC_DTYPES, NumericKind,
    promote,
};

#[cfg(test)]
mod tests;

use std::mem::{align_of, size_of};
use std::sync::atomic::{AtomicU64, Ordering};

use crate::error::{ErrorKind, TensorError};

static NEXT_CATALOG: AtomicU64 = AtomicU64::new(1);

/// Identity and representation of a fixed-width encoded numeric dtype.
///
/// Built-in dtypes are the `*_DTYPE` statics; custom dtypes are built with [`Dtype::try_new`],
/// which validates the representation metadata.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct Dtype {
    identity: DtypeIdentity,
    width: usize,
    alignment: usize,
    element_stride: usize,
    caps: DtypeCaps,
    /// Typed numeric zero encoding. Byte-fill with `0` is not universal zero.
    zero: &'static [u8],
}

/// Identity of a dtype: its registered name plus the semantic version of its encoding.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
pub struct DtypeIdentity {
    /// Registered encoding name.
    pub name: &'static str,
    /// Semantic version of that encoding.
    pub version: &'static str,
}

impl DtypeIdentity {
    /// `==`, settled by address when both identities were copied from one registration.
    #[inline]
    pub(crate) fn same_as(self, other: Self) -> bool {
        same_text(self.name, other.name) && same_text(self.version, other.version)
    }
}

/// String equality that compares bytes only when the two addresses differ. Registered
/// names are statics copied around by value, so one registration compares by address.
#[inline]
pub(crate) fn same_text(left: &str, right: &str) -> bool {
    left.len() == right.len() && (std::ptr::eq(left.as_ptr(), right.as_ptr()) || left == right)
}

/// Identity of one frozen catalog; catalog-local indexes are valid only with it.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
pub struct CatalogToken {
    id: u64,
}

/// Catalog-local dtype index, valid only with the catalog that issued it.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
pub struct CatalogDtypeId {
    catalog: CatalogToken,
    index: u32,
}

impl CatalogToken {
    #[cfg(test)]
    pub(crate) const UNBOUND: Self = Self { id: 0 };

    pub(crate) fn next() -> Self {
        Self {
            id: NEXT_CATALOG.fetch_add(1, Ordering::Relaxed),
        }
    }
}

impl CatalogDtypeId {
    pub(crate) const fn new(catalog: CatalogToken, index: u32) -> Self {
        Self { catalog, index }
    }

    #[inline]
    /// Frozen catalog that issued this index.
    pub const fn catalog(self) -> CatalogToken {
        self.catalog
    }

    #[inline]
    /// Zero-based index within the issuing catalog.
    pub const fn index(self) -> u32 {
        self.index
    }
}

/// Numeric and host-layout capabilities of a dtype.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
pub struct DtypeCaps {
    /// Encoded elements have a native host representation.
    pub host_native: bool,
    /// Values are real floating point.
    pub real_float: bool,
    /// Values have real and imaginary floating-point components.
    pub complex: bool,
    /// Values are integers.
    pub integer: bool,
    /// Values are Booleans.
    pub boolean: bool,
}

impl DtypeCaps {
    /// Host-native real floating dtype.
    pub(super) const REAL_FLOAT: Self = Self {
        host_native: true,
        real_float: true,
        complex: false,
        integer: false,
        boolean: false,
    };
    /// Host-native complex dtype.
    pub(super) const COMPLEX: Self = Self {
        host_native: true,
        real_float: false,
        complex: true,
        integer: false,
        boolean: false,
    };
    /// Host-native integer dtype.
    pub(super) const INTEGER: Self = Self {
        host_native: true,
        real_float: false,
        complex: false,
        integer: true,
        boolean: false,
    };
    /// Host-native Boolean dtype.
    pub(super) const BOOLEAN: Self = Self {
        host_native: true,
        real_float: false,
        complex: false,
        integer: false,
        boolean: true,
    };

    /// Whether values of this dtype can carry gradients (real floating or complex).
    #[inline]
    pub(crate) const fn is_differentiable(self) -> bool {
        self.real_float || self.complex
    }
}

/// Construction input for [`Dtype::try_new`].
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
pub struct DtypeSpec {
    /// Registered name and encoding version.
    pub identity: DtypeIdentity,
    /// Encoded bytes per element.
    pub width: usize,
    /// Required element-address alignment in bytes.
    pub alignment: usize,
    /// Bytes between packed elements, including alignment padding.
    pub element_stride: usize,
    /// Numeric class and host-representation capabilities.
    pub caps: DtypeCaps,
    /// Encoding of typed numeric zero; length must equal `width`.
    pub zero: &'static [u8],
}

impl Dtype {
    /// Validates `spec` and builds a descriptor, for a downstream [`Element`] implementation.
    ///
    /// # Errors
    ///
    /// [`ErrorKind::Dtype`] if the name or version is empty, the width is zero, the alignment
    /// is not a power of two, the packed stride overflows, the element stride is not the
    /// packed stride, or the zero encoding's length differs from the width.
    pub fn try_new(spec: DtypeSpec) -> Result<Self, TensorError> {
        check_spec(spec)?;
        // SAFETY: `check_spec` accepted this spec.
        Ok(unsafe { Self::new_unchecked(spec) })
    }

    /// Builds a descriptor without checking [`Dtype::try_new`] rules.
    ///
    /// # Safety
    ///
    /// `spec` must be a spec [`Dtype::try_new`] would accept.
    #[inline]
    const unsafe fn new_unchecked(spec: DtypeSpec) -> Self {
        Self {
            identity: spec.identity,
            width: spec.width,
            alignment: spec.alignment,
            element_stride: spec.element_stride,
            caps: spec.caps,
            zero: spec.zero,
        }
    }

    #[inline]
    /// Registered encoding name.
    pub const fn name(&self) -> &str {
        self.identity.name
    }

    #[inline]
    /// Semantic version of the encoding.
    pub const fn version(&self) -> &str {
        self.identity.version
    }

    #[inline]
    /// Encoded bytes per element, excluding stride padding.
    pub const fn width(&self) -> usize {
        self.width
    }

    #[inline]
    /// Required element-address alignment in bytes.
    pub const fn alignment(&self) -> usize {
        self.alignment
    }

    #[inline]
    /// Bytes between packed elements, including alignment padding.
    pub const fn element_stride(&self) -> usize {
        self.element_stride
    }

    #[inline]
    /// Numeric class and host-representation capabilities.
    pub const fn caps(&self) -> DtypeCaps {
        self.caps
    }

    #[inline]
    /// Registered name and encoding version.
    pub const fn identity(&self) -> DtypeIdentity {
        self.identity
    }

    /// Encoding of the typed numeric zero (`width` bytes), which need not be all-zero bits.
    #[inline]
    pub const fn zero_encoding(&self) -> &'static [u8] {
        self.zero
    }
}

/// Descriptor of a built-in dtype whose native host element is `T`: width and alignment are
/// `T`'s and the element stride is the packed stride. The name literal stays at the call site,
/// inside the static that owns it, so `ptr::eq` on `identity.name` identifies a built-in.
///
/// # Safety
///
/// `name` is nonempty and `zero` is exactly `size_of::<T>()` bytes; `T` has nonzero size.
const unsafe fn builtin_dtype<T>(
    name: &'static str,
    caps: DtypeCaps,
    zero: &'static [u8],
) -> Dtype {
    let width = size_of::<T>();
    let alignment = align_of::<T>();

    // SAFETY: a native `T` has nonzero width and power-of-two alignment, the stride is the
    // packed stride, and the caller guarantees the nonempty name and the zero length.
    unsafe {
        Dtype::new_unchecked(DtypeSpec {
            identity: DtypeIdentity {
                name,
                version: "1.0.0",
            },
            width,
            alignment,
            element_stride: packed_stride(width, alignment),
            caps,
            zero,
        })
    }
}

const fn packed_stride(width: usize, alignment: usize) -> usize {
    let mask = alignment - 1;
    (width + mask) & !mask
}

fn check_spec(spec: DtypeSpec) -> Result<(), TensorError> {
    if spec.identity.name.is_empty() {
        return Err(invalid_dtype("dtype name must be nonempty"));
    }
    if spec.identity.version.is_empty() {
        return Err(invalid_dtype("dtype version must be nonempty"));
    }
    if spec.width == 0 {
        return Err(invalid_dtype("dtype width must be nonzero"));
    }
    if !spec.alignment.is_power_of_two() {
        return Err(invalid_dtype("dtype alignment must be a power of two"));
    }

    let Some(rounded) = spec.width.checked_add(spec.alignment - 1) else {
        return Err(invalid_dtype("dtype packed stride overflowed"));
    };
    let packed = rounded & !(spec.alignment - 1);

    if spec.element_stride != packed {
        return Err(invalid_dtype(
            "dtype element stride must equal packed width for the alignment",
        ));
    }

    if spec.zero.len() != spec.width {
        return Err(invalid_dtype("dtype zero encoding length must equal width"));
    }

    Ok(())
}

fn invalid_dtype(message: &'static str) -> TensorError {
    TensorError::new(ErrorKind::Dtype, message)
}
