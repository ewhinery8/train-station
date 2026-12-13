//! Dtype identity tables shared by the elementwise, reduction and indexing operations.

use crate::dtype::{BOOL_DTYPE, DtypeIdentity, F32_DTYPE};

pub(crate) const F32_DTYPES: &[DtypeIdentity] = &[DtypeIdentity {
    name: "f32",
    version: "1.0.0",
}];
/// The real floating dtypes and the integers LibTorch's `abs`, `neg` and `square` accept (no
/// `u16`, `u32`, `u64`, 128-bit or Bool).
pub(crate) const REAL_FLOAT_SIGNED_INT_DTYPES: &[DtypeIdentity] = &[
    F32_DTYPE.identity(),
    crate::F64_DTYPE.identity(),
    crate::F16_DTYPE.identity(),
    crate::BF16_DTYPE.identity(),
    crate::dtype::I64_DTYPE.identity(),
    crate::dtype::I32_DTYPE.identity(),
    crate::dtype::I16_DTYPE.identity(),
    crate::dtype::I8_DTYPE.identity(),
    crate::dtype::U8_DTYPE.identity(),
];
/// The real floating dtypes (F32, F64, F16, BF16): the registered domain of a floating-point
/// unary function with no complex form here. Bool and the integers reach it through the
/// functional promotion to F32 where LibTorch converts them.
pub(crate) const REAL_FLOAT_DTYPES: &[DtypeIdentity] = REAL_FLOAT_SIGNED_INT_DTYPES.split_at(4).0;
/// The real floating dtypes and C64 and C128: the domain of a function with a complex form and
/// no integer form (`silu`).
pub(crate) const REAL_FLOAT_COMPLEX_DTYPES: &[DtypeIdentity] = &[
    F32_DTYPE.identity(),
    crate::F64_DTYPE.identity(),
    crate::F16_DTYPE.identity(),
    crate::BF16_DTYPE.identity(),
    crate::C64_DTYPE.identity(),
    crate::C128_DTYPE.identity(),
];
/// [`REAL_FLOAT_SIGNED_INT_DTYPES`] and C64 and C128, the dtypes of `abs` and `neg`.
pub(crate) const REAL_FLOAT_SIGNED_INT_COMPLEX_DTYPES: &[DtypeIdentity] = &[
    F32_DTYPE.identity(),
    crate::F64_DTYPE.identity(),
    crate::F16_DTYPE.identity(),
    crate::BF16_DTYPE.identity(),
    crate::dtype::I64_DTYPE.identity(),
    crate::dtype::I32_DTYPE.identity(),
    crate::dtype::I16_DTYPE.identity(),
    crate::dtype::I8_DTYPE.identity(),
    crate::dtype::U8_DTYPE.identity(),
    crate::C64_DTYPE.identity(),
    crate::C128_DTYPE.identity(),
];
/// [`REAL_FLOAT_SIGNED_INT_DTYPES`] and Bool, the dtypes LibTorch's `sign` accepts.
pub(crate) const REAL_FLOAT_BOOL_INT_DTYPES: &[DtypeIdentity] = &[
    F32_DTYPE.identity(),
    crate::F64_DTYPE.identity(),
    crate::F16_DTYPE.identity(),
    crate::BF16_DTYPE.identity(),
    crate::dtype::I64_DTYPE.identity(),
    crate::dtype::I32_DTYPE.identity(),
    crate::dtype::I16_DTYPE.identity(),
    crate::dtype::I8_DTYPE.identity(),
    crate::dtype::U8_DTYPE.identity(),
    BOOL_DTYPE.identity(),
];
/// Every built-in numeric dtype, the floats first so a float call is a one-compare hit.
pub(crate) const NUMERIC_DTYPES: &[DtypeIdentity] = &[
    DtypeIdentity {
        name: "f32",
        version: "1.0.0",
    },
    DtypeIdentity {
        name: "f64",
        version: "1.0.0",
    },
    DtypeIdentity {
        name: "bool",
        version: "1.0.0",
    },
    DtypeIdentity {
        name: "i64",
        version: "1.0.0",
    },
    DtypeIdentity {
        name: "i8",
        version: "1.0.0",
    },
    DtypeIdentity {
        name: "u8",
        version: "1.0.0",
    },
    DtypeIdentity {
        name: "i16",
        version: "1.0.0",
    },
    DtypeIdentity {
        name: "u16",
        version: "1.0.0",
    },
    DtypeIdentity {
        name: "i32",
        version: "1.0.0",
    },
    DtypeIdentity {
        name: "u32",
        version: "1.0.0",
    },
    DtypeIdentity {
        name: "u64",
        version: "1.0.0",
    },
    DtypeIdentity {
        name: "i128",
        version: "1.0.0",
    },
    DtypeIdentity {
        name: "u128",
        version: "1.0.0",
    },
    crate::dtype::F16_DTYPE.identity(),
    crate::dtype::BF16_DTYPE.identity(),
    crate::dtype::C64_DTYPE.identity(),
    crate::dtype::C128_DTYPE.identity(),
];
/// Four real floats, Bool and all ten integers; the last two numeric dtypes are complex.
pub(crate) const REAL_FLOAT_ALL_INT_DTYPES: &[DtypeIdentity] = NUMERIC_DTYPES.split_at(15).0;

/// Every dtype of the classifications: F32, Bool and each integer through the classify drivers,
/// F64, F16, BF16, C64 and C128 through `wide_class`.
pub(crate) const CLASS_DTYPES: &[DtypeIdentity] = &[
    DtypeIdentity {
        name: "f32",
        version: "1.0.0",
    },
    DtypeIdentity {
        name: "bool",
        version: "1.0.0",
    },
    DtypeIdentity {
        name: "i64",
        version: "1.0.0",
    },
    DtypeIdentity {
        name: "i8",
        version: "1.0.0",
    },
    DtypeIdentity {
        name: "u8",
        version: "1.0.0",
    },
    DtypeIdentity {
        name: "i16",
        version: "1.0.0",
    },
    DtypeIdentity {
        name: "u16",
        version: "1.0.0",
    },
    DtypeIdentity {
        name: "i32",
        version: "1.0.0",
    },
    DtypeIdentity {
        name: "u32",
        version: "1.0.0",
    },
    DtypeIdentity {
        name: "u64",
        version: "1.0.0",
    },
    DtypeIdentity {
        name: "i128",
        version: "1.0.0",
    },
    DtypeIdentity {
        name: "u128",
        version: "1.0.0",
    },
    crate::dtype::F64_DTYPE.identity(),
    crate::dtype::F16_DTYPE.identity(),
    crate::dtype::BF16_DTYPE.identity(),
    crate::dtype::C64_DTYPE.identity(),
    crate::dtype::C128_DTYPE.identity(),
];

/// Real and complex arithmetic dtypes.
pub(crate) const ARITHMETIC_DTYPES: &[DtypeIdentity] = &[
    crate::F32_DTYPE.identity(),
    crate::F64_DTYPE.identity(),
    crate::F16_DTYPE.identity(),
    crate::BF16_DTYPE.identity(),
    crate::C64_DTYPE.identity(),
    crate::C128_DTYPE.identity(),
];

/// [`ARITHMETIC_DTYPES`], Bool and the ten integers: the domain of a floating-point unary
/// function that converts a Bool or an integer to F32 in the load (the 128-bit integers beyond
/// what LibTorch has a scalar type for).
pub(crate) const ARITHMETIC_BOOL_INT_DTYPES: &[DtypeIdentity] = &[
    crate::F32_DTYPE.identity(),
    crate::F64_DTYPE.identity(),
    crate::F16_DTYPE.identity(),
    crate::BF16_DTYPE.identity(),
    crate::C64_DTYPE.identity(),
    crate::C128_DTYPE.identity(),
    BOOL_DTYPE.identity(),
    crate::dtype::I8_DTYPE.identity(),
    crate::dtype::U8_DTYPE.identity(),
    crate::dtype::I16_DTYPE.identity(),
    crate::dtype::U16_DTYPE.identity(),
    crate::dtype::I32_DTYPE.identity(),
    crate::dtype::U32_DTYPE.identity(),
    crate::dtype::I64_DTYPE.identity(),
    crate::dtype::U64_DTYPE.identity(),
    crate::dtype::I128_DTYPE.identity(),
    crate::dtype::U128_DTYPE.identity(),
];
