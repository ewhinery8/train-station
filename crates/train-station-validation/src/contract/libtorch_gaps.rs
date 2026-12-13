//! Operation and dtype pairs LibTorch 2.14 cannot answer, so their rows are oracle-only.
//!
//! Every entry was observed to raise in LibTorch and is re-proved by the `libtorch-reference`
//! probe test against the running shim. I128 and U128 have no LibTorch scalar type at all: the
//! shim answers a descriptor naming them `UNSUPPORTED`.

/// One operation LibTorch refuses for one dtype.
#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
pub(crate) struct LibtorchGap {
    pub(crate) operation: &'static str,
    pub(crate) dtype: &'static str,
}

const fn gap(operation: &'static str, dtype: &'static str) -> LibtorchGap {
    LibtorchGap { operation, dtype }
}

/// Operation names are the validation contract names of the integer families.
pub(crate) const LIBTORCH_GAPS: &[LibtorchGap] = &[
    gap("maximum", "u16"),
    gap("maximum", "u32"),
    gap("maximum", "u64"),
    gap("minimum", "u16"),
    gap("minimum", "u32"),
    gap("minimum", "u64"),
    gap("pow", "u16"),
    gap("pow", "u32"),
    gap("pow", "u64"),
    gap("add", "u16"),
    gap("add", "u32"),
    gap("add", "u64"),
    gap("sub", "bool"),
    gap("sub", "u16"),
    gap("sub", "u32"),
    gap("sub", "u64"),
    gap("div_trunc", "bool"),
    gap("div_trunc", "u16"),
    gap("div_trunc", "u32"),
    gap("div_trunc", "u64"),
    gap("div_floor", "bool"),
    gap("div_floor", "u16"),
    gap("div_floor", "u32"),
    gap("div_floor", "u64"),
    gap("fmod", "bool"),
    gap("fmod", "u16"),
    gap("fmod", "u32"),
    gap("fmod", "u64"),
    gap("remainder", "bool"),
    gap("remainder", "u16"),
    gap("remainder", "u32"),
    gap("remainder", "u64"),
    gap("lt", "u16"),
    gap("lt", "u32"),
    gap("lt", "u64"),
    gap("le", "u16"),
    gap("le", "u32"),
    gap("le", "u64"),
    gap("gt", "u16"),
    gap("gt", "u32"),
    gap("gt", "u64"),
    gap("ge", "u16"),
    gap("ge", "u32"),
    gap("ge", "u64"),
    gap("bitwise_not", "u16"),
    gap("bitwise_not", "u32"),
    gap("bitwise_not", "u64"),
    gap("shift_left", "bool"),
    gap("shift_left", "u16"),
    gap("shift_left", "u32"),
    gap("shift_left", "u64"),
    gap("shift_right", "bool"),
    gap("shift_right", "u16"),
    gap("shift_right", "u32"),
    gap("shift_right", "u64"),
    gap("mean", "bool"),
    gap("mean", "i8"),
    gap("mean", "u8"),
    gap("mean", "i16"),
    gap("mean", "u16"),
    gap("mean", "i32"),
    gap("mean", "u32"),
    gap("mean", "i64"),
    gap("mean", "u64"),
    gap("masked_select", "u16"),
    gap("masked_select", "u32"),
    gap("masked_select", "u64"),
    gap("masked_fill", "u16"),
    gap("masked_fill", "u32"),
    gap("masked_fill", "u64"),
    gap("masked_scatter", "u16"),
    gap("masked_scatter", "u32"),
    gap("masked_scatter", "u64"),
];

/// Whether LibTorch can answer `operation` on `dtype`; false rows are checked by the exact oracle.
pub(crate) fn libtorch_answers(operation: &str, dtype: &str) -> bool {
    !matches!(dtype, "i128" | "u128")
        && !LIBTORCH_GAPS
            .iter()
            .any(|entry| entry.operation == operation && entry.dtype == dtype)
}
