//! The seventeen fixture and reference dtypes: manifest name, element width and shim ABI code.

/// One built-in dtype as fixtures, manifests and the native shim name it.
#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
pub(crate) struct FixtureDtype {
    pub(crate) name: &'static str,
    /// Element width in bytes.
    pub(crate) width: usize,
    /// `REFERENCE_DTYPE_*` of `train_station_reference.h`.
    #[cfg_attr(not(feature = "libtorch-reference"), allow(dead_code))]
    pub(crate) code: u32,
}

/// Every built-in dtype in shim code order. Codes 12 and 13 name I128 and U128, which LibTorch
/// cannot represent: the shim answers them `REFERENCE_UNSUPPORTED`, the exact oracle covers them.
pub(crate) const FIXTURE_DTYPES: [FixtureDtype; 17] = [
    FixtureDtype::new("f32", 4, 1),
    FixtureDtype::new("bool", 1, 2),
    FixtureDtype::new("i64", 8, 3),
    FixtureDtype::new("f64", 8, 4),
    FixtureDtype::new("i8", 1, 5),
    FixtureDtype::new("u8", 1, 6),
    FixtureDtype::new("i16", 2, 7),
    FixtureDtype::new("u16", 2, 8),
    FixtureDtype::new("i32", 4, 9),
    FixtureDtype::new("u32", 4, 10),
    FixtureDtype::new("u64", 8, 11),
    FixtureDtype::new("i128", 16, 12),
    FixtureDtype::new("u128", 16, 13),
    FixtureDtype::new("f16", 2, 14),
    FixtureDtype::new("bf16", 2, 15),
    FixtureDtype::new("c64", 8, 16),
    FixtureDtype::new("c128", 16, 17),
];

impl FixtureDtype {
    const fn new(name: &'static str, width: usize, code: u32) -> Self {
        Self { name, width, code }
    }

    /// The dtype a manifest or fixture names.
    pub(crate) fn named(name: &str) -> Option<Self> {
        FIXTURE_DTYPES.into_iter().find(|dtype| dtype.name == name)
    }

    /// The dtype a shim descriptor or export header carries.
    #[cfg_attr(not(feature = "libtorch-reference"), allow(dead_code))]
    pub(crate) fn coded(code: u32) -> Option<Self> {
        FIXTURE_DTYPES.into_iter().find(|dtype| dtype.code == code)
    }
}

/// Element width of a manifest dtype name; unknown names are the F32 default of older tables.
pub(crate) fn width_of_name(name: &str) -> usize {
    FixtureDtype::named(name).map_or(4, |dtype| dtype.width)
}

#[cfg(test)]
mod tests;
