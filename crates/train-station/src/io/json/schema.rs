//! Version-1 schema constants and the closed set of built-in dtype spellings.
use crate::io::{
    Bf16Codec, BoolCodec, C64Codec, C128Codec, Codec, CodecIdentity, F16Codec, F32Codec, F64Codec,
    I8Codec, I16Codec, I32Codec, I64Codec, I128Codec, U8Codec, U16Codec, U32Codec, U64Codec,
    U128Codec,
};
use crate::{Dtype, Element};

pub(in crate::io) const FORMAT: &str = "train-station.tensor";
pub(in crate::io) const VERSION: u64 = 1;
/// Largest shape integer exactly representable by an IEEE 754 binary64 (RFC 7493 profile).
pub(in crate::io) const MAX_SHAPE_DIMENSION: u64 = (1 << 53) - 1;
pub(in crate::io) const ENCODING_VALUES: &str = "values";
pub(in crate::io) const ENCODING_HEX: &str = "hex";
pub(in crate::io) const BITS_PREFIX: &str = "bits:";

pub(in crate::io) const ROOT_FIELDS: [&str; 9] = [
    "format",
    "version",
    "dtype",
    "shape",
    "encoding",
    "codec",
    "data",
    "metadata",
    "requires_grad",
];
pub(in crate::io) const REQUIRED_ROOT: u32 = 0b0101_1111;
pub(in crate::io) const FORMAT_FIELD: usize = 0;
pub(in crate::io) const VERSION_FIELD: usize = 1;
pub(in crate::io) const DTYPE_FIELD: usize = 2;
pub(in crate::io) const SHAPE_FIELD: usize = 3;
pub(in crate::io) const ENCODING_FIELD: usize = 4;
pub(in crate::io) const CODEC_FIELD: usize = 5;
pub(in crate::io) const DATA_FIELD: usize = 6;
pub(in crate::io) const METADATA_FIELD: usize = 7;
pub(in crate::io) const REQUIRES_GRAD_FIELD: usize = 8;
pub(in crate::io) const DTYPE_OBJECT_FIELDS: [&str; 2] = ["name", "version"];
pub(in crate::io) const CODEC_OBJECT_FIELDS: [&str; 3] = ["name", "version", "wire_width"];
pub(in crate::io) const METADATA_FIELDS: [&str; 4] = ["name", "tags", "source", "application"];
pub(in crate::io) const SOURCE_FIELDS: [&str; 2] = ["device", "tracking"];

/// The seventeen built-in dtypes whose `values` tokens are defined by the schema.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
pub(in crate::io) enum Kind {
    Bool,
    I8,
    I16,
    I32,
    I64,
    I128,
    U8,
    U16,
    U32,
    U64,
    U128,
    F32,
    F64,
    F16,
    Bf16,
    C64,
    C128,
}

macro_rules! kinds {
    ($($variant:ident => $codec:ty),+) => {
        const ALL: [Kind; 17] = [$(Kind::$variant),+];
        impl Kind {
            /// The built-in little-endian wire codec whose bytes each token denotes.
            #[inline]
            pub(in crate::io) const fn codec_identity(self) -> CodecIdentity {
                match self { $(Kind::$variant => <$codec as Codec>::ID),+ }
            }

            #[inline]
            pub(in crate::io) fn dtype(self) -> &'static Dtype {
                match self { $(Kind::$variant => <<$codec as Codec>::Element as Element>::descriptor()),+ }
            }
        }
    };
}
kinds!(
    Bool => BoolCodec, I8 => I8Codec, I16 => I16Codec, I32 => I32Codec, I64 => I64Codec,
    I128 => I128Codec, U8 => U8Codec, U16 => U16Codec, U32 => U32Codec, U64 => U64Codec,
    U128 => U128Codec, F32 => F32Codec, F64 => F64Codec, F16 => F16Codec, Bf16 => Bf16Codec,
    C64 => C64Codec, C128 => C128Codec
);
impl Kind {
    /// Exact JSON spelling, equal to the dtype's registered name.
    #[inline]
    pub(in crate::io) fn spelling(self) -> &'static str {
        self.dtype().name()
    }

    pub(in crate::io) fn from_spelling(spelling: &str) -> Option<Self> {
        ALL.into_iter().find(|kind| kind.spelling() == spelling)
    }

    pub(in crate::io) fn from_dtype(dtype: &Dtype) -> Option<Self> {
        ALL.into_iter()
            .find(|kind| kind.dtype().identity() == dtype.identity())
    }

    /// Container nesting needed below the root object for one element.
    #[inline]
    pub(in crate::io) const fn element_depth(self) -> usize {
        match self {
            Self::C64 | Self::C128 => 3,
            _ => 2,
        }
    }
}

/// Element token grammar selected once per document.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
pub(in crate::io) enum Token {
    Builtin(Kind),
    /// Fixed-width canonical lowercase byte hex for a custom codec.
    Hex(usize),
}

impl Token {
    #[inline]
    pub(in crate::io) const fn depth(self) -> usize {
        match self {
            Self::Builtin(kind) => kind.element_depth(),
            Self::Hex(_) => 2,
        }
    }
}
