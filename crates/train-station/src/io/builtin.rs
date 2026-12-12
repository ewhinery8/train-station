//! Audited little-endian builtin value encodings, excluding all native padding.
use crate::io::{Codec, CodecIdentity, CodecRegistry, IoError};
use crate::{Bf16, Bool, C64, C128, F16};

fn width(bytes: &[u8], expected: usize) -> Result<(), IoError> {
    if bytes.len() != expected {
        return Err(IoError::malformed("codec buffer has incorrect wire width"));
    }
    Ok(())
}

macro_rules! primitive {
    ($codec:ident, $element:ty, $label:literal) => {
        #[doc = concat!("Little-endian bit-preserving codec for `", $label, "`.")]
        #[derive(Clone, Copy, Debug, Default, Eq, PartialEq, Hash)]
        pub struct $codec;
        impl Codec for $codec {
            type Element = $element;
            const ID: CodecIdentity = CodecIdentity {
                name: concat!("le-", $label),
                version: "1.0.0",
                wire_width: size_of::<$element>(),
            };
            #[inline]
            fn encode(value: $element, bytes: &mut [u8]) -> Result<(), IoError> {
                width(bytes, Self::ID.wire_width)?;
                bytes.copy_from_slice(&value.to_le_bytes());
                Ok(())
            }

            #[inline]
            fn decode(bytes: &[u8]) -> Result<$element, IoError> {
                width(bytes, Self::ID.wire_width)?;
                Ok(<$element>::from_le_bytes(
                    bytes.try_into().expect("checked wire width"),
                ))
            }
        }
    };
}
primitive!(I8Codec, i8, "i8");
primitive!(I16Codec, i16, "i16");
primitive!(I32Codec, i32, "i32");
primitive!(I64Codec, i64, "i64");
primitive!(I128Codec, i128, "i128");
primitive!(U8Codec, u8, "u8");
primitive!(U16Codec, u16, "u16");
primitive!(U32Codec, u32, "u32");
primitive!(U64Codec, u64, "u64");
primitive!(U128Codec, u128, "u128");
primitive!(F32Codec, f32, "f32");
primitive!(F64Codec, f64, "f64");

/// One-byte codec for [`Bool`]. Bytes other than 0 and 1 are rejected as
/// [`IoErrorKind::MalformedData`](crate::io::IoErrorKind::MalformedData).
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq, Hash)]
pub struct BoolCodec;
impl Codec for BoolCodec {
    type Element = Bool;
    const ID: CodecIdentity = CodecIdentity {
        name: "le-bool",
        version: "1.0.0",
        wire_width: 1,
    };
    #[inline]
    fn encode(value: Bool, bytes: &mut [u8]) -> Result<(), IoError> {
        width(bytes, 1)?;
        if !value.is_canonical() {
            return Err(IoError::malformed("invalid Boolean encoding"));
        }
        bytes[0] = value.0;
        Ok(())
    }

    #[inline]
    fn decode(bytes: &[u8]) -> Result<Bool, IoError> {
        width(bytes, 1)?;
        let value = Bool(bytes[0]);
        if !value.is_canonical() {
            return Err(IoError::malformed("invalid Boolean encoding"));
        }
        Ok(value)
    }
}

macro_rules! codec_half {
    ($codec:ident, $element:ty, $label:literal) => {
        #[doc = concat!("Little-endian bit-preserving codec for `", $label, "`.")]
        #[derive(Clone, Copy, Debug, Default, Eq, PartialEq, Hash)]
        pub struct $codec;
        impl Codec for $codec {
            type Element = $element;
            const ID: CodecIdentity = CodecIdentity {
                name: concat!("le-", $label),
                version: "1.0.0",
                wire_width: 2,
            };
            #[inline]
            fn encode(value: $element, bytes: &mut [u8]) -> Result<(), IoError> {
                width(bytes, 2)?;
                bytes.copy_from_slice(&value.to_bits().to_le_bytes());
                Ok(())
            }

            #[inline]
            fn decode(bytes: &[u8]) -> Result<$element, IoError> {
                width(bytes, 2)?;
                Ok(<$element>::from_bits(u16::from_le_bytes(
                    bytes.try_into().expect("checked wire width"),
                )))
            }
        }
    };
}
codec_half!(F16Codec, F16, "f16");
codec_half!(Bf16Codec, Bf16, "bf16");
macro_rules! codec_complex {
    ($codec:ident, $element:ty, $real:ty, $label:literal) => {
        #[doc = concat!("Little-endian codec for `", $label, "`, real then imaginary.")]
        #[derive(Clone, Copy, Debug, Default, Eq, PartialEq, Hash)]
        pub struct $codec;
        impl Codec for $codec {
            type Element = $element;
            const ID: CodecIdentity = CodecIdentity {
                name: concat!("le-", $label),
                version: "1.0.0",
                wire_width: size_of::<$element>(),
            };
            #[inline]
            fn encode(value: $element, bytes: &mut [u8]) -> Result<(), IoError> {
                width(bytes, Self::ID.wire_width)?;
                let (real, imaginary) = bytes.split_at_mut(size_of::<$real>());
                real.copy_from_slice(&value.re.to_le_bytes());
                imaginary.copy_from_slice(&value.im.to_le_bytes());
                Ok(())
            }

            #[inline]
            fn decode(bytes: &[u8]) -> Result<$element, IoError> {
                width(bytes, Self::ID.wire_width)?;
                let (real, imaginary) = bytes.split_at(size_of::<$real>());
                Ok(<$element>::new(
                    <$real>::from_le_bytes(real.try_into().expect("real width")),
                    <$real>::from_le_bytes(imaginary.try_into().expect("imaginary width")),
                ))
            }
        }
    };
}
codec_complex!(C64Codec, C64, f32, "c64");
codec_complex!(C128Codec, C128, f64, "c128");

pub(in crate::io) fn registry() -> CodecRegistry {
    let mut registry = CodecRegistry::new();
    macro_rules! register_codecs { ($($codec:ty),+) => { $(registry.register_builtin::<$codec>().expect("distinct valid builtin codec");)+ }; }
    register_codecs!(
        BoolCodec, I8Codec, I16Codec, I32Codec, I64Codec, I128Codec, U8Codec, U16Codec, U32Codec,
        U64Codec, U128Codec, F32Codec, F64Codec, F16Codec, Bf16Codec, C64Codec, C128Codec
    );
    registry
}
