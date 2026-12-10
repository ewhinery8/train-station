//! Bounded typed persistence primitives. Formats and application schemas are separate.
mod atomic;
mod binary;
mod builtin;
mod codec;
mod context;
mod error;
mod json;
mod limits;
mod sha256;
mod tensor_io;

pub use atomic::Durability;
pub use binary::{
    ApplicationFields, Archive, ArchiveMetadata, ArchiveOptions, ArchiveProfile,
    ArchiveReadOptions, Encoding, EntryMetadata, ExtendedEncoding, ProfileRequirement,
    SINGLE_TENSOR_NAME, SafetensorsDtype, save_archive, write_archive,
};
pub use builtin::{
    Bf16Codec, BoolCodec, C64Codec, C128Codec, F16Codec, F32Codec, F64Codec, I8Codec, I16Codec,
    I32Codec, I64Codec, I128Codec, U8Codec, U16Codec, U32Codec, U64Codec, U128Codec,
};
pub use codec::{Codec, CodecIdentity, CodecRegistration, CodecRegistry, StreamStats};
pub use context::{LoadContext, LoadSession, WriteOptions};
pub use error::{IoError, IoErrorKind};
pub use json::{
    JsonFormat, JsonMetadata, JsonNumber, JsonObject, JsonOptions, JsonValue, MetadataFields,
};
pub use limits::{Limits, LimitsSpec, TensorExtent};
pub use sha256::Sha256;
pub use tensor_io::TensorIo;
