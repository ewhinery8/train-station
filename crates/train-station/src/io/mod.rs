//! Saving and loading tensors as JSON or safetensors-framed binary (`torch.save` /
//! `torch.load`, `safetensors`). Available with the `io` feature.
//!
//! - [`TensorIo`] saves and loads one tensor, to a path, a writer or memory, as JSON or binary.
//! - [`save_archive`], [`write_archive`] and [`Archive`] hold several named tensors in one
//!   binary archive and load any subset.
//! - [`JsonOptions`] and [`ArchiveOptions`] configure writing; [`LoadContext`] chooses the
//!   destination runtime, codec registry, limits and `requires_grad` restoring for loading.
//! - [`Limits`] bounds every read and write, so untrusted files cannot exhaust memory.
//! - [`Codec`] and [`CodecRegistry`] add custom dtypes. Files never load code.
//!
//! Files hold logical values, shapes and whether each tensor required gradients, never storage
//! layout, `.grad`, graph history or device placement. Loaded tensors are fresh CPU leaves; one
//! saved while it required gradients loads requiring them, as with `torch.save` / `torch.load`,
//! unless [`LoadContext::with_restore_requires_grad`] opts out. Both formats are specified in
//! docs/file-formats.md in the repository.
//!
//! See [`TensorIo`] and [`Archive`] for examples.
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
